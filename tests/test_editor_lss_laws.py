"""The editor's tabulated laws read back what each family prints (``editor/lss/laws.py``).

Every exported scalar family that has a cdf and a quantile is tabulated at its
example parameters (``_SCALAR_LAWS``) and at a low- and a high-spread variant,
then probed at 15 interior points of every interval against the family's own
``quantile``, ``cdf`` and log likelihood. A two-bump law stands in for a density
that all but vanishes between modes, where the monotone limit has to bind.
"""

from __future__ import annotations

import functools
import itertools
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import expit, ndtr
from scipy.stats import nbinom, norm, poisson

from superglm.distributional.families import (
    ZIP,
    GammaLS,
    GaussianLS,
    GeneralizedGammaLSS,
    GeneralizedParetoLSS,
    Hurdle,
    LogLogisticLSS,
    LogNormalLS,
    LomaxLSS,
    NegativeBinomialLS,
    PoissonLS,
    TweedieLSS,
    TwoPieceLogNormalLSS,
    TwoPieceNormalLSS,
)
from superglm.distributional.kernels._common import _NumericalEvaluationError
from superglm.editor.lss.laws import (
    BASE_KNOTS,
    DRAWING_TOLERANCE,
    MAX_SPLITS,
    TOLERANCE,
    U_LIMIT,
    amount_scale,
    count_groups,
    count_tables,
    draws_amounts,
    draws_counts,
    hermite,
    law_moments,
    law_tables,
    log_density,
)
from tests._lss_editor_fixtures import _SCALAR_LAWS

# The base knots, as the tables place them.
BASE = np.linspace(-U_LIMIT, U_LIMIT, BASE_KNOTS)
# The low- and high-spread variant of each family's example; the Tweedie also has a
# material atom, P(Y = 0) = 0.37, and four laws with several modes, which peak away
# from an interval's midpoint (the last two by 18 and 7 times the tolerance).
_VARIANTS = {
    # A U-shaped share (smaller precision rounds 1 - y to 0 at U_LIMIT) and a narrow share near 0.
    "BetaLSS": ((0.5, 1.9), (0.02, 300.0)),
    "GammaLS": ((1000.0, 0.05), (1000.0, 15.0)),
    "GammaMixtureLSS": ((1000.0, 0.5, 10.0, 0.5), (1000.0, 0.05, 30.0, 2.0)),
    # The scale must stay above the family's floor of 0.01.
    "GaussianLS": ((-1000.0, 0.05), (5.0, 1000.0)),
    "StudentTLSS": ((-1000.0, 0.05, 2.5), (5.0, 1000.0, 30.0)),
    "GB2LSS": ((1000.0, 0.1, 1.0, 0.1), (1000.0, 0.8, -0.3, 0.4)),
    "BoxCoxTLSS": ((1000.0, 0.02, 3.0, 2.5), (1000.0, 0.9, 1.5, 30.0)),
    "GeneralizedGammaLSS": ((1000.0, 0.1, 1.0), (1000.0, 1.5, 0.3)),
    "GeneralizedParetoLSS": ((1000.0, 0.01), (1000.0, 0.95)),
    "LogLogisticLSS": ((1000.0, 20.0), (1000.0, 1.2)),
    "LogNormalLS": ((1000.0, 0.05), (1000.0, 2.5)),
    "LomaxLSS": ((1000.0, 50.0), (1000.0, 1.1)),
    "SHASHLSS": ((50.0, 200.0, 0.9, 1.8), (50.0, 200.0, -0.3, 0.3)),
    "TweedieLSS": (
        (100.0, 2.0, 1.2),
        (100.0, 2.0, 1.9),
        (1.0, 2.0, 1.5),
        (3.0, 1.0, 1.06),
        (5.0, 0.3, 1.1),
        (5.0, 0.3, 1.06),
        (3.0, 1.0, 1.08),
    ),
    "TwoPieceLogNormalLSS": ((1000.0, 0.5, 0.7), (1000.0, 0.5, -0.7)),
    "TwoPieceNormalLSS": ((50.0, 200.0, 0.7), (50.0, 200.0, -0.7)),
}


class _TwoBumps:
    """Two unit normals ``gap`` scales either side of the location, mixed half and half.

    Between the bumps the density all but vanishes, so the exact slopes of ``T(u)``
    break Fritsch and Carlson's condition there. The families' own laws are unimodal
    and never do at these knots.
    """

    parameters = GaussianLS().parameters
    capabilities = SimpleNamespace(cdf=True, quantile=True)

    def __init__(self, gap: float):
        self.gap = gap

    def _z(self, y, theta):
        return (np.asarray(y, dtype=np.float64) - theta[:, 0]) / theta[:, 1]

    def cdf(self, y, theta):
        z = self._z(y, theta)
        return 0.5 * (ndtr(z + self.gap) + ndtr(z - self.gap))

    def quantile(self, p, theta):
        low, high = np.full(len(p), -60.0), np.full(len(p), 60.0)
        for _ in range(120):
            mid = 0.5 * (low + high)
            below = self.cdf(theta[:, 0] + theta[:, 1] * mid, theta) < p
            low, high = np.where(below, mid, low), np.where(below, high, mid)
        return theta[:, 0] + theta[:, 1] * 0.5 * (low + high)

    def bind_likelihood(self, y, weights, observation):
        return None

    def evaluate_natural(self, y, theta, plan, derivative_order):
        z = self._z(y, theta)
        bumps = np.logaddexp(norm.logpdf(z + self.gap), norm.logpdf(z - self.gap))
        return SimpleNamespace(reported_log_likelihood=bumps - np.log(2 * theta[:, 1]), valid=None)


class _Wrapped:
    """A family's law with one of its methods replaced, to force an event."""

    def __init__(self, law):
        self._law = law

    def __getattr__(self, name):
        return getattr(self._law, name)


class _NoQuantileAt(_Wrapped):
    """GaussianLS with no quantile at one ``u``."""

    def __init__(self, law, hole):
        super().__init__(law)
        self.hole = hole

    def quantile(self, p, theta):
        q = np.array(self._law.quantile(p, theta))
        q[np.abs(np.log(p) - np.log1p(-p) - self.hole) < 1e-9] = np.nan
        return q


class _RefusesFarTail(_Wrapped):
    """GaussianLS whose log likelihood refuses any batch with a point beyond 4.5 scales."""

    def evaluate_natural(self, y, theta, plan, derivative_order):
        if np.any((np.asarray(y) - theta[:, 0]) / theta[:, 1] > 4.5):
            raise _NumericalEvaluationError("far tail not representable")
        return self._law.evaluate_natural(y, theta, plan, derivative_order=derivative_order)


class _NoProbabilityAtTwo(_Wrapped):
    """NegativeBinomialLS whose log likelihood marks the count 2 invalid."""

    def evaluate_natural(self, y, theta, plan, derivative_order):
        evaluation = self._law.evaluate_natural(y, theta, plan, derivative_order=derivative_order)
        return SimpleNamespace(
            reported_log_likelihood=evaluation.reported_log_likelihood, valid=np.asarray(y) != 2
        )


class _InfiniteMean:
    """A law with an infinite mean and a finite variance, which no family has."""

    parameters = GaussianLS().parameters
    capabilities = SimpleNamespace(cdf=False, quantile=False)
    default_prediction_name = "conditional_mean"

    def default_prediction(self, theta):
        return np.full(len(theta), np.inf)

    def variance(self, theta):
        return theta[:, 1] ** 2


def _counted(family, name):
    """``family`` with ``name`` counting its calls in ``family.calls``."""
    wrapped = _Wrapped(family)
    wrapped.calls = 0
    method = getattr(family, name)

    def counting(*args, **kwargs):
        wrapped.calls += 1
        return method(*args, **kwargs)

    setattr(wrapped, name, counting)
    return wrapped


def _cases() -> dict[str, tuple[type, dict, tuple[float, ...]]]:
    cases = {}
    for name, (cls, options, natural, _) in _SCALAR_LAWS.items():
        if not draws_amounts(cls(**options)):
            continue
        cases[name] = (cls, options, natural)
        for variant in _VARIANTS.get(name, ()):
            cases[f"{name}{list(variant)}"] = (cls, options, variant)
    # The limit binds at the base knots, and refinement relaxes it.
    cases["two bumps, gap 2.5"] = (_TwoBumps, {"gap": 2.5}, (0.0, 1.0))
    return cases


CASES = _cases()


@functools.cache
def _case(name: str):
    cls, options, natural = CASES[name]
    family = cls(**options)
    theta = np.asarray([natural], dtype=np.float64)
    scale = amount_scale(family)
    return family, theta, scale, law_tables(family, theta, scale=scale, tolerance=TOLERANCE)[0]


def _hermite_slope(u0, u1, t0, t1, d0, d1, x):
    h = u1 - u0
    s = (x - u0) / h
    return (
        (6 * s * s - 6 * s) * t0 / h
        + (3 * s * s - 4 * s + 1) * d0
        + (6 * s - 6 * s * s) * t1 / h
        + (3 * s * s - 2 * s) * d1
    )


def _quantile(family, theta, zero, x):
    p = np.minimum(zero + (1.0 - zero) * expit(x), np.nextafter(1.0, 0.0))
    return np.asarray(family.quantile(p, np.repeat(theta, len(x), axis=0)), dtype=np.float64)


@functools.cache
def _probes(name: str) -> dict[str, np.ndarray]:
    """Each error at 15 interior points of every interval."""
    family, theta, scale, table = _case(name)
    u, t, d = (np.asarray(table[key]) for key in ("u", "t", "slope"))
    zero = table["zero"]
    interval = np.repeat(np.arange(len(u) - 1), 15)
    x = u[interval] + (u[interval + 1] - u[interval]) * np.tile(np.arange(1, 16) / 16, len(u) - 1)
    ends = (
        u[interval],
        u[interval + 1],
        t[interval],
        t[interval + 1],
        d[interval],
        d[interval + 1],
    )
    t_hat = hermite(*ends, x)
    q = _quantile(family, theta, zero, x)
    log10 = scale == "log10"
    ok = np.isfinite(q) & (q > 0 if log10 else True)
    q, x, t_hat, ends = q[ok], x[ok], t_hat[ok], tuple(e[ok] for e in ends)
    q_hat = 10.0**t_hat if log10 else t_hat
    if log10:
        q_error = np.abs(q_hat - q) / q
    else:
        quartiles = np.array([0.269, 0.731])
        x_quartiles = np.log(quartiles) - np.log1p(-quartiles)
        iqr = float(np.diff(_quantile(family, theta, zero, x_quartiles)).item())
        q_error = np.abs(q_hat - q) / np.maximum(np.abs(q), iqr)
    rows = np.repeat(theta, len(x), axis=0)
    conditional = (np.asarray(family.cdf(q_hat, rows)) - zero) / (1.0 - zero)
    u_error = np.abs(np.log(conditional) - np.log1p(-conditional) - x)
    p = expit(x)
    drawn = (1.0 - zero) * p * (1.0 - p) / _hermite_slope(*ends, x)
    jacobian = q_hat * math.log(10.0) if log10 else 1.0
    density = np.exp(log_density(family, q_hat, rows)) * jacobian
    return {"q": q_error, "u": u_error, "density": np.abs(drawn / density - 1.0)}


@pytest.mark.parametrize("name", CASES)
def test_a_table_follows_its_family_and_stays_monotone(name):
    """A law table that drifts past tolerance or breaks monotone slope bounds would plot
    inaccurate or non-monotone quantiles, CDFs or densities in the editor."""
    probes, table = _probes(name), _case(name)[3]
    worst = {key: float(errors.max()) for key, errors in probes.items()}
    print(f"{name}: {worst}, knots {len(table['u'])}")
    assert worst["q"] <= 2 * TOLERANCE
    assert worst["u"] <= 2 * TOLERANCE
    assert worst["density"] <= 1e-2

    u, t, d = (np.asarray(table[key]) for key in ("u", "t", "slope"))
    assert len(u) >= 2
    assert np.all(np.diff(u) > 0)
    assert np.all(np.diff(t) >= 0)
    assert np.all(np.isfinite(d)) and np.all(d >= 0)
    secant = np.diff(t) / np.diff(u)
    rising = secant > 0
    alpha, beta = d[:-1][rising] / secant[rising], d[1:][rising] / secant[rising]
    assert np.all(alpha**2 + beta**2 <= 9 * (1 + 1e-12))
    # A flat interval would need flat ends to stay monotone.
    assert np.all(d[:-1][~rising] == 0) and np.all(d[1:][~rising] == 0)


def test_the_limit_binds_where_the_density_all_but_vanishes():
    family, theta = _TwoBumps(4.0), np.array([[0.0, 1.0]])
    table = law_tables(family, theta, scale="linear", tolerance=TOLERANCE)[0]
    u, t, d = (np.asarray(table[key]) for key in ("u", "t", "slope"))
    p = expit(u)
    exact = p * (1 - p) / np.exp(log_density(family, t, np.repeat(theta, len(u), axis=0)))
    assert np.any(d < exact * (1 - 1e-6))
    secant = np.diff(t) / np.diff(u)
    assert np.all((d[:-1] / secant) ** 2 + (d[1:] / secant) ** 2 <= 9 * (1 + 1e-12))
    s = np.linspace(0.0, 1.0, 65)[:, None]
    drawn = hermite(u[:-1], u[1:], t[:-1], t[1:], d[:-1], d[1:], u[:-1] + s * np.diff(u))
    assert np.all(np.diff(drawn, axis=0) >= -1e-12)
    # The trough needs more than MAX_SPLITS halvings, and the table says so.
    assert table["error"] > TOLERANCE


def test_underflowed_quantiles_are_dropped_and_extrapolated():
    table = _case("GammaLS[1000.0, 15.0]")[3]
    assert np.all(np.isfinite(table["t"])) and np.all(np.isfinite(table["slope"]))
    json.dumps(table, allow_nan=False)
    # At the base knot below the first, the gamma's quantile underflows float64.
    assert table["u"][0] > -U_LIMIT
    below = BASE[BASE < table["u"][0]][-1:]
    assert len(below) == 1
    quantile = np.asarray(GammaLS().quantile(expit(below), [[1000.0, 15.0]]))
    assert quantile[0] < np.finfo(np.float64).tiny


@pytest.mark.parametrize("natural", [(500.0, 2.0, 1.5), (1.0, 2.0, 1.5)])
def test_atom_mass_and_positive_part(natural):
    family = TweedieLSS()
    theta = np.array([natural])
    table = law_tables(family, theta, scale="log10", tolerance=TOLERANCE)[0]
    zero = family.cdf(np.zeros(1), theta) - family.cdf_left_limit(np.zeros(1), theta)
    assert table["zero"] == pytest.approx(float(zero[0]), rel=1e-15)
    assert table["zero"] > 0
    u = np.asarray(table["u"])
    p = table["zero"] + (1.0 - table["zero"]) * expit(u)
    q = np.asarray(family.quantile(p, np.repeat(theta, len(u), axis=0)))
    np.testing.assert_allclose(10.0 ** np.asarray(table["t"]), q, rtol=1e-12)
    # The slopes are the law above the atom: the drawn mass between two knots is
    # (1 - zero) times the chance between them, as the family integrates it.
    rows = np.repeat(theta, len(u), axis=0)
    density = np.exp(log_density(family, 10.0 ** np.asarray(table["t"]), rows))
    drawn = (1.0 - table["zero"]) * expit(u) * expit(-u) / np.asarray(table["slope"])
    np.testing.assert_allclose(
        drawn, density * 10.0 ** np.asarray(table["t"]) * math.log(10.0), rtol=1e-9
    )


def test_unverifiable_intervals_are_counted():
    left, right = BASE[BASE_KNOTS // 2], BASE[BASE_KNOTS // 2 + 1]
    family = _NoQuantileAt(GaussianLS(), hole=left + (right - left) * 0.5)
    table = law_tables(family, np.array([[50.0, 200.0]]), scale="linear", tolerance=TOLERANCE)[0]
    u = np.asarray(table["u"])
    # The base interval with the hole at its midpoint is kept whole and unchecked;
    # every other interval was checked.
    assert table["unchecked"] == 1
    assert np.any((u[:-1] == left) & (u[1:] == right))
    plain = law_tables(GaussianLS(), np.array([[50.0, 200.0]]), scale="linear", tolerance=TOLERANCE)
    assert plain[0]["unchecked"] == 0
    json.dumps(table, allow_nan=False)


def test_refusals_cost_about_one_call_each():
    """Every row refuses its two outermost upper knots; the rest of each table stands."""
    rows = np.column_stack([np.linspace(-50.0, 50.0, 20), np.linspace(1.0, 300.0, 20)])
    family = _counted(_RefusesFarTail(GaussianLS()), "evaluate_natural")
    tables = law_tables(family, rows, scale="linear", tolerance=TOLERANCE)
    plain = law_tables(GaussianLS(), rows, scale="linear", tolerance=TOLERANCE)
    beyond = norm.isf(expit(-BASE)) > 4.5
    assert beyond.sum() == 2
    for table, whole in zip(tables, plain, strict=True):
        assert table["u"][-1] == BASE[~beyond][-1]
        kept = [i for i, u in enumerate(whole["u"]) if u <= table["u"][-1]]
        assert table["u"] == [whole["u"][i] for i in kept]
        # The readouts past the last knot are extrapolated, and the table says how many it lost.
        assert (table["unchecked"], whole["unchecked"]) == (2, 0)
        np.testing.assert_allclose(table["t"], [whole["t"][i] for i in kept], rtol=1e-12)
    refused = int(beyond.sum()) * len(rows)
    # One call per round, plus about 2 log2(n) + 1.5 k to isolate k refusals among n
    # points; halving them apart would cost about 2 k log2(n / k), here 310.
    n = len(rows) * BASE_KNOTS
    assert family.calls <= MAX_SPLITS + 1 + 2 * math.log2(n) + 1.5 * refused


def test_refinement_reaches_the_kink():
    table = _case("TwoPieceNormalLSS[50.0, 200.0, 0.7]")[3]
    assert len(table["u"]) > BASE_KNOTS
    assert 0 < table["error"] <= TOLERANCE


def test_an_amount_below_float64_is_not_a_missing_check():
    # The gamma's lowest quantiles underflow to 0, which the extrapolated table reads too; the
    # log-normal's highest overflow, and a readout there is only approximate.
    assert _case("GammaLS[1000.0, 15.0]")[3]["u"][0] > -U_LIMIT
    assert _case("GammaLS[1000.0, 15.0]")[3]["unchecked"] == 0
    wide = law_tables(
        LogNormalLS(parametrisation="location"),
        np.array([[0.0, 250.0]]),
        scale="log10",
        tolerance=TOLERANCE,
    )[0]
    assert wide["u"][-1] < U_LIMIT
    assert wide["unchecked"] == np.sum(BASE > wide["u"][-1])


# A mean-form generalized gamma has no law where its mean does not exist, though every
# parameter is inside its own support; the family refuses it with its own error.
_NO_LAW = (1270.0, 0.66, -2.04)


def test_a_row_the_family_has_no_law_for_is_empty_beside_the_others():
    family = GeneralizedGammaLSS()
    with pytest.raises(ValueError, match="mean"):
        family.quantile(np.array([0.5]), np.array([_NO_LAW]))
    counted = _counted(family, "quantile")
    rows = np.array([_NO_LAW, (1000.0, 0.05, -10.0), (1000.0, 0.6, 0.5)])
    refused, steep, plain = law_tables(counted, rows, scale="log10", tolerance=TOLERANCE)
    assert refused["u"] == refused["t"] == refused["slope"] == []
    alone = law_tables(family, rows[2:], scale="log10", tolerance=TOLERANCE)[0]
    assert plain["u"] == alone["u"] and plain["error"] <= TOLERANCE
    assert len(steep["u"]) >= BASE_KNOTS and steep["unchecked"] == 0
    # The row is refused once, not at every knot.
    assert counted.calls < BASE_KNOTS
    moments = law_moments(family, rows, scale="log10")
    assert moments[0] == {"mean": None, "spread": None}
    assert moments[1]["mean"] == 1000.0 and moments[1]["spread"] == "infinite"
    assert moments[2]["mean"] == 1000.0 and moments[2]["spread"] > 0


_EXTREMES = {
    "log10": (1e-300, 1e-200, 0.05, 3.0, 1e3, 1e200, 1e300),
    "linear": (-1e300, -30.0, 0.0, 2.0, 800.0, 1e20, 1e300),
}


@pytest.mark.parametrize("name", list(_SCALAR_LAWS))
def test_no_parameters_inside_their_supports_raise(name):
    """Whatever a family refuses, or float64 cannot hold, stays inside the row that asked."""
    cls, options, _, _ = _SCALAR_LAWS[name]
    family = cls(**options)
    values = []
    for spec in family.parameters:
        low, high = spec.support.lower, spec.support.upper
        if low is not None and high is not None:
            values.append(tuple(low + (high - low) * f for f in (1e-6, 0.3, 0.999)))
        else:
            values.append(_EXTREMES["linear" if low is None else "log10"])
    theta = np.array(list(itertools.product(*values)))
    scale = amount_scale(family)
    if draws_counts(family):
        tables = count_tables(family, theta)
    else:
        tables = law_tables(family, theta, scale=scale, tolerance=DRAWING_TOLERANCE)
        assert any(table["u"] for table in tables)
    json.dumps([tables, law_moments(family, theta, scale=scale)], allow_nan=False)


def test_rows_are_tabulated_alone():
    """A row's table is the same beside other rows, including one the family refuses."""
    for family, rows in (
        (GammaLS(), [[1000.0, 0.6], [20.0, 3.0]]),
        (TwoPieceNormalLSS(), [[50.0, 200.0, 0.7], [-3.0, 0.5, -0.4]]),
    ):
        scale = amount_scale(family)
        together = law_tables(family, np.array(rows), scale=scale, tolerance=TOLERANCE)
        for row, table in zip(rows, together, strict=True):
            alone = law_tables(family, np.array([row]), scale=scale, tolerance=TOLERANCE)[0]
            # The same knots; values to rounding, since vectorised maths rounds by position.
            assert table["zero"] == alone["zero"] and table["u"] == alone["u"]
            for key in ("t", "slope"):
                np.testing.assert_allclose(table[key], alone[key], rtol=1e-12, atol=0)
            assert table["error"] == pytest.approx(alone["error"], rel=1e-6)
        # A scale of zero is outside the family's support: that row alone has no table,
        # and the family never sees it.
        refused = [rows[0], [rows[1][0], 0.0, *rows[1][2:]]]
        tables = law_tables(family, np.array(refused), scale=scale, tolerance=TOLERANCE)
        assert (
            tables[0] == law_tables(family, np.array(rows[:1]), scale=scale, tolerance=TOLERANCE)[0]
        )
        assert tables[1]["u"] == tables[1]["t"] == tables[1]["slope"] == []
        json.dumps(tables, allow_nan=False)


def test_an_invalid_count_has_no_probability():
    family = _NoProbabilityAtTwo(NegativeBinomialLS())
    mean, theta = 3.0, 2.0
    table = count_tables(family, np.array([[mean, theta]]))[0]
    k = np.arange(len(table["pmf"]))
    expected = nbinom.pmf(k, n=theta, p=theta / (theta + mean))
    expected[2] = 0.0
    np.testing.assert_allclose(table["pmf"], expected, rtol=1e-12, atol=0)
    assert table["sf"][3] == pytest.approx(1.0 - expected[0] - expected[1], rel=1e-14)
    json.dumps(table, allow_nan=False)


def test_counts_sum_to_one():
    family = NegativeBinomialLS()
    mean, theta = 3.0, 2.0
    table = count_tables(family, np.array([[mean, theta]]))[0]
    k = np.arange(len(table["pmf"]))
    np.testing.assert_allclose(
        table["pmf"], nbinom.pmf(k, n=theta, p=theta / (theta + mean)), rtol=1e-12
    )
    for index, tail in enumerate(table["sf"]):
        assert tail + math.fsum(table["pmf"][:index]) == pytest.approx(1.0, abs=1e-15)
    assert table["sf"][0] == 1.0
    json.dumps(table, allow_nan=False)


_COUNT_FAMILIES = {
    "poisson": (PoissonLS(), (), lambda m: poisson(m)),
    "negative binomial": (NegativeBinomialLS(), (20.0,), lambda m: nbinom(20.0, 20.0 / (20.0 + m))),
}


@pytest.mark.parametrize("name", _COUNT_FAMILIES)
@pytest.mark.parametrize("mean", [20.0, 177.0, 5000.0, 1e9])
def test_high_counts_are_drawn_in_round_groups_that_hold_nearly_all_the_chance(name, mean):
    """Bars of one count each reached 12 and showed nothing of a law whose average is 177."""
    family, others, law = _COUNT_FAMILIES[name]
    edges, chance = count_groups(family, np.array([[mean, *others]]))
    (width,) = set(np.diff(edges).tolist())
    assert width / 10.0 ** math.floor(math.log10(width)) in (1.0, 2.0, 5.0)
    assert np.all(edges % width == 0.0) and 8 <= len(edges) - 1 <= 21
    assert 1.0 - chance.sum() <= 2.0e-4
    expected = np.diff(law(mean).cdf(edges - 1.0))
    np.testing.assert_allclose(chance[0], expected, rtol=1e-6, atol=1e-12)


def test_low_counts_need_no_groups_and_one_high_row_groups_them_all():
    family = NegativeBinomialLS()
    low, high, lost = [0.05, 1.0], [177.0, 20.0], [np.nan, np.nan]
    assert count_groups(family, np.array([low, [1.5, 1.0], lost])) is None
    edges, chance = count_groups(family, np.array([low, high, lost]))
    assert edges[0] == 0.0 and edges[-1] > 177.0
    np.testing.assert_allclose(chance.sum(axis=1), [1.0, 1.0, 0.0], rtol=2e-4)


def test_a_row_whose_parameters_describe_no_law_has_no_table_moments_or_groups():
    """A hurdle's overall mean is above its chance of a count above 0; 0.5 beside 0.8 is no law."""
    family = Hurdle(PoissonLS(), parametrisation="mean")
    theta = np.array([[0.5, 0.2], [177.0, 0.2]])
    assert count_tables(family, theta)[0] == {"pmf": [], "sf": []}
    assert law_moments(family, theta, scale="linear")[0]["mean"] is None
    lost = np.full((1, 2), np.nan)
    assert (
        count_tables(family, lost) == [{"pmf": [], "sf": []}] and count_groups(family, lost) is None
    )
    _, chance = count_groups(family, theta)
    assert not chance[0].any() and chance[1].sum() == pytest.approx(1.0, abs=2e-4)


def test_a_zero_inflated_law_keeps_its_zeros_in_the_first_group():
    family = ZIP()
    theta = np.array([[150.0, 0.25]])
    edges, chance = count_groups(family, theta)
    zero = float(family.cdf(np.zeros(1), theta)[0])
    assert edges[0] == 0.0 and zero > 0.2
    assert chance[0, 0] == pytest.approx(zero, rel=1e-9)


def test_infinite_moments_are_named():
    lomax = law_moments(LomaxLSS(), np.array([[1000.0, 0.9], [1000.0, 1.5]]), scale="log10")
    assert lomax[0]["mean"] == "infinite"
    assert lomax[1]["mean"] == pytest.approx(2000.0, rel=1e-12)
    assert lomax[1]["spread"] == "infinite"
    # An infinite variance is an infinite spread, whatever the mean.
    assert lomax[0]["spread"] == "infinite"
    # A finite variance about an infinite mean has no CV, and still a deviation.
    unbounded = np.array([[0.0, 2.0]])
    assert law_moments(_InfiniteMean(), unbounded, scale="log10")[0] == {
        "mean": "infinite",
        "spread": None,
    }
    assert law_moments(_InfiniteMean(), unbounded, scale="linear")[0]["spread"] == 2.0
    gaussian = law_moments(GaussianLS(), np.array([[50.0, 200.0]]), scale="linear")[0]
    assert gaussian == {"mean": pytest.approx(50.0), "spread": pytest.approx(200.0)}
    gamma = law_moments(GammaLS(), np.array([[1000.0, 0.6]]), scale="log10")[0]
    assert gamma == {"mean": pytest.approx(1000.0), "spread": pytest.approx(0.6)}
    lognormal = law_moments(LogNormalLS(), np.array([[1000.0, 0.6]]), scale="log10")[0]
    assert lognormal["spread"] == pytest.approx(0.658, abs=1e-3)
    two_piece = law_moments(TwoPieceLogNormalLSS(), np.array([[1000.0, 0.5, 0.2]]), scale="log10")
    assert two_piece[0] == {"mean": pytest.approx(1000.0), "spread": pytest.approx(0.585168256)}
    json.dumps(lomax + [gaussian, gamma, lognormal, *two_piece], allow_nan=False)
    # A finite CV is a number where its variance leaves float64, and not an infinite one.
    for family, row, cv in (
        (GammaLS(), (1e153, 15.0), 15.0),
        (GammaLS(), (1e200, 0.5), 0.5),
        (GammaLS(), (1e-200, 0.5), 0.5),
        (TweedieLSS(), (1e150, 1e84, 1.5), math.sqrt(1e9)),
    ):
        extreme = law_moments(family, np.array([row]), scale="log10")[0]
        assert extreme == {"mean": row[0], "spread": pytest.approx(cv, rel=1e-14)}


def test_a_cv_float64_cannot_tell_is_unknown_not_zero_or_infinite():
    """The CV does not depend on the mean; the variance it is read from leaves float64 at
    either extreme, in a family with no CV of its own."""
    small, plain, large = law_moments(
        GeneralizedGammaLSS(),
        np.array([[1e-200, 0.6, 1.0], [1000.0, 0.6, 1.0], [1e200, 0.6, 1.0]]),
        scale="log10",
    )
    # At shape 1 the law is a Weibull, of shape 1 / 0.6.
    weibull = math.sqrt(math.gamma(2.2) / math.gamma(1.6) ** 2 - 1.0)
    assert plain["spread"] == pytest.approx(weibull, rel=1e-12)
    assert (small, large) == ({"mean": 1e-200, "spread": None}, {"mean": 1e200, "spread": None})


@pytest.mark.parametrize(("form", "first"), [("mean", 1.0), ("location", -450.0)])
def test_a_lognormal_cv_can_fit_when_the_variance_overflows(form, first):
    """Both rows have mean 1. The CV is finite even when its square exceeds float64."""
    family = LogNormalLS(parametrisation=form)
    rows = np.array([[first, 30.0], [1.0 if form == "mean" else -722.0, 38.0]])
    large, beyond = law_moments(family, rows, scale="log10")
    # At sigma=30, exp(-900) is below one ulp of 1, so the CV rounds as exp(450).
    assert large["spread"] == pytest.approx(math.exp(450.0), rel=2 * np.finfo(float).eps)
    assert beyond["spread"] is None


@pytest.mark.parametrize("form", ["mean", "location"])
def test_a_lognormal_cv_reads_the_same_at_any_mean(form):
    """The family gives the CV from sigma alone, so a mean near float64's ends keeps it."""
    family = LogNormalLS(parametrisation=form)
    firsts = (1e-200, 1000.0, 1e200) if form == "mean" else (-460.0, 7.0, 460.0)
    moments = law_moments(family, np.array([[first, 0.6] for first in firsts]), scale="log10")
    expected = math.sqrt(math.expm1(0.36))
    assert [each["spread"] for each in moments] == pytest.approx([expected] * 3, rel=1e-14)


@pytest.mark.pins_behaviour
def test_a_lognormal_moment_past_float64_is_unknown_not_infinite():
    """Pin an unknown spread where a variance leaves float64: every moment of a log-normal, in one
    piece or two, is finite, so exp(722) is past float64 and not a divergence."""
    family = LogNormalLS(parametrisation="location")
    past = law_moments(family, np.array([[0.0, 38.0]]), scale="log10")[0]
    assert past == {"mean": None, "spread": None}
    wide = law_moments(TwoPieceLogNormalLSS(), np.array([[1000.0, 15.0, 0.85]]), scale="log10")[0]
    assert wide == {"mean": 1000.0, "spread": None}


def test_a_deviation_float64_cannot_tell_is_unknown():
    family = GaussianLS(scale_floor=0.0)
    rows = np.array([[0.0, 1e-200], [0.0, 1e200], [1e200, 1.0]])
    spreads = [each["spread"] for each in law_moments(family, rows, scale="linear")]
    assert spreads == [None, None, 1.0]
    # A divergent variance is still infinite at any scale its amounts can be squared at.
    lomax = law_moments(LomaxLSS(), np.array([[1e-200, 1.5], [1e100, 1.5]]), scale="log10")
    assert [each["spread"] for each in lomax] == ["infinite", "infinite"]


def test_scale_follows_the_declared_support():
    for family in (GaussianLS(), TwoPieceNormalLSS()):
        assert amount_scale(family) == "linear"
    for family in (
        GammaLS(),
        LogNormalLS(),
        GeneralizedGammaLSS(),
        GeneralizedParetoLSS(),
        LogLogisticLSS(),
        LomaxLSS(),
        TweedieLSS(),
        TwoPieceLogNormalLSS(),
    ):
        assert amount_scale(family) == "log10"
        assert draws_amounts(family) and not draws_counts(family)
    counts = NegativeBinomialLS()
    assert amount_scale(counts) == "linear"
    assert draws_counts(counts) and not draws_amounts(counts)

    class Undeclared:
        pass

    assert amount_scale(Undeclared()) == "linear"
    assert not draws_counts(Undeclared())
