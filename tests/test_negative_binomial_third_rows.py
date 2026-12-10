"""Compiled negative binomial third-derivative rows for the LAML gradient pass.

``third_predictor_rows`` writes each row's third derivatives on its log mean and log size,
and a bound on the error of the one entry not in closed form, the size's thrice. Each entry
is held to the row's log-likelihood differentiated in mpmath, and to the natural route
(``negative_binomial_certified_predictor_curvature_directional``), which evaluates the same
formulas from NumPy's exponentials and whose certificate a gradient pass reports.
"""

from __future__ import annotations

import itertools
import math
from unittest import mock

import numpy as np
import pytest

mp = pytest.importorskip("mpmath")

from superglm._parallel import parallel_config  # noqa: E402
from superglm.distributional.families import NegativeBinomialLS  # noqa: E402
from superglm.distributional.family import (  # noqa: E402
    COMPLETE_OBSERVATION,
    bounded_observation,
)
from superglm.distributional.observation import ResponseBounds  # noqa: E402
from superglm.distributional.smoothing import derivatives as derivatives_module  # noqa: E402
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights  # noqa: E402
from superglm.links import IdentityLink, LogLink  # noqa: E402
from tests import _route_edges as edges  # noqa: E402
from tests._distributional_family_kernels import negative_binomial as nb_kernel  # noqa: E402

U = 2.0**-53
# A closed-form entry's roundings on the kernel's longest path: the two exponentials (an ulp
# each) and a prior weight's two products, each carried into at most 5/2 of itself by
# ``(count + size) q p (p - q)``, 11 for the formula and one for a frequency weight.
ALLOWANCE = 32.0
# The bound is a sum of products of positive terms, its highest power the 13th of the ratio.
BOUND_ALLOWANCE = 512.0
LINKS = (LogLink(), LogLink())


def _kernel(columns, semantics):
    """``(completed, values, error)`` of the compiled rows over ``columns = (count, eta_mean,
    eta_theta, weight)``, as a gradient pass reads them."""
    count, eta_mean, eta_theta, weight = (np.asarray(c, dtype=np.float64) for c in columns)
    rows = nb_kernel.negative_binomial_predictor_rows(count, weight, semantics, 0.0)
    values, error = np.full((2, len(count), 3), np.nan), np.full(len(count), np.nan)
    evaluate = rows.blocks(np.column_stack((eta_mean, eta_theta)), values, error)
    return evaluate(0, len(count)), values, error


def _natural_rows(columns, semantics):
    """The natural route's values along both axes, and the size's certificate."""
    count, eta_mean, eta_theta, weight = (np.asarray(c, dtype=np.float64) for c in columns)
    units = np.zeros((2, len(count), 2))
    units[0, :, 0] = units[1, :, 1] = 1.0
    values, certificate = nb_kernel.negative_binomial_certified_predictor_curvature_directional(
        count, np.column_stack((eta_mean, eta_theta)), units, weight, semantics
    )
    return values, certificate[1, :, 2]


def _scales(columns, semantics):
    """Each entry's scale, ``(2, n, 3)``: its closed form with its terms added in magnitude,
    zero for the entry that carries its own bound. A row past its Poisson limit, read at a
    surrogate size, is within ``2^-52`` of its ``count + 2 mean``."""
    count, eta_mean, eta_theta, weight = (np.asarray(c, dtype=np.float64) for c in columns)
    scale, mass = (weight, 1.0) if semantics == "prior" else (np.ones_like(weight), weight)
    mean, size = scale * np.exp(eta_mean), scale * np.exp(eta_theta)
    share, rest = mean / (mean + size), size / (mean + size)
    limit = np.maximum(mean, count - 1.0) < 2.0**-52 * size
    pure = mass * np.where(limit, count + 2.0 * mean, (count + size) * share * rest)
    mixed = mass * np.where(limit, 1.0, share * rest) * (count + 2.0 * mean)
    bounded = np.where(limit, mixed, 0.0)
    return np.stack((np.stack((pure, mixed, mixed), 1), np.stack((mixed, mixed, bounded), 1)))


def _edge_grid(semantics):
    """Counts 0, 1, 2, a few and a few hundred, with ``max(mean, count - 1)/size`` from the
    near-geometric end through the series' start (``1/16``) and the Poisson limit
    (``2^-52``), either side of each, at tiny, ordinary and huge means."""
    switches = (math.log(16.0), 52.0 * math.log(2.0))
    beyond = (-60.0, -3.0, 8.0, 20.0, 45.0, *(s + d for s in switches for d in (-1e-9, 1e-9)))
    weights = itertools.cycle((1e-3, 1.0, 1e3) if semantics == "prior" else (1.0, 3.0, 2.0**40))
    rows = []
    for count, eta_mean, past in itertools.product(
        (0.0, 1.0, 2.0, 7.0, 300.0), (-90.0, -3.0, 0.0, 5.0, 90.0), beyond
    ):
        weight = next(weights)
        scale = weight if semantics == "prior" else 1.0
        reach = max(math.exp(eta_mean) * scale, count - 1.0)
        rows.append((count, eta_mean, math.log(reach / scale) + past, weight))
    return tuple(zip(*rows, strict=True))


def _differentiated(count, eta_mean, eta_theta, weight, prior):
    """The row's ``l_aaa, l_aab, l_abb, l_bbb`` (``a`` the log mean, ``b`` the log size) by
    central differences of its log-likelihood, step ``2^-64``."""
    with mp.workprec(900):
        step = mp.ldexp(1, -64)
        scale, mass = (mp.mpf(weight), mp.mpf(1)) if prior else (mp.mpf(1), mp.mpf(weight))
        y = int(count)
        means = {i: scale * mp.exp(mp.mpf(eta_mean) + i * step) for i in range(-2, 3)}
        sizes = {j: scale * mp.exp(mp.mpf(eta_theta) + j * step) for j in range(-2, 3)}
        # log Gamma(y + size) - log Gamma(size)
        rising = {j: mp.log(mp.fprod(size + k for k in range(y))) for j, size in sizes.items()}

        def f(i, j):
            mean, size = means[i], sizes[j]
            total = mean + size
            return mass * (rising[j] + y * mp.log(mean / total) - size * mp.log1p(mean / size))

        thirds = (
            f(2, 0) - 2 * f(1, 0) + 2 * f(-1, 0) - f(-2, 0),
            f(1, 1) - 2 * f(0, 1) + f(-1, 1) - f(1, -1) + 2 * f(0, -1) - f(-1, -1),
            f(1, 1) - 2 * f(1, 0) + f(1, -1) - f(-1, 1) + 2 * f(-1, 0) - f(-1, -1),
            f(0, 2) - 2 * f(0, 1) + 2 * f(0, -1) - f(0, -2),
        )
        return [float(third / (2 * step**3)) for third in thirds]


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_the_rows_match_mpmath_across_the_edges(semantics):
    """Every entry to ``ALLOWANCE`` units of ``u`` times its scale, the bounded one to its own
    bound, whose rounding terms count more units than the predictors' exponentials add."""
    columns = _edge_grid(semantics)
    completed, values, error = _kernel(columns, semantics)
    assert completed and np.all(np.isfinite(values)) and np.all(error > 0.0)
    allowed = ALLOWANCE * U * _scales(columns, semantics)
    allowed[1, :, 2] += error
    for i, row in enumerate(zip(*columns, strict=True)):
        aaa, aab, abb, bbb = _differentiated(*row, semantics == "prior")
        reference = -np.array([[aaa, aab, abb], [aab, abb, bbb]])
        assert np.all(np.abs(values[:, i] - reference) <= allowed[:, i]), (row, reference)


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_the_rows_and_their_bound_are_the_natural_routes(semantics):
    """Over the compiled curvature's edge grid (``tests/_route_edges.py``) and this module's:
    every entry to its rounding, and the bound to its own, so each row takes the series, the
    recurrence or its Poisson limit, which publishes zeros, as the natural route does."""
    grid = edges._nb_predictor_grid
    wide = grid if semantics == "prior" else edges._frequency(grid)
    for columns in (wide(False), _edge_grid(semantics)):
        completed, values, error = _kernel(columns, semantics)
        natural, bound = _natural_rows(columns, semantics)
        assert completed
        allowed = ALLOWANCE * U * _scales(columns, semantics)
        allowed[1, :, 2] += error + bound
        assert np.all(np.abs(values - natural) <= allowed)
        np.testing.assert_array_equal(values == 0.0, natural == 0.0)
        np.testing.assert_allclose(error, bound, rtol=BOUND_ALLOWANCE * U)


_EDGE = 450.0 * math.log(2.0)  # the domain's edge, ``2^450``, on a log link


@pytest.mark.parametrize(
    ("inside", "outside"),
    [
        ((2.0, _EDGE - 0.01, 0.0, 1.0), (2.0, _EDGE + 0.01, 0.0, 1.0)),
        ((0.0, 0.01 - _EDGE, 0.0, 1.0), (0.0, -0.01 - _EDGE, 0.0, 1.0)),
        ((1.0, 0.0, 0.01 - _EDGE, 1.0), (1.0, 0.0, -0.01 - _EDGE, 1.0)),
        # A weight past it, though the mean and the size it scales stay inside.
        ((1.0, 10.0, 10.0, 2.0**-450), (1.0, 10.0, 10.0, 2.0**-451)),
        ((0.0, _EDGE - 2.0, 0.0, 4.0), (0.0, _EDGE - 1.0, 0.0, 4.0)),
        # A size past the domain is served at its Poisson limit while the surrogate is inside,
        # and refused where its link leaves it infinite.
        ((0.0, 270.0, 320.0, 1.0), (0.0, 280.0, 348.0, 1.0)),
        ((1.0, 0.0, 700.0, 1.0), (1.0, 0.0, 710.0, 1.0)),
        ((1.0, 0.0, 0.0, 1.0), (1.0, np.nan, 0.0, 1.0)),
        ((1.0, 0.0, 0.0, 1.0), (1.0, 0.0, np.nan, 1.0)),
    ],
)
def test_the_rows_refuse_what_the_natural_route_refuses(inside, outside):
    """Either side of each edge of the domain, the natural route's refusal and the kernel's."""
    columns = tuple([value] for value in inside)
    assert _kernel(columns, "prior")[0]
    assert np.all(np.isfinite(_natural_rows(columns, "prior")[0]))
    columns = tuple([value] for value in outside)
    assert not _kernel(columns, "prior")[0]
    with pytest.raises((ValueError, FloatingPointError)):
        _natural_rows(columns, "prior")


def test_rows_that_are_not_the_predictors_decline():
    """One count more than the predictors' rows, and one fewer (which would read past it): the
    kernel declines before it reads a row."""
    for counts in (3, 1):
        ones = np.ones(counts)
        rows = nb_kernel.negative_binomial_predictor_rows(ones, ones, "prior", 0.0)
        values, error = np.full((2, 2, 3), np.nan), np.full(2, np.nan)
        assert not rows.blocks(np.zeros((2, 2)), values, error)(0, 2)
        assert np.all(np.isnan(values)) and np.all(np.isnan(error))


# ---------------------------------------------------------------- the gradient pass


def _plan(y, weights=None, semantics="prior", observation=COMPLETE_OBSERVATION):
    resolved = resolve_likelihood_weights(
        weights, n_observations=len(y), contract=WeightContract(semantics)
    )
    return NegativeBinomialLS().bind_likelihood(y[resolved.input_positions], resolved, observation)


def _book_rows(n=1000, seed=3):
    rng = np.random.default_rng(seed)
    eta = np.column_stack((rng.normal(-1.5, 0.6, n), rng.normal(0.5, 1.5, n)))
    return rng.poisson(0.4, n).astype(np.float64), eta


def _first(y, eta, plan, links=LINKS):
    return derivatives_module._analytic_first_derivative(
        NegativeBinomialLS(), y, eta, links, plan, len(y), 2
    )


def _natural(y, eta, plan, links=LINKS):
    """The natural route's axes: the family without its compiled rows."""
    with mock.patch.object(NegativeBinomialLS, "predictor_third_rows", lambda *args: None):
        return _first(y, eta, plan, links)


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_a_negative_binomial_gradient_pass_takes_the_compiled_rows_in_blocks(
    monkeypatch, semantics
):
    """Blocks of 97 rows (a ragged last block) on the crew, at one worker and four: each row
    and its bound where one call over every row writes them, the same bits at both, and the
    natural route's values and certificate to their rounding. The rows of zero weight are the
    plan's to drop, before either route."""
    monkeypatch.setattr(derivatives_module, "_THIRD_ROW_BLOCK", 97)
    y, eta = _book_rows()
    weights = np.random.default_rng(5).integers(0, 4, len(y)).astype(np.float64)
    plan = _plan(y, weights, semantics)
    kept = weights > 0.0
    y, eta, weights = y[kept], eta[kept], weights[kept]
    assert 600 < len(y) < 900
    calls = []
    blocks = nb_kernel.NegativeBinomialPredictorRows.blocks

    def counted(self, *args):
        evaluate = blocks(self, *args)
        return lambda first, last: calls.append((first, last)) or evaluate(first, last)

    monkeypatch.setattr(nb_kernel.NegativeBinomialPredictorRows, "blocks", counted)
    with parallel_config(n_jobs=1):
        one = _first(y, eta, plan)
    assert sorted(calls) == [(start, min(start + 97, len(y))) for start in range(0, len(y), 97)]
    with parallel_config(n_jobs=4):
        four = _first(y, eta, plan)
    columns = (plan.exact_count, *eta.T, weights)
    _, whole, error = _kernel(columns, semantics)
    allowed = ALLOWANCE * U * _scales(columns, semantics)
    allowed[1, :, 2] += 2.0 * error
    bounds = np.zeros_like(whole)
    bounds[1, :, 2] = error
    natural = _natural(y, eta, plan)
    for q in range(2):
        for values, certificate in (one.axes[q], four.axes[q]):
            np.testing.assert_array_equal(values, whole[q])
            np.testing.assert_array_equal(certificate, bounds[q])
        values, certificate = natural.axes[q]
        assert np.all(np.abs(whole[q] - values) <= allowed[q])
        np.testing.assert_allclose(bounds[q], certificate, rtol=BOUND_ALLOWANCE * U, atol=1e-300)
    assert one.stacked is not None and one.stacked.flags.c_contiguous


def test_a_row_both_routes_refuse_sends_the_pass_to_differences():
    """A mean past the domain: the compiled rows decline, the natural route refuses, and the
    pass differences."""
    y, eta = _book_rows()
    eta[17, 0] = _EDGE + 1.0
    plan = _plan(y)
    rows = NegativeBinomialLS().predictor_third_rows(y, plan, LINKS)
    assert not rows.blocks(eta, np.empty((2, len(y), 3)), np.empty(len(y)))(0, len(y))
    assert _first(y, eta, plan) is None
    assert _natural(y, eta, plan) is None


def test_other_links_and_censored_rows_keep_the_natural_route():
    """A link that is not the package's own log link, or a plan with a censored row: no compiled
    rows, so the natural route decides, and it refuses both."""

    class OwnLog(LogLink):
        pass

    family = NegativeBinomialLS()
    y, eta = _book_rows()
    plan = _plan(y)
    assert family.predictor_third_rows(y, plan, LINKS) is not None
    for links in ((IdentityLink(), LogLink()), (LogLink(), OwnLog())):
        assert family.predictor_third_rows(y, plan, links) is None
        assert _first(y, eta, plan, links) is None
    side = np.zeros(len(y))
    side[0] = 1.0
    bounds = ResponseBounds.from_arrays(
        np.full(len(y), -np.inf), np.full(len(y), np.inf), side.astype(int)
    )
    plan = _plan(y, observation=bounded_observation(bounds))
    assert family.predictor_third_rows(y, plan, LINKS) is None
    assert _first(y, eta, plan) is None
