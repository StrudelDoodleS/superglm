"""Compiled Tweedie third-derivative rows for the LAML gradient pass.

``_tweedie_third_predictor_rows`` writes each row's third derivatives on its predictors, the
derivative of the published windowed curvature along each predictor axis, from the predictors
alone. Each entry is held against mpmath (``tests/_tweedie_third_oracle.py``) to ``ALLOWANCE``
units of ``u`` times its formula's scale. A gradient pass takes the rows on the fit's crew; a
row they decline sends the pass to the natural route, which then decides as before.
"""

from __future__ import annotations

import itertools
import math
import threading
from functools import partial
from types import SimpleNamespace
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("mpmath")

from superglm._parallel import parallel_config  # noqa: E402
from superglm.distributional.families import TweedieLSS  # noqa: E402
from superglm.distributional.family import COMPLETE_OBSERVATION  # noqa: E402
from superglm.distributional.kernels import _tweedie_numba as compiled  # noqa: E402
from superglm.distributional.kernels import tweedie as tweedie_kernel  # noqa: E402
from superglm.distributional.smoothing import derivatives as derivatives_module  # noqa: E402
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights  # noqa: E402
from superglm.links import LogLink  # noqa: E402
from tests import _tweedie_third_oracle as oracle  # noqa: E402

U = 2.0**-53
# Twice the roundings on the kernel's longest path (a closed part's exponential and products,
# its sum with a series moment, the link's three factors, the weight): within gamma_32 of the
# formula's scale, which already carries each exponential's and moment's conditioning.
ALLOWANCE = 32.0
WINDOW = compiled._THIRD_ROW_WINDOW
LOW, HIGH = math.exp(-WINDOW), math.exp(WINDOW)
WEIGHTS = {"prior": (LOW, 1.0, HIGH), "frequency": (1.0, 7.0, 2.0**52)}


def _kernel(columns, semantics, log_cutoff=37.0, max_terms=100_000):
    """``(completed, values)`` of the compiled rows over ``columns = (y, eta_mu, eta_phi,
    eta_p, weight)``, in one call with the operands a fit passes."""
    y, eta_mu, eta_phi, eta_p, weight = (np.asarray(c, dtype=np.float64) for c in columns)
    link = oracle.LINK
    values = np.full((3, len(y), 6), np.nan)
    eta = tweedie_kernel._compiled_operand(np.column_stack((eta_mu, eta_phi, eta_p)).ravel())
    completed = compiled._tweedie_third_predictor_rows(
        tweedie_kernel._compiled_operand(y), tweedie_kernel._compiled_operand(weight),
        0 if semantics == "prior" else 1, eta.reshape(len(y), 3), 0, len(y),
        link.inverse(eta_p), link.deriv_inverse(eta_p), link.deriv2_inverse(eta_p),
        link.deriv3_inverse(eta_p), -1, link.lower, link.upper, max_terms, log_cutoff, values,
    )  # fmt: skip
    return completed, values


def _power(eta_p: float) -> float:
    return float(oracle.LINK.inverse(np.array([eta_p]))[0])


def _zero_rows(semantics):
    rows = list(
        itertools.product(
            (0.0,),
            (-WINDOW, -3.0, 0.0, 2.0, WINDOW),
            (-WINDOW, 0.0, WINDOW),
            (-36.0, -1.0, 0.0, 10.0, 36.0),
            WEIGHTS[semantics],
        )
    )
    # Means where ``t = m - 1/s`` and ``1 + s m`` vanish: the power's channels cancel there.
    for eta_p in (-10.0, 0.0, 10.0):
        s = 2.0 - _power(eta_p)
        rows += [(0.0, 1.0 / s, 0.0, eta_p, 1.0), (0.0, -1.0 / s, 0.0, eta_p, 1.0)]
    return rows


def _positive_rows(semantics):
    """Series rows at the window's corners and near a book's, whose window holds at most 300
    terms (the reference sums it by hand). The series reads no mean, so the corners take the
    mean's three values in turn rather than in product."""
    corners = itertools.product(
        (LOW, 1.0, HIGH), (-WINDOW, 0.0, WINDOW), (-36.0, 0.0, 36.0), WEIGHTS[semantics][::2]
    )
    means = itertools.cycle((-WINDOW, 0.0, WINDOW))
    book = itertools.product(
        (10.0, 1.0e3, 1.0e5), (math.log(250.0),), (4.0, 7.0), (-1.0, 0.3), WEIGHTS[semantics][1:2]
    )
    rows = []
    for row in (*((y, next(means), *rest) for y, *rest in corners), *book):
        y, _, eta_phi, eta_p, weight = row
        rho = oracle.effective_rho(eta_phi, weight, semantics == "prior")
        # At p = 1.5 the series mode is 2 sqrt(y) exp(-rho); above 10^6, 300 steps lose
        # under 1 log unit (far short of the 37 cutoff), so skip walking millions of terms.
        power = _power(eta_p)
        if power == 1.5 and 2 * math.sqrt(y) * math.exp(-rho) > 1e6:
            continue
        try:
            lowest, highest = oracle.series_window(y, rho, power)
        except AssertionError:  # the walk refuses this row: the decline tests own it
            continue
        if highest - lowest < 300:
            rows.append(row)
    return rows


def _check_against_mpmath(rows, semantics, log_cutoff=37.0):
    completed, values = _kernel(tuple(zip(*rows, strict=True)), semantics, log_cutoff)
    assert completed
    # The buffer starts as NaN, which no comparison below rejects: every entry is written.
    assert np.all(np.isfinite(values)), np.argwhere(~np.isfinite(values))[:5]
    failures = []
    for index, (y, *eta, weight) in enumerate(rows):
        prior = semantics == "prior"
        reference, floor = oracle.reference_values(y, eta, weight, prior, log_cutoff=log_cutoff)
        scale = oracle.formula_scale(y, eta, weight, prior, log_cutoff=log_cutoff)
        error = np.abs(values[:, index] - reference)
        if np.any(error > ALLOWANCE * U * scale + floor):
            failures.append((y, *eta, weight, float(np.max(error / (U * scale + floor)))))
    assert not failures, failures[:5]


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_zero_rows_match_mpmath_across_the_window(semantics):
    """Zero rows at the window's corners on every predictor and weight, and where the power's
    channels cancel."""
    _check_against_mpmath(_zero_rows(semantics), semantics)


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_series_rows_match_mpmath_across_the_window(semantics):
    """Positive rows at tiny and huge responses, means and dispersions, the power near both
    walls and both weight extremes, and rows near a book's."""
    rows = _positive_rows(semantics)
    assert len(rows) >= 40
    _check_against_mpmath(rows, semantics)


def _window_flips(eta_mu, eta_phi, eta_p, log_cutoff):
    """Responses on both sides of the first point past ``y = 1`` where the window's upper end
    moves, bisected to adjacent floats."""
    rho, p = eta_phi, _power(eta_p)

    def upper(y):
        return oracle.series_window(y, rho, p, log_cutoff)[1]

    low, high = 1.0, 1.0
    while upper(high) == upper(low):
        high *= 1.25
    while np.nextafter(low, high) < high:
        middle = 0.5 * (low + high)
        if middle in (low, high):
            break
        low, high = (middle, high) if upper(middle) == upper(low) else (low, middle)
    return [low, high]


def test_the_rows_differentiate_the_window_the_curvature_sums():
    """At a short window (``log_cutoff = 6``) one term moves a derivative by a few parts in a
    thousand, so a kernel summing another window than the curvature's fails here. The rows sit
    on both sides of a point where the window's upper end moves; the reference's window is the
    one the published curvature reports for them."""
    cutoff = 6.0
    rows = []
    for eta_mu, eta_phi, eta_p in ((0.0, 0.0, 0.0), (1.0, -1.0, -2.0), (-1.0, 0.5, 2.0)):
        for y in _window_flips(eta_mu, eta_phi, eta_p, cutoff):
            rows.append((y, eta_mu, eta_phi, eta_p, 1.0))
    for y, eta_mu, eta_phi, eta_p, _ in rows:
        lowest, highest = oracle.series_window(y, eta_phi, _power(eta_p), cutoff)
        published = tweedie_kernel.evaluate_tweedie_rows(
            np.array([y]), np.exp([eta_mu]), np.exp([eta_phi]), np.array([_power(eta_p)]),
            np.ones(1), "prior", derivative_order=2, log_cutoff=cutoff,
        ).terms  # fmt: skip
        assert published[0] == highest - lowest + 1
    _check_against_mpmath(rows, "prior", log_cutoff=cutoff)


_PAST = np.nextafter(WINDOW, np.inf)


@pytest.mark.parametrize(
    ("inside", "outside"),
    [
        ((0.0, WINDOW, 0.0, 0.0, 1.0), (0.0, _PAST, 0.0, 0.0, 1.0)),
        ((0.0, 0.0, -WINDOW, 0.0, 1.0), (0.0, 0.0, -_PAST, 0.0, 1.0)),
        ((0.0, 0.0, 0.0, 0.0, HIGH), (0.0, 0.0, 0.0, 0.0, np.nextafter(HIGH, np.inf))),
        ((0.0, 0.0, 0.0, 0.0, LOW), (0.0, 0.0, 0.0, 0.0, np.nextafter(LOW, 0.0))),
        ((LOW, 0.0, 0.0, 0.0, 1.0), (np.nextafter(LOW, 0.0), 0.0, 0.0, 0.0, 1.0)),
        ((HIGH, 0.0, 0.0, 36.0, 1.0), (np.nextafter(HIGH, np.inf), 0.0, 0.0, 36.0, 1.0)),
        ((0.0, 0.0, 0.0, 0.0, 1.0), (-1.0, 0.0, 0.0, 0.0, 1.0)),
        ((1.0, 0.0, 0.0, 36.0, 1.0), (1.0, 0.0, 0.0, np.inf, 1.0)),
    ],
)
def test_a_row_past_the_window_declines(inside, outside):
    """One float past each edge of the window, a negative response and a power on its wall,
    each beside the row at the edge, which completes."""
    assert _kernel(tuple([value] for value in inside), "prior")[0]
    with np.errstate(invalid="ignore"):
        assert not _kernel(tuple([value] for value in outside), "prior")[0]


def test_a_frequency_weight_that_is_not_a_count_declines():
    assert _kernel(([1.0], [0.0], [0.0], [0.0], [3.0]), "frequency")[0]
    assert not _kernel(([1.0], [0.0], [0.0], [0.0], [2.5]), "frequency")[0]


def test_a_response_whose_rows_are_not_the_predictors_declines():
    """One response more than the predictors' rows, and one fewer (which would read past it):
    the kernel declines before it reads a row."""
    operand = tweedie_kernel._compiled_operand
    for count in (3, 1):
        values = np.full((3, 2, 6), np.nan)
        assert not compiled._tweedie_third_predictor_rows(
            operand(np.ones(count)), operand(np.ones(count)), 0, operand(np.zeros((2, 3))), 0, 2,
            np.array([1.5]), np.ones(1), np.zeros(1), np.zeros(1), 0, 1.01, 1.99,
            100_000, 37.0, values,
        )  # fmt: skip
        assert np.all(np.isnan(values))


def _curvature_completes(row, max_terms):
    """Whether the compiled curvature rows (order 2) take ``row = (y, eta_mu, eta_phi, eta_p,
    weight)`` under prior weights."""
    y, eta_mu, eta_phi, eta_p, weight = row
    rows = tweedie_kernel.tweedie_predictor_rows([y], [weight], "prior", oracle.LINK, True)
    stack = np.zeros((9, 1))
    stack[:3, 0] = eta_mu, eta_phi, eta_p
    link, column = oracle.LINK, stack[2, :1]
    completed, _ = compiled._tweedie_predictor_rows(
        rows._y, rows._weight, 0, 0, 0, 1, stack,
        link.inverse(column), link.deriv_inverse(column), link.deriv2_inverse(column),
        0, link.lower, link.upper, 2, max_terms, 37.0,
    )  # fmt: skip
    return bool(completed)


@pytest.mark.pins_behaviour
def test_the_rows_take_exactly_the_rows_the_compiled_curvature_takes_at_the_term_cap():
    """Pins that the third rows and the compiled curvature rows (``_tweedie_predictor_rows``,
    which publish a binned fit's curvature) walk one window, in ``rho = eta_phi - log w``, and
    cap it alike. A row whose window holds ``T`` terms is taken by both at ``max_terms = T``
    and declined by both at ``T - 1``. At the default cap, a row whose window holds exactly
    100,000 terms is taken by both, and the row whose ``eta_phi`` is ``log(exp(eta_phi))``,
    one float up, whose window holds 100,001, by neither."""
    short = (1.0e3, math.log(1.0e3), 0.0, 0.0, 1.0)
    lowest, highest = oracle.series_window(short[0], short[2], _power(short[3]))
    terms = highest - lowest + 1
    for max_terms, taken in ((terms, True), (terms - 1, False)):
        assert _curvature_completes(short, max_terms) is taken
        assert bool(_kernel(tuple([v] for v in short), "prior", max_terms=max_terms)[0]) is taken
    eta_phi = -0.9998333194432849
    capped = (154505344349428.5, 32.671249802926525, eta_phi, 0.0, 1.0)
    over = (*capped[:2], math.log(math.exp(eta_phi)), *capped[3:])
    for row, taken in ((capped, True), (over, False)):
        lowest, highest = oracle.series_window(row[0], row[2], _power(row[3]))
        assert highest - lowest + 1 == (100_000 if taken else 100_001)
        assert _curvature_completes(row, 100_000) is taken
        assert bool(_kernel(tuple([v] for v in row), "prior")[0]) is taken


@pytest.mark.pins_behaviour
def test_the_natural_route_takes_every_corner_of_the_window():
    """Pins the premise of the window: the natural route evaluates every corner row (predictors,
    weights and responses at ``exp(+-50)``, the power near both walls) without refusing, so a
    row inside it is refused only where its series walk refuses."""
    family = TweedieLSS()
    links = tuple(spec.default_link for spec in family.parameters)
    for semantics in ("prior", "frequency"):
        corners = list(
            itertools.product(
                (0.0, LOW, HIGH), (-WINDOW, WINDOW), (-WINDOW, WINDOW), (-36.0, 36.0),
                WEIGHTS[semantics][::2],
            )
        )  # fmt: skip
        for y, *eta, weight in corners:
            plan = _plan(family, np.array([y]), np.array([weight]), semantics)
            units = np.eye(3)[:, None, :]
            try:
                values = family.predictor_curvature_directional_derivative(
                    np.array([y]), np.array([eta]), units, links, plan
                )
            except ValueError as error:  # only the series walk refuses
                assert "series" in str(error) or "window" in str(error), (y, eta, weight)
                assert not _kernel(([y], *([v] for v in eta), [weight]), semantics)[0]
                continue
            assert np.all(np.isfinite(values))


# ---------------------------------------------------------------- the gradient pass


def _plan(family, y, weights, semantics="prior"):
    resolved = resolve_likelihood_weights(
        weights, n_observations=len(y), contract=WeightContract(semantics)
    )
    return family.bind_likelihood(y, resolved, COMPLETE_OBSERVATION)


def _book_rows(n=1000, seed=3):
    rng = np.random.default_rng(seed)
    exposure = rng.uniform(0.1, 1.0, n)
    claims = rng.poisson(0.4 * exposure)
    y = np.where(claims > 0, rng.gamma(2.0, 800.0, n) * claims / exposure, 0.0)
    eta = np.column_stack(
        (np.log(250.0) + rng.normal(0.0, 0.4, n), rng.normal(6.0, 0.8, n), np.full(n, 0.3))
    )
    return y, eta, exposure


def _first(family, y, eta, plan, links=None):
    links = tuple(spec.default_link for spec in family.parameters) if links is None else links
    return derivatives_module._analytic_first_derivative(
        family, y, eta, links, plan, len(y), eta.shape[1]
    )


def _natural(family, y, eta, plan, links=None):
    """The natural route's axes: the family without its compiled rows."""
    with mock.patch.object(TweedieLSS, "predictor_third_rows", lambda *args: None):
        return _first(family, y, eta, plan, links)


def test_a_tweedie_gradient_pass_takes_the_compiled_rows_in_blocks(monkeypatch):
    """Blocks of 97 rows (a ragged last block) on the crew, at one worker and four: each row
    where one call over every row writes it, the same bits at both, the natural route's
    values to its rounding."""
    monkeypatch.setattr(derivatives_module, "_THIRD_ROW_BLOCK", 97)
    family = TweedieLSS()
    y, eta, exposure = _book_rows()
    eta[:, 2] = np.random.default_rng(5).uniform(-3.0, 3.0, len(y))  # a power per row
    plan = _plan(family, y, exposure)
    calls = []
    blocks = tweedie_kernel.TweedieThirdRows.blocks

    def counted(self, *args):
        evaluate = blocks(self, *args)
        return lambda first, last: calls.append((first, last)) or evaluate(first, last)

    monkeypatch.setattr(tweedie_kernel.TweedieThirdRows, "blocks", counted)
    with parallel_config(n_jobs=1):
        one = _first(family, y, eta, plan)
    assert sorted(calls) == [(start, min(start + 97, len(y))) for start in range(0, len(y), 97)]
    with parallel_config(n_jobs=4):
        four = _first(family, y, eta, plan)
    whole = np.empty((3, len(y), 6))
    links = tuple(spec.default_link for spec in family.parameters)
    assert blocks(family.predictor_third_rows(y, plan, links), eta, whole)(0, len(y))
    natural = _natural(family, y, eta, plan)
    for q, ((values, certificate), (other, _), (want, _)) in enumerate(
        zip(one.axes, four.axes, natural.axes, strict=True)
    ):
        np.testing.assert_array_equal(values, whole[q])
        np.testing.assert_array_equal(other, whole[q])
        assert not np.any(certificate)
        np.testing.assert_allclose(values, want, rtol=0, atol=1e-9 * np.max(np.abs(want)))
    assert one.stacked is not None and one.stacked.flags.c_contiguous


def test_a_declined_row_sends_the_pass_to_the_natural_route():
    """A mean past the window, which the natural route takes: the pass is the natural route's,
    to the bit."""
    family = TweedieLSS()
    y, eta, exposure = _book_rows()
    eta[17, 0] = WINDOW + 10.0
    plan = _plan(family, y, exposure)
    declined, natural = _first(family, y, eta, plan), _natural(family, y, eta, plan)
    rows = family.predictor_third_rows(y, plan, tuple(s.default_link for s in family.parameters))
    assert not rows.blocks(eta, np.empty((3, len(y), 6)))(0, len(y))
    for (values, _), (want, _) in zip(declined.axes, natural.axes, strict=True):
        np.testing.assert_array_equal(values, want)


def test_a_row_both_routes_refuse_sends_the_pass_to_differences():
    """A row inside the window whose series mode lies past ``2**52``: the compiled rows decline,
    the natural route refuses, and the pass differences."""
    family = TweedieLSS()
    y, eta, exposure = _book_rows()
    y[5], eta[5] = HIGH, (0.0, -WINDOW, 36.0)
    exposure[5] = 1.0
    plan = _plan(family, y, exposure)
    assert _first(family, y, eta, plan) is None
    assert _natural(family, y, eta, plan) is None


def test_a_link_outside_the_route_keeps_the_natural_route():
    """A dispersion link that is not the package's own log link: no compiled rows, and the pass
    is the natural route's."""

    class OwnLog(LogLink):
        pass

    family = TweedieLSS()
    links = (LogLink(), OwnLog(), family.parameters[2].default_link)
    y, eta, exposure = _book_rows()
    plan = _plan(family, y, exposure)
    assert family.predictor_third_rows(y, plan, links) is None
    narrower = TweedieLSS(power_lower=1.1, power_upper=1.9)
    wide = (LogLink(), LogLink(), family.parameters[2].default_link)
    assert narrower.predictor_third_rows(y, _plan(narrower, y, exposure), wide) is None
    taken, natural = _first(family, y, eta, plan, links), _natural(family, y, eta, plan, links)
    for (values, _), (want, _) in zip(taken.axes, natural.axes, strict=True):
        np.testing.assert_array_equal(values, want)


def test_a_family_subclass_is_not_asked_for_compiled_rows():
    """The class is checked before the hook is read: a subclass's own attribute is never
    touched, and the pass is the natural route's."""

    class Custom(TweedieLSS):
        @property
        def predictor_third_rows(self):
            raise NotImplementedError("a subclass's hook is not read")

    y, eta, exposure = _book_rows()
    taken = _first(Custom(), y, eta, _plan(Custom(), y, exposure))
    natural = _natural(TweedieLSS(), y, eta, _plan(TweedieLSS(), y, exposure))
    for (values, _), (want, _) in zip(taken.axes, natural.axes, strict=True):
        np.testing.assert_array_equal(values, want)


def test_more_responses_than_predictor_rows_go_to_the_natural_route():
    """A response one row longer than the fit's predictors: the compiled rows decline, so the
    natural route decides, and it refuses, so the pass differences (and there fails)."""
    family = TweedieLSS()
    y, eta, exposure = _book_rows()
    longer, weights = np.append(y, 12345.0), np.append(exposure, 1.0)
    plan = _plan(family, longer, weights)
    assert _first(family, longer, eta, plan) is None
    assert _natural(family, longer, eta, plan) is None
    # A plan bound to the fit's rows: the family's hook refuses the response, a decline too.
    assert _first(family, longer, eta, _plan(family, y, exposure)) is None


@pytest.mark.parametrize("rows", [1, 4100])
def test_a_refusal_raised_around_the_rows_declines_and_the_jobs_run_once(rows):
    """``eta_p = 709`` puts the power on its wall and underflows its link derivatives: with
    underflow raising, preparing the rows (one row, so one shared power) or a later block's
    powers (a power per row, two blocks) raise ``FloatingPointError``. That is a refusal, so the
    pass declines as the natural route does, and the section's jobs each run once."""
    family = TweedieLSS()
    y, eta = np.zeros(rows), np.zeros((rows, 3))
    eta[-1, 2] = 709.0
    plan = _plan(family, y, np.ones(rows))
    links = tuple(spec.default_link for spec in family.parameters)
    jobs: list[int] = []
    section = derivatives_module._Section([partial(jobs.append, i) for i in range(4)])
    with parallel_config(n_jobs=4), np.errstate(under="raise", invalid="raise"):
        taken = derivatives_module._analytic_first_derivative(
            family, y, eta, links, plan, rows, 3, section=section
        )
    assert taken is None
    assert sorted(jobs) == [0, 1, 2, 3]


def test_a_section_without_jobs_leaves_the_blocks_to_the_crew(monkeypatch):
    """The dense route's leverage terms have no gather jobs, so its section's kernel is never
    loaded; declared to the pool, it kept every block on the calling thread. Each block here
    waits at a barrier for a second block, so the pass completes only where two threads run
    blocks at once."""
    monkeypatch.setattr(derivatives_module, "_THIRD_ROW_BLOCK", 100)
    family = TweedieLSS()
    y, eta, exposure = _book_rows(n=800)
    plan = _plan(family, y, exposure)
    links = tuple(spec.default_link for spec in family.parameters)
    rows = family.predictor_third_rows(y, plan, links)
    assert rows.blocks(eta, np.empty((3, len(y), 6)))(0, 1)  # the kernel is loaded
    never_loaded = SimpleNamespace(signatures=[])
    section = derivatives_module._Section([], 1 << 12, (never_loaded,))
    barrier = threading.Barrier(2, timeout=10)
    threads = set()
    blocks = tweedie_kernel.TweedieThirdRows.blocks

    def paired(self, *args):
        evaluate = blocks(self, *args)

        def run(first, last):
            threads.add(threading.get_ident())
            barrier.wait()
            return evaluate(first, last)

        return run

    monkeypatch.setattr(tweedie_kernel.TweedieThirdRows, "blocks", paired)
    with parallel_config(n_jobs=4):
        taken = derivatives_module._analytic_first_derivative(
            family, y, eta, links, plan, len(y), 3, section=section
        )
    assert taken is not None
    assert len(threads) >= 2
