"""Atom-aware compound windows and actual normalized Tweedie fits."""

import numpy as np
import pytest

from superglm.distributional.families.tweedie import TweedieLSS
from superglm.distributional.family import bounded_observation
from superglm.distributional.observation import ResponseBounds
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights
from tests import _tweedie_window_oracle
from tests._oracle_store import OracleStore
from tests._tweedie_window_oracle import density, gamma_window, log_jet, window


def _conditional_jet(lower, y, upper, side, theta, weight):
    """The jet of a bounded row's log conditional law: its density or censored
    window, over its truncation window, at ``weight`` (prior semantics)."""

    def conditional(*t):
        denominator = window(lower, upper, *t, weight=weight)
        if side == 0:
            numerator = density(y, *t, weight=weight)
        elif side == -1:
            numerator = window(lower, y, *t, weight=weight)
        else:
            numerator = window(y, upper, *t, weight=weight)
        return numerator / denominator

    return log_jet(conditional, theta)


# The 60-digit compound-law jets take nearly all of the conditional-law tests'
# time and depend only on their arguments, so their answers are stored
# (``tests/_oracle_store.py``); every comparison with the engine still runs.
CONDITIONAL_JET = OracleStore(
    "tweedie_response_bounds_conditional_jet",
    _conditional_jet,
    depends=(_tweedie_window_oracle,),
    module="tests/test_tweedie_response_bounds.py",
)


def test_the_stored_oracle_answers_are_current():
    CONDITIONAL_JET.verify()


def _plan(y, lower, upper, side, weights=None, semantics="frequency"):
    n = len(y)
    resolved = resolve_likelihood_weights(
        np.ones(n) if weights is None else np.asarray(weights),
        n_observations=n,
        contract=WeightContract(semantics=semantics),
    )
    bounds = ResponseBounds.from_arrays(
        np.broadcast_to(lower, (n,)), np.broadcast_to(upper, (n,)), np.broadcast_to(side, (n,))
    )
    return TweedieLSS().bind_likelihood(np.asarray(y), resolved, bounded_observation(bounds))


def test_left_zero_and_right_zero_read_different_events():
    """Kills continuous support clipping and the complete-only binder."""
    family = TweedieLSS()
    y = np.array([0.0, 0.0])
    theta = np.array([[2.0, 1.3, 1.5]] * 2)
    plan = _plan(y, -np.inf, np.inf, [-1, 1])
    got = family.evaluate_natural(y, theta, plan)
    rate = 2 * np.sqrt(2) / 1.3
    np.testing.assert_allclose(got.optimizing_log_likelihood, [-rate, np.log(-np.expm1(-rate))])
    assert np.all(got.valid)
    assert (
        family.predictor_rows(y, plan, tuple(p.default_link for p in family.parameters), True)
        is None
    )


def test_atom_only_bounded_start_does_not_fabricate_positive_data(monkeypatch):
    from superglm.distributional.families import tweedie as adapter

    family = TweedieLSS()
    response = np.zeros(3)
    plan = _plan(response, -np.inf, np.inf, -1)
    original = adapter.initialize_tweedie

    def unchanged_data(y, *args, **kwargs):
        np.testing.assert_array_equal(y, response)
        return original(y, *args, **kwargs)

    monkeypatch.setattr(adapter, "initialize_tweedie", unchanged_data)
    start = family.initialize(response, plan)
    assert np.isfinite(start.theta).all()
    assert family.evaluate_natural(response, start.theta, plan).valid.all()


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
@pytest.mark.parametrize("side", [-1, 1])
def test_identical_all_censored_thresholds_have_valid_starts_and_disclosed_fits(
    semantics, side, monkeypatch
):
    import pandas as pd

    from superglm import ConvergenceWarning, SuperLSS
    from superglm.distributional import api
    from superglm.distributional.results.solver import DenseSolverConfig

    family = TweedieLSS()
    response = np.ones(4)
    mass = np.array([1.0, 2.0, 3.0, 1.0])
    plan = _plan(response, -np.inf, np.inf, side, mass, semantics)
    original = plan.response.copy()
    start = family.initialize(response, plan)
    assert np.isfinite(start.theta).all()
    assert family.evaluate_natural(response, start.theta, plan).valid.all()
    np.testing.assert_array_equal(plan.response, original)
    frame = pd.DataFrame({"x": np.arange(4)})
    model = SuperLSS(family, family.mu(), family.phi(), family.p(), weight_semantics=semantics)

    # Force an iteration stop rather than relying on a platform's route to a
    # nonfinite optimum. The accepted state must survive and disclose its stop.
    def one_step_budget(**kwargs):
        return DenseSolverConfig(terminal_retry_iterations=1, max_predictor_step=0.1, **kwargs)

    monkeypatch.setattr(api, "DenseSolverConfig", one_step_budget)
    with pytest.warns(ConvergenceWarning):
        model.fit(
            frame,
            response,
            sample_weight=mass,
            censored="left" if side < 0 else "right",
            max_inner_iter=1,
        )
    assert not model.result_.coefficient_converged
    assert np.isfinite(model.predict_parameters(frame)).all().all()


@pytest.mark.parametrize(
    "shape,x,upper", [(0.003, 0.1, True), (2.3, 3.9, False), (80.0, 90.0, True)]
)
def test_gamma_engine_scaled_partials_and_fixed_ratio_composition(shape, x, upper):
    """Kills factorial confusion and treating fixed-ratio coefficients as fixed-x."""
    import mpmath as mp

    from superglm.distributional.kernels._incomplete_gamma import (
        WORK_SIZE,
        log_gamma_tail_jet_into,
        log_gamma_tail_scaled_into,
    )

    scaled, taylor, along = (np.empty(6) for _ in range(3))
    work = np.empty(WORK_SIZE)
    assert log_gamma_tail_scaled_into(shape, x, upper, 2, scaled, work)
    assert log_gamma_tail_jet_into(shape, x, upper, 2, False, taylor, work)
    assert log_gamma_tail_jet_into(shape, x, upper, 2, True, along, work)
    np.testing.assert_allclose(scaled, taylor * [1, 1, 1, 2, 1, 2], rtol=2e-14)

    def probability(a, e):
        xx = a * mp.mpf(x) / mp.mpf(shape) * (1 + e)
        return (
            mp.gammainc(a, xx, mp.inf, regularized=True)
            if upper
            else mp.gammainc(a, 0, xx, regularized=True)
        )

    reference = np.concatenate([v.ravel() for v in log_jet(probability, (shape, 0.0))])
    np.testing.assert_allclose(along * [1, 1, 1, 2, 1, 2], reference, rtol=1e-11, atol=1e-12)


@pytest.mark.parametrize(
    "lower,upper,shape,log_scale",
    [
        (0.0, 0.8, 0.003, 0.2),
        (1.0, 1.0 + 1e-7, 2.3, -0.4),
        (0.0, 12.0, 10.0, 0.0),
        (80.0, 90.0, 80.0, 0.0),
        (1e-5, 1e-4, 0.001, 0.0),  # close tails: subdivided positive quadrature
        (0.1, 0.10000001, 0.003, -0.2),
    ],
)
def test_gamma_shape_scale_windows_match_independent_jet(lower, upper, shape, log_scale):
    from superglm.distributional.kernels._gamma_windows import gamma_shape_scale_window_jets

    expected = log_jet(lambda a, b: gamma_window(lower, upper, a, b), (shape, log_scale))
    got = gamma_shape_scale_window_jets([lower], [upper], [shape], [log_scale], order=2)
    for actual, reference in zip(got, expected, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=2e-11, atol=2e-12)


@pytest.mark.parametrize(
    "lower,upper,shape,log_scale",
    [
        (0.0, 1e-320, 1.0, 0.0),
        (1e-320, 1e-310, 2.3, -0.4),
        (1e-310, np.inf, 0.05, 0.0),
        (0.0, 1e-300, 3.0, 30.0),
        (1e-320, 1.01e-320, 1.0, 0.0),  # narrow: quadrature nodes below the normal range
    ],
)
def test_gamma_windows_whose_point_lies_below_e_minus_708(lower, upper, shape, log_scale):
    """Window ends whose gamma point ``y/scale`` lies below ``e^-708``, where the point keeps
    few bits or underflows: order-2 jets against mpmath's incomplete gamma.  Each was refused
    ("gamma argument outside normal float64 range").  ``atol`` is the oracle's own resolution:
    its 60-digit second differences cannot see the narrow window's curvature in log scale,
    about ``-1e-320``."""
    from superglm.distributional.kernels._gamma_windows import gamma_shape_scale_window_jets

    expected = log_jet(lambda a, b: gamma_window(lower, upper, a, b), (shape, log_scale))
    got = gamma_shape_scale_window_jets([lower], [upper], [shape], [log_scale], order=2)
    for actual, reference in zip(got, expected, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=1e-30)


@pytest.mark.parametrize(
    "lower,upper,shape,log_scale",
    [
        (0.0, 1e300, 2.0, -20.72326583694641),
        (1e-9, 1e300, 2.0, -20.72326583694641),
        (1.0, 1e300, 0.3, -30.0),
    ],
)
def test_gamma_windows_whose_upper_end_lies_beyond_e_709(lower, upper, shape, log_scale):
    """Window upper ends whose gamma point ``y/scale`` lies beyond ``e^709``: order-2 jets against
    mpmath's incomplete gamma.  Each was refused ("gamma argument outside normal float64 range",
    or "gamma window outside normal float64 argument range")."""
    from superglm.distributional.kernels._gamma_windows import gamma_shape_scale_window_jets

    expected = log_jet(lambda a, b: gamma_window(lower, upper, a, b), (shape, log_scale))
    got = gamma_shape_scale_window_jets([lower], [upper], [shape], [log_scale], order=2)
    for actual, reference in zip(got, expected, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "lower,upper,theta",
    [
        # F4: the gamma point lies below e^-708.
        (0.0, 1e-320, (1.0, 1.0, 1.5)),
        (1e-310, np.inf, (1.0, 1.0, 1.5)),
        (1e-320, 1e-310, (1.0, 1.0, 1.5)),
        (1e-320, 1.01e-320, (1.0, 1.0, 1.5)),
        # A limit written as a huge number: the gamma point lies far past 2^54.
        (1.0, 1e20, (0.05, 5.0, 1.2)),
        (1.0, 1e300, (1.0, 5.0, 1.8)),
        (1.0, 1e300, (0.05, 0.3, 1.5)),
        # F6: gamma scale 1e-9, so the upper end's gamma point lies beyond e^709.
        (0.0, 1e300, (2e-9, 4.4721359549995795e-05, 1.5)),
        (1e-9, 1e300, (2e-9, 4.4721359549995795e-05, 1.5)),
        (1e-8, 1e300, (8e-9, 2.0813830185046813e-07, 1.2)),
    ],
)
def test_windows_at_points_beyond_the_gamma_engines_ordinary_range(lower, upper, theta):
    """``log P(lower < Y <= upper)`` against the mpmath compound law; each was refused."""
    import mpmath as mp

    with mp.workdps(50):
        expected = float(mp.log(window(lower, upper, *theta)))

    got = TweedieLSS().log_window_probability(
        np.array([lower]), np.array([upper]), np.array([theta])
    )

    assert got[0] == pytest.approx(expected, rel=1e-12, abs=0)


def test_rare_window_grows_past_absolute_cdf_cutoff():
    """Kills reuse of the absolute 1e-12 CDF stopping rule for log windows."""
    from superglm.distributional.kernels._tweedie_windows import (
        TweedieWindowWorkspace,
        tweedie_window_jets,
    )

    theta = (1.0, 2.0, 1.5)  # rate=1, gamma shape=j and scale=1
    expected = log_jet(lambda *t: window(120.0, 120.1, *t), theta)
    np.testing.assert_allclose(expected[0][0], -106.3127334849093833, rtol=0, atol=2e-13)
    work = TweedieWindowWorkspace()
    got = tweedie_window_jets([120.0], [120.1], [theta], [1.0], order=2, _workspace=work)
    assert work.largest_index > work.initial_largest_index
    for actual, reference in zip(got, expected, strict=True):
        np.testing.assert_allclose(actual, reference, rtol=3e-10, atol=3e-10)


def test_rare_row_admission_is_independent_of_other_rows_and_tiles(monkeypatch):
    from superglm.distributional.kernels import _tweedie_windows as engine

    theta = np.tile([1.0, 2.0, 1.5], (129, 1))
    lo, hi = np.zeros(129), np.ones(129)
    lo[127:], hi[127:] = 120.0, 120.1
    expected = log_jet(lambda *t: window(120.0, 120.1, *t), theta[-1])
    work = engine.TweedieWindowWorkspace()
    got = engine.tweedie_window_jets(lo, hi, theta, np.ones(129), order=2, _workspace=work)
    for actual, reference in zip(got, expected, strict=True):
        np.testing.assert_allclose(
            actual[127:], np.repeat(reference, 2, axis=0), rtol=3e-10, atol=3e-10
        )
    ordinary = engine.tweedie_window_jets([0.0], [1.0], theta[:1], [1.0], order=2)
    for actual, reference in zip(got, ordinary, strict=True):
        np.testing.assert_allclose(
            actual[:127], np.repeat(reference, 127, axis=0), rtol=2e-13, atol=2e-13
        )
    # Force the rare row to exhaust its index cap, independent of optimizer
    # trajectories. Other rows must keep their own admitted finite answers.
    monkeypatch.setattr(engine, "_MAX_POISSON_INDEX", 32)
    limited = engine.TweedieWindowWorkspace()
    refused = engine.tweedie_window_jets(lo, hi, theta, np.ones(129), order=2, _workspace=limited)
    for actual, reference in zip(refused, got, strict=True):
        assert np.isnan(actual[127:]).all()
        np.testing.assert_allclose(actual[:127], reference[:127], rtol=2e-13, atol=2e-13)
    assert "budget" in limited.refusal_reason


def test_outward_remainders_stay_positive_after_exponential_underflow():
    from superglm.distributional.kernels._tweedie_windows import _relative_remainder

    # The Poisson tail is positive but much smaller than binary64's range.
    # A native arithmetic port must not turn this into a zero remainder.
    mass, first, second = _relative_remainder(1.0, 1.0, 1, 500, -100.0)
    assert 0.0 < mass < np.finfo(float).tiny
    assert np.all(first > 0.0) and np.all(np.isfinite(first))
    assert np.all(second > 0.0) and np.all(np.isfinite(second))


def test_gamma_quadrature_keeps_aggregate_budget_on_subdivided_windows():
    from superglm.distributional.kernels._gamma_windows import (
        GammaWindowWorkspace,
        gamma_shape_scale_window_jets,
    )

    # Small shape makes both lower tails close to one. The retained fallback
    # needs many panels; this budget permits only two five-node panels.
    work = GammaWindowWorkspace(max_evaluations=2)
    got = gamma_shape_scale_window_jets([1e-5], [1e-4], [0.001], [0.0], order=2, _workspace=work)
    assert all(np.isnan(channel).all() for channel in got)
    assert work.evaluations == 2 and work.quadrature_nodes == 10
    assert work.refusal_reason == "aggregate gamma quadrature work budget"


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_normalized_values_scores_hessians_match_independent_law(semantics):
    """Kills density dispatch bypass, lost atom and double frequency scaling."""
    family = TweedieLSS()
    y = np.array([0.0, 0.7, 1.1, 0.0])
    lower, upper, side = [-1.0, 0.0, 0.3, -1.0], [2.5, 3.0, 2.5, 0.0], [0, -1, 1, -1]
    weights = (
        np.array([2.0, 1.4, 1.0, 3.0]) if semantics == "prior" else np.array([2.0, 2.0, 1.0, 3.0])
    )
    theta = np.tile([1.2, 1.1, 1.45], (len(y), 1))
    plan = _plan(y, lower, upper, side, weights, semantics)
    got = family.evaluate_natural(y, theta, plan)
    assert np.all(got.valid)
    assert np.array_equal(got.parameter_independent_carrier, np.zeros(len(y)))
    for row in range(len(y)):
        w = weights[row] if semantics == "prior" else 1
        mass = weights[row] if semantics == "frequency" else 1
        expected = CONDITIONAL_JET(
            float(lower[row]),
            float(y[row]),
            float(upper[row]),
            int(side[row]),
            tuple(map(float, theta[row])),
            float(w),
        )
        for actual, reference in zip(
            (got.optimizing_log_likelihood, got.score, got.hessian_packed), expected, strict=True
        ):
            np.testing.assert_allclose(actual[row], mass * reference[0], rtol=5e-10, atol=5e-11)


def test_public_atomic_windows_and_plan_take():
    family = TweedieLSS()
    theta = np.tile([1.0, 2.0, 1.5], (5, 1))
    got = family.log_window_probability(
        [-np.inf, -2, 0, 0, -np.inf], [0, 0, np.inf, 0, np.inf], theta
    )
    np.testing.assert_allclose(got, [-1, -1, np.log(-np.expm1(-1)), -np.inf, 0])
    y = np.array([0.0, 0.0, 1.0])
    plan = _plan(y, [-1, -1, 0], [2, 3, 4], [-1, 1, 0])
    child = plan.take(np.array([2, 0]))
    np.testing.assert_array_equal(child.observation.bounds.lower, [0, -np.inf])
    assert child.plan_identifier != plan.plan_identifier
    links = tuple(p.default_link for p in family.parameters)
    from superglm.distributional.weights import UnsupportedLikelihoodContractError

    for name, args in (
        (
            "predictor_curvature_directional_derivative",
            (y, np.zeros((3, 3)), np.ones((3, 3)), links, plan),
        ),
        (
            "predictor_curvature_second_directional_derivative",
            (y, np.zeros((3, 3)), np.ones((3, 3)), np.ones((3, 3)), links, plan),
        ),
    ):
        with pytest.raises(UnsupportedLikelihoodContractError, match="complete"):
            getattr(family, name)(*args)


def test_bounded_plan_identity_retains_original_thresholds_and_take():
    y = np.array([0.0, 1.0, 2.0])
    first = _plan(y, -np.inf, np.inf, [-1, 1, 0])
    different = _plan([0.0, 1.1, 2.0], -np.inf, np.inf, [-1, 1, 0])
    assert first.plan_identifier != different.plan_identifier
    child = first.take(np.array([1, 0]))
    np.testing.assert_array_equal(child.response, [1.0, 0.0])
    y[0] = 7.0
    np.testing.assert_array_equal(first.response, [0.0, 1.0, 2.0])
    assert not first.response.flags.writeable
    with pytest.raises(ValueError):
        first.response.setflags(write=True)
    from superglm.distributional.weights import UnsupportedLikelihoodContractError

    with pytest.raises(UnsupportedLikelihoodContractError, match="match"):
        TweedieLSS().evaluate_natural([0.0, 1.1, 2.0], np.tile([1.0, 1.0, 1.5], (3, 1)), first)


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
def test_small_intercept_fit_has_independent_stationary_normalized_endpoint(semantics):
    import pandas as pd
    from scipy import optimize, special

    from superglm import SuperLSS
    from tests._tweedie_window_oracle import fit_fixture, scipy_rows

    x, y, lower, upper, side, weights = fit_fixture(semantics)
    assert np.any(y == 0) and np.any(side == -1) and np.any(side == 1)
    family = TweedieLSS()
    model = SuperLSS(family, family.mu(), family.phi(), family.p(), weight_semantics=semantics)
    frame = pd.DataFrame({"x": x})
    labels = np.where(side == -1, "left", np.where(side == 1, "right", "none"))
    model.fit(
        frame, y, sample_weight=weights, truncation=(lower, upper), censored=labels, inner_tol=1e-9
    )
    fitted = model.predict_parameters(frame).to_numpy()[0]

    def theta(t):
        return np.array([np.exp(t[0]), np.exp(t[1]), 1.05 + 0.9 * special.expit(t[2])])

    def nll(t):
        return -np.sum(scipy_rows(y, lower, upper, side, theta(t), weights, semantics))

    fit_t = np.array(
        [np.log(fitted[0]), np.log(fitted[1]), special.logit((fitted[2] - 1.05) / 0.9)]
    )
    # Check independently before comparing endpoints: the reference must not
    # turn a nonstationary solver stop into an apparently matching fit.
    step = 1e-5
    gradient = np.array(
        [(nll(fit_t + d * step) - nll(fit_t - d * step)) / (2 * step) for d in np.eye(3)]
    )
    assert np.max(np.abs(gradient)) / (1 + nll(fit_t)) < 2e-8
    reference = optimize.minimize(
        nll,
        [np.log(1.8), np.log(1.4), 0],
        method="Nelder-Mead",
        options={"xatol": 2e-9, "fatol": 1e-12, "maxiter": 1200},
    )
    assert reference.success
    np.testing.assert_allclose(fitted, theta(reference.x), rtol=2e-6, atol=2e-7)
    assert model.result_.coefficient_converged
    assert model._require_fitted().result.execution_backend_identifier == "distributional-dense-v1"
    scores = model.scores(
        frame, y, which=("log",), sample_weight=weights, truncation=(lower, upper), censored=labels
    )
    np.testing.assert_allclose(
        scores["log"],
        -scipy_rows(y, lower, upper, side, fitted, weights, semantics),
        rtol=2e-10,
        atol=2e-11,
    )
    with pytest.raises(NotImplementedError, match="atom|point mass|bounded|truncated|censored"):
        model.residual_set(
            frame, y, sample_weight=weights, truncation=(lower, upper), censored=labels
        )


def test_cutoff_mutation_and_forced_work_refusals(monkeypatch):
    from superglm.distributional.kernels import _gamma_windows as gamma
    from superglm.distributional.kernels import _tweedie_windows as engine

    args = ([120.0], [120.1], [[1.0, 2.0, 1.5]], [1.0])
    work = engine.TweedieWindowWorkspace()
    reference = engine.tweedie_window_jets(*args, order=2, _workspace=work)
    assert work.largest_index > work.initial_largest_index
    with monkeypatch.context() as mutation:
        mutation.setattr(engine, "_admitted", lambda *args: True)
        wrong = engine.tweedie_window_jets(*args, order=2)
    assert abs(reference[0][0] - wrong[0][0]) > 1e-4
    assert np.max(np.abs(reference[2] - wrong[2])) > 0.1
    limited = engine.TweedieWindowWorkspace(gamma=gamma.GammaWindowWorkspace(max_evaluations=1))
    refused = engine.tweedie_window_jets(*args, order=2, _workspace=limited)
    assert np.isnan(refused[0][0])
    assert "budget" in limited.refusal_reason
    with monkeypatch.context() as mutation:
        mutation.setattr(gamma, "log_gamma_tail_jet_into", lambda *args: False)
        refused = engine.tweedie_window_jets([0.0], [1.0], [[1.0, 2.0, 1.5]], [1.0], order=2)
        assert np.isnan(refused[0][0])
        with pytest.raises(ValueError, match="refused"):
            TweedieLSS().log_window_probability([0.0], [1.0], [[1.0, 2.0, 1.5]])


@pytest.mark.parametrize(
    "p,rate,lo,hi",
    [(1.05001, 0.04, 0.0, 0.4), (1.94999, 5.0, 0.7, 0.700001), (1.5, 80.0, 0.8, 1.3)],
)
def test_power_walls_small_large_rates_and_order_coherence(p, rate, lo, hi):
    from superglm.distributional.kernels._tweedie_windows import tweedie_window_jets

    phi = 1 / (rate * (2 - p))
    theta = [[1.0, phi, p]]
    second = tweedie_window_jets([lo], [hi], theta, [1.0], order=2)
    assert all(np.isfinite(c).all() for c in second)
    # A left-censored row under a lower truncation gives the window by
    # multiplying back that truncation's mass; here a direct 240-term sum.
    from scipy import special

    j = np.arange(1.0, 241.0)
    a, b = (2 - p) / (p - 1), phi * (p - 1)
    probability = np.sum(
        np.exp(j * np.log(rate) - rate - special.gammaln(j + 1))
        * (special.gammainc(j * a, hi / b) - special.gammainc(j * a, lo / b))
    )
    np.testing.assert_allclose(second[0][0], np.log(probability), atol=3e-9)
    for order in (0, 1):
        lower = tweedie_window_jets([lo], [hi], theta, [1.0], order=order)
        for got, expected in zip(lower, second, strict=False):
            np.testing.assert_allclose(got, expected, atol=1e-10, rtol=1e-10)


def test_zero_weight_malformed_bounds_and_negative_censor_thresholds():
    import pandas as pd

    from superglm import SuperLSS

    family = TweedieLSS()
    y = np.array([-0.5, 0.0, 1.0, 2.0, 3.0, 4.0, np.nan])
    weights = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    plan = _plan(y[:-1], -np.inf, np.inf, [1, 0, 0, 0, 0, 0])
    got = family.evaluate_natural(y[:-1], np.tile([2.0, 1.0, 1.5], (6, 1)), plan)
    assert got.optimizing_log_likelihood[0] == 0
    assert np.array_equal(got.score[0], np.zeros(3))
    model = SuperLSS(family, family.mu(), family.phi(), family.p())
    # Tiny fixture can have a wall optimum: exercise binding and retained
    # observation state without claiming coefficient convergence.
    model.fit(
        pd.DataFrame({"x": np.arange(7)}),
        y,
        sample_weight=weights,
        truncation=([-np.inf] * 6 + [np.nan], [np.inf] * 6 + [-np.inf]),
        censored=["right"] + ["none"] * 5 + ["left"],
        max_inner_iter=2,
    )
    assert len(model._require_fitted().result.theta) == 6


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
@pytest.mark.parametrize("smoothing", [False, True])
def test_bounded_fixed_and_smoothing_fits_use_normalized_natural_rows(
    semantics, smoothing, monkeypatch
):
    import pandas as pd
    from scipy import optimize, special

    from superglm import SuperLSS, s
    from superglm.distributional.families import tweedie as family_module
    from superglm.distributional.solver.assembly import dense_predictor_matrices
    from tests._tweedie_window_oracle import fit_fixture, scipy_rows

    x, y, lower, upper, side, weights = fit_fixture(semantics)
    family = TweedieLSS()
    model = SuperLSS(
        family, family.mu(s("x", k=4)), family.phi(), family.p(), weight_semantics=semantics
    )

    def forbidden_fast_path(*args, **kwargs):
        raise AssertionError("complete predictor rows bypassed observation normalization")

    monkeypatch.setattr(family_module, "tweedie_predictor_rows", forbidden_fast_path)
    frame = pd.DataFrame({"x": x})
    kwargs = dict(
        sample_weight=weights,
        truncation=(lower, upper),
        censored=np.where(side == -1, "left", np.where(side == 1, "right", "none")),
        inner_tol=1e-9,
    )
    if smoothing:
        # A deliberately short outer witness; any iteration-limit disclosure
        # is retained. Coefficient stationarity still has to hold independently.
        model.fit_reml(frame, y, initial_lambda=2.0, max_reml_iter=3, outer="efs", **kwargs)
    else:
        model.fit(frame, y, lambdas={"mean:x#wiggle": 2.0}, **kwargs)
    fitted = model._require_fitted()
    matrices = dense_predictor_matrices(fitted.layout)
    slices = [p.coefficient_slice for p in fitted.layout.predictors]

    def parameters(beta):
        eta = np.column_stack(
            [matrix @ beta[sl] for matrix, sl in zip(matrices, slices, strict=True)]
        )
        return np.column_stack(
            (np.exp(eta[:, 0]), np.exp(eta[:, 1]), 1.05 + 0.9 * special.expit(eta[:, 2]))
        )

    penalty = fitted.result.penalty
    slopes = np.zeros(
        len(fitted.coefficients)
    )  # Held power stops where this likelihood slope is met.
    slopes[list(fitted.layout.held)] = fitted.layout.held_slopes or ()

    def nll(beta):
        return (
            -scipy_rows(y, lower, upper, side, parameters(beta), weights, semantics).sum()
            + 0.5 * beta @ penalty @ beta
            + slopes @ beta
        )

    beta = fitted.coefficients
    step = 1e-5
    gradient = np.array(
        [(nll(beta + d * step) - nll(beta - d * step)) / (2 * step) for d in np.eye(len(beta))]
    )
    assert np.max(np.abs(gradient)) / (1 + nll(beta)) < 3e-8
    reference = optimize.minimize(
        nll,
        beta + 0.02 * np.cos(np.arange(len(beta))),
        method="BFGS",
        options={"gtol": 1e-6, "maxiter": 150},
    )
    # BFGS may disclose precision loss after reaching its finite-difference
    # floor. Its independent score and endpoint, not that flag, are authority.
    reference_gradient = np.array(
        [
            (nll(reference.x + d * step) - nll(reference.x - d * step)) / (2 * step)
            for d in np.eye(len(beta))
        ]
    )
    assert np.max(np.abs(reference_gradient)) / (1 + nll(reference.x)) < 2e-7
    np.testing.assert_allclose(parameters(beta), parameters(reference.x), rtol=2e-5, atol=2e-6)
    assert fitted.result.execution_backend_identifier == "distributional-dense-v1"
    assert model.result_.coefficient_converged
    if smoothing:
        assert fitted.smoothing is not None and fitted.smoothing.iterations > 0


@pytest.mark.parametrize("side", [0, -1, 1])
def test_narrow_conditional_law_keeps_small_derivatives(side):
    family = TweedieLSS()
    lo, y, hi = 3.0, 3.000002, 3.000003
    theta = np.array([[1.2, 0.9, 1.4]])
    plan = _plan([y], lo, hi, side, [2.0], "prior")
    evaluated = family.evaluate_natural([y], theta, plan)

    expected = CONDITIONAL_JET(lo, y, hi, side, tuple(map(float, theta[0])), 2.0)
    assert evaluated.valid[0]
    for got, reference in zip(
        (evaluated.optimizing_log_likelihood, evaluated.score, evaluated.hessian_packed),
        expected,
        strict=True,
    ):
        np.testing.assert_allclose(got, reference, rtol=1e-9, atol=1e-11)


def test_row_tiles_reuse_endpoints_and_instrument_actual_gamma_work():
    from superglm.distributional.kernels._gamma_windows import GammaWindowWorkspace
    from superglm.distributional.kernels._tweedie_windows import (
        TweedieWindowWorkspace,
        tweedie_window_jets,
    )
    from tests._tweedie_window_oracle import gamma_iteration_observer

    theta = np.array([[1.2, 1.1, 1.45]])
    scalar = tweedie_window_jets([0.0], [1.0], theta, [2.0], order=2)
    workspace = TweedieWindowWorkspace(
        gamma=GammaWindowWorkspace(iteration_observer=gamma_iteration_observer)
    )
    tiled = tweedie_window_jets(
        np.zeros(129),
        np.ones(129),
        np.repeat(theta, 129, axis=0),
        np.full(129, 2.0),
        order=2,
        _workspace=workspace,
    )
    for got, expected in zip(tiled, scalar, strict=True):
        np.testing.assert_allclose(got, np.repeat(expected, 129, axis=0), atol=2e-13, rtol=2e-13)
    assert workspace.gamma.cache_hits > 0
    assert workspace.gamma.evaluations < workspace.evaluated_terms
    assert 0 < workspace.gamma.gamma_iterations < workspace.gamma.iteration_upper_bound
