"""The compiled row passes of a GLM fit against the code that defines each row (``_family_rows``)."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from superglm import Categorical, Numeric, PSpline, SuperGLM
from superglm import _family_rows as passes
from superglm._parallel import estimator_scope, on_fit_threads, parallel_config
from superglm.distributions import Binomial, Gamma, Gaussian, NegativeBinomial, Poisson, Tweedie
from superglm.links import (
    CloglogLink,
    IdentityLink,
    InverseLink,
    LogitLink,
    LogLink,
    ProbitLink,
    SqrtLink,
)
from superglm.solvers.irls_direct import _fit
from superglm.solvers.irls_state import _evaluate_irls_state
from superglm.solvers.working_rows import coefficient_working_rows

PAIRS = {
    "poisson": (Poisson(), LogLink()),
    "gamma": (Gamma(), LogLink()),
    "tweedie": (Tweedie(1.37), LogLink()),
    "tweedie_near_one": (Tweedie(1.001), LogLink()),
    "nb2": (NegativeBinomial(1.3), LogLink()),
    "nb2_near_poisson": (NegativeBinomial(1e9), LogLink()),
    "nb2_no_curvature": (NegativeBinomial(1e-300), LogLink()),  # information rounds to 0 at y = 0
    "binomial": (Binomial(), LogitLink()),
}
OBSERVED = [name for name in PAIRS if name.startswith(("gamma", "tweedie", "nb2"))]
N = 1500


@pytest.fixture
def small_blocks(monkeypatch):
    """Send every covered pass to the compiled blocks, 64 rows each, and count the passes."""
    ran = []
    run = passes._run
    monkeypatch.setattr(passes, "MIN_ROWS", 1)
    monkeypatch.setattr(passes, "_LEAST_BLOCK", 64)
    monkeypatch.setattr(passes, "_MOST_BLOCK", 64)
    monkeypatch.setattr(passes, "_run", lambda *args: ran.append(args[0]) or run(*args))
    return ran


def _rows(name):
    """``(eta_unclipped, y, weights)`` with every branch of the pair's formulas among them."""
    rng = np.random.default_rng(4)
    eta = rng.normal(0.0, 2.0, N)
    eta[:12] = [0.0, -0.0, 79.9, 80.0, 81.0, 1e9, -79.9, -80.0, -81.0, -1e9, 20.0, -20.0]
    weights = rng.uniform(0.01, 3.0, N)
    weights[20:30] = [0.0, 1e-300, 5e-324, 1e-9, 1e9, 1.0, 1.0, 0.0, 0.0, 0.0]
    eta[27:30] = [np.nan, np.inf, -np.inf]  # no predictor, and no weight to need one
    mean = np.exp(np.clip(eta, -80.0, 80.0))
    if name == "binomial":
        return eta, (rng.uniform(size=N) < 0.4).astype(float), weights
    y = rng.gamma(0.7, 1.0, N) * np.where(np.isfinite(mean), mean, 1.0)
    # at, beside and across the edges of the series, then ratios past float64
    near = [1.0, 1.0 + 1e-15, 1.0 - 1e-9, 1.0 + 1e-3, 0.999, 1.125, 0.875, 1.1250001, 0.8749999]
    y[40:49] = mean[40:49] * near
    y[60:400] = mean[60:400] * rng.uniform(0.8, 1.2, 340)
    y[20] = 1.5e308  # an infinite deviance, on a row without weight
    eta[50:54] = [-75.0, 70.0, -75.0, 70.0]
    y[50:54] = [1e300, 1e-300, 1e290, 1e-290]
    if name != "gamma":
        y[600:] = 0.0
        y[25] = 0.0
    if name == "nb2_no_curvature":
        y[y > 1e200] = 0.0  # over this theta their information has no float64, tested below
    return eta, y, weights


def _state(family, link, eta, y, weights):
    dm = SimpleNamespace(n=len(eta))
    zero = np.zeros(1)
    return _evaluate_irls_state(
        dm, y, weights, family, link, zero, zero, 0.0, eta_unclipped=eta.copy()
    )


def _working(family, link, y, state, weights, observed):
    return coefficient_working_rows(
        distribution=family,
        link=link,
        y=y,
        mu=state.mu,
        eta=state.eta,
        sample_weight=weights,
        prefer_observed=observed,
    )


def _same_bits(found, expected):
    np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(np.signbit(found), np.signbit(expected))


def _sum_bound(n):
    """Relative error of NumPy's pairwise sum of ``n`` nonnegative terms (Higham 2002, section 4.2)."""
    height = 19 + math.ceil(math.log2(n))  # leaves of 128 terms on eight accumulators
    return (height + 1) * np.finfo(float).eps / 2


@pytest.mark.parametrize("name", list(PAIRS))
def test_a_compiled_state_has_the_bits_of_the_reference(name, small_blocks, monkeypatch):
    family, link = PAIRS[name]
    eta, y, weights = _rows(name)
    weights[50:54] = 0.0  # an unused row's infinite deviance adds nothing to the sum
    compiled = _state(family, link, eta, y, weights)
    assert small_blocks
    small_blocks.clear()
    monkeypatch.setattr(passes, "MIN_ROWS", N + 1)
    reference = _state(family, link, eta, y, weights)
    assert small_blocks == []

    _same_bits(compiled.eta, reference.eta)
    _same_bits(compiled.mu, reference.mu)
    carried = weights != 0.0
    terms = weights[carried] * family.deviance_unit(y[carried], reference.mu[carried])
    exact = math.fsum(terms)
    assert abs(compiled.deviance - exact) <= _sum_bound(N) * exact
    assert abs(reference.deviance - exact) <= _sum_bound(N) * exact


def test_a_predictor_no_clip_moves_is_not_copied(small_blocks):
    """A state freezes both arrays, so the unclipped one can serve as the working one."""
    family, link = PAIRS["poisson"]
    eta, y, weights = np.linspace(-80.0, 80.0, N), np.zeros(N), np.ones(N)
    state = _state(family, link, eta, y, weights)
    assert state.eta is state.eta_unclipped
    assert not state.eta.flags.writeable
    for moved, weight in ((80.5, 1.0), (np.nan, 0.0)):
        eta[N // 2], weights[N // 2] = moved, weight
        state = _state(family, link, eta, y, weights)
        assert not np.shares_memory(state.eta, state.eta_unclipped)
        assert np.count_nonzero(state.eta != eta) == 1
        _same_bits(state.eta_unclipped, eta)


@pytest.mark.parametrize("name", list(PAIRS))
def test_a_block_has_the_bits_of_the_familys_unit_deviance(name, small_blocks):
    """Row by row, where the sum above could hide a small term's error under a large one."""
    family, link = PAIRS[name]
    eta, y, weights = _rows(name)
    mu = _state(family, link, eta, y, weights).mu
    with np.errstate(all="ignore"):  # as a pass runs it
        found, left = passes._unit_deviance(family, y, mu)
    found[left] = family.deviance_unit(y[left], mu[left])
    _same_bits(found, family.deviance_unit(y, mu))
    # the reference is left what no compiled formula holds, never an ordinary row
    with np.errstate(divide="ignore", over="ignore"):
        no_ratio = (y > 0.0) & ~np.isfinite(np.log(y / mu))
    if name.startswith("tweedie"):
        expected_left = y != 0.0
    elif name in ("poisson", "gamma"):
        expected_left = no_ratio
        assert np.any(expected_left)
    else:
        expected_left = np.zeros(N, dtype=bool)
    np.testing.assert_array_equal(np.sort(left), np.flatnonzero(expected_left))


@pytest.mark.parametrize("observed", [False, True])
@pytest.mark.parametrize("name", list(PAIRS))
def test_compiled_working_rows_have_the_bits_of_the_reference(
    name, observed, small_blocks, monkeypatch
):
    family, link = PAIRS[name]
    eta, y, weights = _rows(name)
    if name == "gamma":
        weights[21:23] = 1.0  # rows whose weighted response is subnormal have their own test
    state = _state(family, link, eta, y, weights)
    if observed:
        found = passes.observed_rows(family, link, y, state.mu, state.eta, weights)
        if name in OBSERVED:
            assert found is not None
        else:
            assert found is None  # canonical pairs use Fisher rows
    small_blocks.clear()
    compiled = _working(family, link, y, state, weights, observed)
    assert len(small_blocks) == 1
    monkeypatch.setattr(passes, "MIN_ROWS", N + 1)
    reference = _working(family, link, y, state, weights, observed)

    _same_bits(compiled.weights, reference.weights)
    _same_bits(compiled.response, reference.response)
    assert compiled.curvature_source == reference.curvature_source
    assert compiled.curvature_source == ("observed" if observed and name in OBSERVED else "fisher")
    assert compiled.rejection_reason == reference.rejection_reason


@pytest.mark.parametrize(
    ("name", "eta_value", "y_value", "weight"),
    [
        ("gamma", -60.0, 1e-300, 1e-20),  # w y is subnormal and w y / mu is not
        ("gamma", 79.0, 1e200, 1e120),  # w y overflows and w y / mu does not
        ("gamma", 0.0, 1e300, 1e300),  # neither has a float64
        ("nb2", 0.0, 1.7e308, 1e10),  # information past float64: every row takes Fisher's
        ("tweedie", 0.0, 1e300, 1e300),  # a non-finite row rejects the step
    ],
)
def test_a_row_past_float64_is_answered_as_the_reference_answers_it(
    name, eta_value, y_value, weight, small_blocks, monkeypatch
):
    family, link = PAIRS[name]
    eta, y, weights = _rows(name)
    weights[21:23] = 1.0
    eta[700], y[700], weights[700] = eta_value, y_value, weight
    state = _state(family, link, eta, y, weights)
    compiled = _working(family, link, y, state, weights, True)
    monkeypatch.setattr(passes, "MIN_ROWS", N + 1)
    reference = _working(family, link, y, state, weights, True)
    _same_bits(compiled.weights, reference.weights)
    _same_bits(compiled.response, reference.response)
    assert compiled.rejection_reason == reference.rejection_reason


@pytest.mark.parametrize("name", ["gamma", "tweedie", "nb2"])
def test_an_overflowing_total_weight_rejects_the_step(name, small_blocks):
    """Every row is finite; only their sum, over rows of different blocks, is not."""
    family, link = PAIRS[name]
    y, weights = np.ones(N), np.full(N, 1e-3)
    weights[[10, 1000]] = 1.7e308
    state = _state(family, link, np.zeros(N), y, weights)
    small_blocks.clear()
    rows = _working(family, link, y, state, weights, True)
    assert np.all(np.isfinite(rows.weights)) and np.all(np.isfinite(rows.response))
    assert rows.rejection_reason == "nonfinite_observed_rows"
    assert len(small_blocks) == 1


@pytest.mark.parametrize("name", list(PAIRS))
def test_no_result_depends_on_the_number_of_threads(name, small_blocks):
    family, link = PAIRS[name]
    eta, y, weights = _rows(name)

    def evaluate(n_jobs):
        with parallel_config(n_jobs=n_jobs):
            state = _state(family, link, eta, y, weights)
            rows = [_working(family, link, y, state, weights, observed) for observed in (0, 1)]
        return state.deviance, [
            state.eta,
            state.mu,
            *(values for found in rows for values in (found.weights, found.response)),
        ]

    serial, pooled = evaluate(1), evaluate(4)
    assert serial[0] == pooled[0]
    for one, other in zip(serial[1], pooled[1], strict=True):
        _same_bits(one, other)


class _DoubledPoisson(Poisson):
    def deviance_unit(self, y, mu):
        return 2.0 * super().deviance_unit(y, mu)


class _ShiftedLog(LogLink):
    def inverse(self, eta):
        return 1.0 + np.exp(eta)


def _with(obj, name, value):
    setattr(obj, name, value)
    return obj


OVERRIDES = {
    "family subclass": lambda: (_DoubledPoisson(), LogLink()),
    "link subclass": lambda: (Poisson(), _ShiftedLog()),
    "deviance set on the family": lambda: (
        _with(Poisson(), "deviance_unit", lambda y, mu: np.full(len(y), 7.0)),
        LogLink(),
    ),
    "variance set on the family": lambda: (
        _with(Poisson(), "variance", lambda mu: 3.0 * mu),
        LogLink(),
    ),
    "inverse set on the link": lambda: (
        Poisson(),
        _with(LogLink(), "inverse", lambda eta: 2.0 * np.exp(eta)),
    ),
    "clip set on the link": lambda: (
        Poisson(),
        _with(LogLink(), "clip_eta", lambda eta: np.clip(eta, -1.0, 1.0)),
    ),
    "domain set on the link": lambda: (
        Poisson(),
        _with(LogLink(), "eta_domain", (-5.0, 5.0)),
    ),
}
OTHER_PAIRS = {
    "gaussian identity": lambda: (Gaussian(), IdentityLink()),
    "poisson identity": lambda: (Poisson(), IdentityLink()),
    "poisson sqrt": lambda: (Poisson(), SqrtLink()),
    "gamma inverse": lambda: (Gamma(), InverseLink()),
    "binomial probit": lambda: (Binomial(), ProbitLink()),
    "binomial cloglog": lambda: (Binomial(), CloglogLink()),
    "binomial log": lambda: (Binomial(), LogLink()),
    "theta not estimated yet": lambda: (NegativeBinomial("auto"), LogLink()),
    "tweedie power in single precision": lambda: (Tweedie(np.float32(1.37)), LogLink()),
    "tweedie power in an array": lambda: (Tweedie(np.array(1.37)), LogLink()),
}


@pytest.mark.parametrize("case", [*OVERRIDES, *OTHER_PAIRS])
def test_a_pair_that_is_not_covered_is_left_to_the_reference(case, small_blocks):
    family, link = (OVERRIDES | OTHER_PAIRS)[case]()
    row = np.full(N, 0.5)
    assert passes.state_rows(family, link, row, row, row) is None
    assert passes.fisher_rows(family, link, row, row, row, row) is None
    assert passes.observed_rows(family, link, row, row, row, row) is None
    assert small_blocks == []


@pytest.mark.parametrize(
    ("case", "expected_mu", "expected_unit"),
    [
        ("family subclass", 1.0, 4.0),
        ("link subclass", 2.0, 4.0),
        ("deviance set on the family", 1.0, 7.0),
        ("inverse set on the link", 2.0, 4.0),
        ("clip set on the link", 1.0, 2.0),
    ],
)
def test_an_override_decides_the_state(case, expected_mu, expected_unit, small_blocks):
    """At ``eta = 0`` and ``y = 0`` the shipped state is a mean of 1 and a unit deviance of 2."""
    family, link = OVERRIDES[case]()
    y, weights = np.zeros(N), np.ones(N)
    state = _state(family, link, np.zeros(N), y, weights)
    _same_bits(state.mu, np.full(N, expected_mu))
    assert state.deviance == N * expected_unit


def test_rows_the_kernels_cannot_read_are_left_to_the_reference(small_blocks, monkeypatch):
    family, link = PAIRS["poisson"]
    row = np.full(N, 0.5)

    def covered(*rows):
        return passes.state_rows(family, link, *rows) is not None

    assert covered(row, row, row)
    read_only = row.copy()
    read_only.setflags(write=False)
    assert covered(read_only, read_only, read_only)
    assert not covered(row, np.full(2 * N, 0.5)[::2], row)
    assert not covered(row, row.astype(np.float32), row)
    assert not covered(row, row.astype(">f8"), row)
    assert not covered(row, row[:-1], row)
    assert not covered(row, row.tolist(), row)
    assert not covered(row, row[:, None], row)
    monkeypatch.setattr(passes, "MIN_ROWS", N + 1)
    assert not covered(row, row, row)


def test_a_fit_on_few_rows_loads_no_kernel(monkeypatch):
    def refuse(*args):
        raise AssertionError("a pass ran on fewer rows than MIN_ROWS")

    monkeypatch.setattr(passes, "_run", refuse)
    frame, responses = _book(400)
    SuperGLM(family="poisson", features={"x": Numeric()}).fit(frame, responses["poisson"])


@pytest.mark.parametrize("fewer", [1, 0], ids=["below the compiled size", "at it"])
@pytest.mark.parametrize("kind", [np.float16, np.float32, np.array])
def test_a_fit_reports_its_tweedie_familys_own_deviance_in_any_power_type(kind, fewer):
    """A row more or less must not change which ``2 - p`` the reported deviance is formed with.

    The family rounds ``2 - p`` in the type of its power, so a compiled pass that takes the power
    as float64 reports another family's deviance, and one handed an array does not run.
    """
    n = passes.MIN_ROWS - fewer
    frame, y = pd.DataFrame({"x": np.arange(n) % 2.0}), np.resize([0.0, 0.0, 1.0, 2.0], n)
    family = Tweedie(kind(1.37))
    model = SuperGLM(family=family, features={"x": Numeric()}, selection_penalty=0.0).fit(frame, y)
    own = float(np.sum(family.deviance_unit(y, model.predict(frame))))
    assert model.result.deviance == pytest.approx(own, rel=1e-12)


def test_a_float64_tweedie_power_keeps_the_compiled_passes(small_blocks):
    row = np.full(N, 0.5)
    for power in (1.37, np.float64(1.37)):
        assert passes.state_rows(Tweedie(power), LogLink(), row, row, row) is not None


def test_every_kernel_is_compiled_by_the_passes_that_call_it():
    listed = {kernel for own in passes._OWN.values() for kernel in own}
    assert listed | set(passes._EVERY_FAMILY) == set(passes._SIGNATURES)


def _book(n):
    rng = np.random.default_rng(11)
    frame = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "s": rng.uniform(size=n),
            "g": rng.choice(list("abcd"), n),
        }
    )
    mean = np.exp(-0.5 + 0.3 * frame["x"] + np.sin(4 * frame["s"]) + 0.4 * (frame["g"] == "b"))
    size = rng.gamma(2.0, mean / 2.0)
    return frame, {
        "poisson": rng.poisson(mean).astype(float),
        "gamma": size + 1e-6,
        "tweedie": size * (rng.uniform(size=n) < 0.4),
        "nb2": rng.poisson(size).astype(float),
        "binomial": (rng.uniform(size=n) < mean / (1.0 + mean)).astype(float),
    }


def _fitted(name, frame, y, weights):
    family, link = PAIRS[name]
    model = SuperGLM(
        family=family,
        link=link,
        features={"x": Numeric(), "s": PSpline(n_knots=6), "g": Categorical()},
    )
    return model.fit_reml(frame, y, sample_weight=weights)


@pytest.mark.parametrize("name", ["poisson", "gamma", "tweedie", "nb2", "binomial"])
def test_a_fit_on_the_compiled_passes_is_the_reference_fit(name, small_blocks, monkeypatch):
    n = 1200
    frame, responses = _book(n)
    weights = np.ones(n) if name in ("nb2", "binomial") else np.linspace(0.5, 1.5, n)
    compiled = _fitted(name, frame, responses[name], weights)
    assert len(small_blocks) > 2 * compiled.result.n_iter
    small_blocks.clear()
    monkeypatch.setattr(passes, "MIN_ROWS", n + 1)
    reference = _fitted(name, frame, responses[name], weights)
    assert small_blocks == []

    # The rows are the same bits, so only a deviance's last bits can differ.
    assert compiled.result.n_iter == reference.result.n_iter
    np.testing.assert_allclose(compiled.predict(frame), reference.predict(frame), rtol=1e-9)
    assert compiled.result.deviance == pytest.approx(reference.result.deviance, rel=1e-10)
    assert compiled.result.effective_df == pytest.approx(reference.result.effective_df, rel=1e-8)


@pytest.mark.parametrize("name", ["tweedie", "nb2"])
def test_an_accepted_trials_observed_rows_serve_the_next_iteration(name, monkeypatch):
    """A step's acceptance forms the rows the next step starts from: once, not once each."""
    formed = []

    def spy(**kwargs):
        if kwargs["prefer_observed"]:
            formed.append((kwargs["mu"], kwargs["eta"]))  # held, so no id is used twice
        return coefficient_working_rows(**kwargs)

    monkeypatch.setattr(_fit, "coefficient_working_rows", spy)
    n = 1200
    frame, responses = _book(n)
    _fitted(name, frame, responses[name], np.ones(n))
    assert formed
    assert len({(id(mu), id(eta)) for mu, eta in formed}) == len(formed)


def test_an_iterate_that_is_not_the_last_trial_gets_rows_of_its_own():
    """A rejected trial's rows are never the committed state's."""
    family, link = PAIRS["tweedie"]
    y, weights = np.linspace(0.0, 3.0, N), np.ones(N)
    policy = _fit._IRLSDirectCurvaturePolicy(
        family,
        link,
        y,
        weights,
        use_observed_newton=True,
        working_newton=False,
        return_working_system=False,
        latch=None,
        has_constraints=False,
        use_structured=False,
    )
    committed, rejected = (_state(family, link, np.full(N, eta), y, weights) for eta in (0.25, 1.5))
    assert policy.observed
    for trial in (rejected, committed):
        assert not policy.observed_rows_invalid(trial)
        rows = policy.working_rows(committed.mu, committed.eta)
        expected = _working(family, link, y, committed, weights, True)
        _same_bits(rows.weights, expected.weights)
        _same_bits(rows.response, expected.response)


def test_an_estimators_fit_keeps_one_set_of_threads():
    assert not on_fit_threads()
    with estimator_scope(n_jobs=2):
        assert on_fit_threads()
    assert not on_fit_threads()
