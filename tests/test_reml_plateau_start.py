"""The REML search's start when its fits can lie on the criterion's plateau (#759)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import superglm.reml.direct as direct
import superglm.reml.discrete as discrete
from superglm import (
    Categorical,
    FactorSmooth,
    LambdaPolicy,
    RandomEffect,
    SmoothingIdentificationWarning,
    SuperGLM,
    Tweedie,
)
from superglm.features.spline import Spline
from superglm.group_matrix import FactorSmoothGroupMatrix
from superglm.model.reml_execute import NEWTON_REML_TOL_DEFAULT

_INPUTS = 9  # with k=10 and select=True: 81 coefficients and an intercept


def _rows(seed: int, n: int) -> tuple[pd.DataFrame, np.ndarray]:
    """The first ``n`` rows of the issue's draws, which also held 5000 test rows."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n + 5000, _INPUTS))
    y = np.sin(2 * np.pi * x[:, 0]) + 0.5 * x[:, 1] + rng.normal(size=n + 5000)
    return pd.DataFrame(x[:n], columns=[f"x{j}" for j in range(_INPUTS)]), y[:n]


def _features(select: bool = True) -> dict[str, Spline]:
    return {
        f"x{j}": Spline(kind="ps", k=10, knot_strategy="quantile_tempered", select=select)
        for j in range(_INPUTS)
    }


def _model(
    family: str = "gaussian", select: bool = True, discrete: bool = False, **kwargs
) -> SuperGLM:
    return SuperGLM(family=family, features=_features(select), discrete=discrete, **kwargs)


def _held_model(family: str, held: int, value: float, discrete: bool = False) -> SuperGLM:
    """The nine selected splines with the last ``held`` fixed at ``value`` (``LambdaPolicy.fixed``)."""
    features = {
        f"x{j}": Spline(
            kind="ps",
            k=10,
            knot_strategy="quantile_tempered",
            select=True,
            lambda_policy=LambdaPolicy.fixed(value) if j >= _INPUTS - held else None,
        )
        for j in range(_INPUTS)
    }
    return SuperGLM(family=family, features=features, discrete=discrete)


def _gamma_rows(seed: int, n: int = 50) -> tuple[pd.DataFrame, np.ndarray]:
    """The issue's inputs with a Gamma response of mean exp(0.5 + 0.7 f) and shape 2."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n + 5000, _INPUTS))
    signal = np.sin(2 * np.pi * x[:n, 0]) + 0.5 * x[:n, 1]
    rng.normal(size=n + 5000)
    y = rng.gamma(2.0, np.exp(0.5 + 0.7 * signal) / 2.0)
    return pd.DataFrame(x[:n], columns=[f"x{j}" for j in range(_INPUTS)]), y


def _assert_only_the_smoothing_note(caught) -> None:
    """A fit with at least as many coefficients as observations warns that its smoothing
    may not be identified (``SmoothingIdentificationWarning``), and of nothing else."""
    assert [w.category for w in caught] == [SmoothingIdentificationWarning], [
        str(w.message) for w in caught
    ]


def _quiet_fit(model: SuperGLM, X, y, **kwargs) -> dict:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(X, y, **kwargs)
    return model.reml_diagnostics()


@pytest.mark.parametrize("seed", [1002, 1008])
def test_more_coefficients_than_rows_reaches_the_criterion_minimum(seed):
    """82 coefficients on 50 Gaussian rows: the default search converges to the
    REML minimum the search reaches from every lambda at 1, not to a fit through
    the rows. Unfixed, seed 1002 stops certified on the plateau at 98.4 (the
    minimum is 72.3, 48.9 degrees of freedom of 50) and seed 1008 reaches 74.8
    but stops at max_reml_iter. Both searches stop on the same rule, so their
    minima agree to sqrt(reml_tol) relative; the plateau sits 26 units above.
    """
    X, y = _rows(seed, 50)
    reference = _model()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        names = list(_model().fit_reml(X, y, max_reml_iter=1).reml_diagnostics()["lambdas"])
        reference.fit_reml(X, y, lambda2_init=dict.fromkeys(names, 1.0))
    assert reference.reml_diagnostics()["converged"]

    model = _model()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y)
    diagnostics = model.reml_diagnostics()
    assert diagnostics["converged"], diagnostics["termination_reason"]
    _assert_only_the_smoothing_note(caught)
    minimum = reference.reml_diagnostics()["objective"]
    assert diagnostics["objective"] <= minimum + np.sqrt(NEWTON_REML_TOL_DEFAULT) * (
        1 + abs(minimum)
    )
    assert model.training_telemetry()["edf"]["total"] < len(y) / 2


@pytest.mark.parametrize(
    ("family", "n", "zero_weight_rows", "semantics", "starts"),
    [
        ("gaussian", 50, 0, "prior", True),  # 82 coefficients, 50 rows of rank 50
        ("gaussian", 100, 60, "prior", True),  # 40 rows carry weight
        ("gaussian", 100, 0, "prior", False),  # fewer coefficients than rows
        ("gaussian", 50, 0, "frequency", False),  # weights of 3: N = 150 > rank 50
        ("poisson", 50, 0, "prior", False),  # known scale: no plateau
    ],
)
def test_the_plateau_start_runs_only_where_the_cold_fit_has_no_residual_df(
    family, n, zero_weight_rows, semantics, starts, monkeypatch
):
    """The cold seeds are replaced only where the fit at them has less than one
    residual degree of freedom, both by leverage and by the profiled scale
    (``on_reml_plateau``); elsewhere the search runs as before. Where they are, the
    start names every estimated component and is in the information's units:
    prior weights times 2**8 give starts 2**8 times larger, to rounding (n u
    relative). Mutations: a count of positive-weight rows starts the frequency
    fit, and counting every row misses the 40-row case.
    """
    X, y = _rows(1008, n)
    if family == "poisson":
        y = np.random.default_rng(1).poisson(np.exp(0.3 * y)).astype(float)
    returned: list[dict[str, float]] = []
    real = direct.plateau_start_lambdas

    def spy(*args, **kwargs):
        returned.append(real(*args, **kwargs))
        return returned[-1]

    monkeypatch.setattr(direct, "plateau_start_lambdas", spy)
    weight = np.full(n, 3.0 if semantics == "frequency" else 1.0)
    weight[:zero_weight_rows] = 0.0
    started = []
    for scale in (1.0, 2.0**8) if semantics == "prior" else (1.0,):
        model = _model(family, weight_semantics=semantics)
        fit = _quiet_fit(model, X, y, sample_weight=scale * weight, max_reml_iter=1)
        started.append(fit["profile"].get("reml_plateau_start"))
    assert bool(started[0]) is starts
    if starts:
        assert started[0] == sorted(model.reml_diagnostics()["lambdas"])
        for name, value in returned[0].items():
            assert returned[1][name] == pytest.approx(2.0**8 * value, rel=n * np.finfo(float).eps)


@pytest.mark.pins_behaviour
def test_frequency_weights_start_and_step_as_their_expanded_rows_do():
    """Control (pins): frequency weights of 3 on 50 rows are 150 likelihood units
    on a design of rank 50: the criterion falls toward lambda = 0 by 50 per unit of
    log lambda, there is no plateau, and the compact fit starts and steps as the
    expanded copy does, to rounding through the start's Hessian factor (sqrt(u)
    relative), as before the plateau start. Mutation: a count of positive-weight
    rows takes the start, 182.5 after one step against -403.7 expanded.
    """
    X, y = _rows(1008, 50)
    rows = np.repeat(np.arange(50), 3)
    compact = _quiet_fit(
        _model(select=False, weight_semantics="frequency"),
        X,
        y,
        sample_weight=np.full(50, 3.0),
        max_reml_iter=1,
    )
    expanded = _quiet_fit(
        _model(select=False, weight_semantics="frequency"),
        X.iloc[rows].reset_index(drop=True),
        y[rows],
        max_reml_iter=1,
    )
    assert "reml_plateau_start" not in compact["profile"]
    tol = np.sqrt(np.finfo(float).eps)
    first, first_expanded = compact["objective_history"][0], expanded["objective_history"][0]
    assert first == pytest.approx(first_expanded, rel=tol)
    assert compact["objective"] == pytest.approx(expanded["objective"], rel=tol)


def test_a_random_effect_the_rows_do_not_inform_keeps_its_seed_beside_the_splines():
    """Zero weights hold out one of two levels, so the random effect's
    intercept-centred information is 0 and it has no start of its own: it keeps
    its seed, and the nine splines still take theirs. Unfixed, its missing start
    vetoed every spline's, and the fit ended through the 50 carried rows (97.3,
    49.0 degrees of freedom, a line-search warning); every lambda at 1 reaches
    64.6 at 9.4.
    """
    X, y = _rows(1000, 100)
    X["g"] = np.where(np.arange(100) < 50, "carried", "held")
    weight = np.r_[np.ones(50), np.zeros(50)]

    def make() -> SuperGLM:
        return SuperGLM(
            family="gaussian", features={**_features(), "g": RandomEffect()}, discrete=False
        )

    names = list(_quiet_fit(make(), X, y, sample_weight=weight, max_reml_iter=1)["lambdas"])
    reference = _quiet_fit(
        make(), X, y, sample_weight=weight, lambda2_init=dict.fromkeys(names, 1.0)
    )
    model = make()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y, sample_weight=weight)
    fit = model.reml_diagnostics()
    assert fit["converged"], fit["termination_reason"]
    _assert_only_the_smoothing_note(caught)
    assert fit["profile"]["reml_plateau_start"] == sorted(set(names) - {"g"})
    minimum = reference["objective"]
    assert fit["objective"] <= minimum + np.sqrt(NEWTON_REML_TOL_DEFAULT) * (1 + abs(minimum))
    assert model.training_telemetry()["edf"]["total"] < 25


@pytest.fixture(scope="module")
def gamma_off_plateau():
    X, y = _gamma_rows(1016)
    judged: list[tuple[float, ...]] = []
    solves: list[str | None] = []
    real_judge, real_fit = direct.on_reml_plateau, direct.fit_irls_direct

    def judge(*readings):
        judged.append(readings)
        return real_judge(*readings)

    def solve(**kwargs):
        solves.append(kwargs.get("trace_purpose"))
        return real_fit(**kwargs)

    starts = []
    real_start = discrete.plateau_start_lambdas

    def start(*args, **kwargs):
        starts.append(1)
        return real_start(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(direct, "on_reml_plateau", judge)
        patch.setattr(direct, "fit_irls_direct", solve)
        patch.setattr(discrete, "plateau_start_lambdas", start)
        fit = _quiet_fit(_model("gamma"), X, y)
    return fit, judged, solves, starts


def test_a_pre_solve_that_leaves_the_plateau_keeps_its_end_point(gamma_off_plateau):
    """Gamma, 50 rows, 82 coefficients: the pre-solve starts on the plateau and
    leaves it (its end point has about 33 residual degrees of freedom), so the
    exact search starts there, as before #759. Unfixed (a count of rows) the
    pre-solve was skipped for the plateau start, which ends higher: 81.28 against
    80.69. The end point is judged as the cold fit is, by both counts, read off the
    pre-solve's last candidate, so the judgement costs no PIRLS solve: unfixed, a
    side refit judged it by leverage alone and made 13 solves against 12, outside
    the search's PIRLS time and trace. Mutations: a leverage-only gate; the refit.
    """
    fit, judged, solves, _ = gamma_off_plateau
    assert fit["n_presolve_iter"] > 0
    assert "reml_plateau_start" not in fit["profile"]
    assert "reml_presolve_on_plateau" not in fit["profile"]
    assert len(judged) == 1 and len(judged[0]) == 2 and min(judged[0]) > 1.0, judged
    assert set(solves) <= {"reml_candidate", "reml_line_search"}, solves


def test_a_pre_solve_that_ends_on_the_plateau_hands_over_to_the_plateau_start():
    """Gamma without shrinkage (select=False), 50 rows, 82 coefficients: the
    pre-solve ends on a fit with no residual degree of freedom, so the exact
    search starts cold and takes the plateau start. Unfixed it started from that
    end point and stopped there, through the rows (99.9, 49.0 degrees of freedom);
    the plateau start reaches 81.3 at 10.6.
    """
    X, y = _gamma_rows(1007)
    model = _model("gamma", select=False)
    fit = _quiet_fit(model, X, y)
    assert model.training_telemetry()["edf"]["total"] < len(y) / 2
    assert fit["converged"], fit["termination_reason"]
    assert fit["profile"].get("reml_presolve_on_plateau") is True
    assert fit["profile"]["reml_plateau_start"]


@pytest.mark.parametrize(
    ("family", "seed", "held", "value"),
    [("gamma", 1007, 2, 1e-4), ("gaussian", 1008, 5, 1000.0)],
)
def test_a_fit_with_fixed_smoothing_keeps_the_ordinary_start(
    family, seed, held, value, monkeypatch
):
    """Nine selected splines on 50 rows, the last ``held`` fixed by
    ``LambdaPolicy.fixed``. The plateau start serves fits that estimate every
    component, so these search exactly as with the rule switched off, by the same
    PIRLS solves. Unfixed, the Gamma fit with two terms at 1e-4, whose pre-solve
    ends on the plateau, took the start and ended at 143.92 against 106.42; the
    Gaussian fit with five at 1000 judged the plateau by a side fit at the fixed
    values, 18 PIRLS solves against 17 for the same result.
    """
    X, y = _rows(seed, 50) if family == "gaussian" else _gamma_rows(seed)
    solves: list[str | None] = []
    real_fit = direct.fit_irls_direct

    def solve(**kwargs):
        solves.append(kwargs.get("trace_purpose"))
        return real_fit(**kwargs)

    def fit() -> tuple[dict, np.ndarray, list[str | None]]:
        solves.clear()
        model = _held_model(family, held=held, value=value)
        return _quiet_fit(model, X, y), model.predict(X), list(solves)

    monkeypatch.setattr(direct, "fit_irls_direct", solve)
    with_rule, predicted, with_solves = fit()
    monkeypatch.setattr(direct, "on_reml_plateau", lambda *readings: False)
    without_rule, predicted_without, without_solves = fit()
    assert with_rule["objective_history"] == without_rule["objective_history"]
    assert with_solves == without_solves
    np.testing.assert_array_equal(predicted, predicted_without)
    assert "reml_plateau_start" not in with_rule["profile"]
    assert "reml_presolve_on_plateau" not in with_rule["profile"]


def _factor_smooth_rows() -> tuple[pd.DataFrame, np.ndarray]:
    """30 rows of four inputs and a 10-level group (three rows a level)."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame(rng.uniform(size=(30, 4)), columns=[f"x{j}" for j in range(4)])
    X["g"] = np.arange(30) % 10
    return X, np.sin(2 * np.pi * X["x0"].to_numpy()) + rng.normal(size=30)


def _factor_smooth_model(basis: str, spline_k: int) -> SuperGLM:
    return SuperGLM(
        family="gaussian",
        features={f"x{j}": Spline(kind="ps", k=spline_k, select=True) for j in range(4)},
        interactions=[FactorSmooth("x0", group="g", basis=basis, kind="ps", k=6)],
    )


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_the_plateau_start_reads_a_factor_smooth_from_its_level_blocks(basis, monkeypatch):
    """Four splines with 12 basis functions reproduce 30 rows; beside them a factor
    smooth over 10 levels takes the plateau start too. Its Gram trace is summed
    from the per-level blocks (sum-to-zero coordinates add the last level's block
    to each), equal to the full Gram's to rounding (width u relative), and the full
    factor-smooth Gram, quadratic in the levels, is never formed: unfixed, it was,
    once, for that trace.
    """
    X, y = _factor_smooth_rows()
    formed: list[int] = []
    real = FactorSmoothGroupMatrix._public_gram

    def spy(self, local_gram):
        formed.append(self.shape[1])
        return real(self, local_gram)

    monkeypatch.setattr(FactorSmoothGroupMatrix, "_public_gram", spy)
    model = _factor_smooth_model(basis, spline_k=12)
    fit = _quiet_fit(model, X, y, max_reml_iter=1)
    assert f"x0:g:{basis}:wiggle" in fit["profile"]["reml_plateau_start"]
    assert formed == []
    from superglm.reml.discrete import _weighted_gram_trace

    gm = next(m for m in model._dm.group_matrices if isinstance(m, FactorSmoothGroupMatrix))
    weights = np.random.default_rng(4).uniform(0.5, 2.0, size=30)
    assert _weighted_gram_trace(gm, weights) == pytest.approx(
        np.trace(gm.gram(weights)), rel=gm.shape[1] * np.finfo(float).eps
    )


def test_caller_values_win_and_the_profile_names_only_the_starts_it_set():
    """Every lambda the caller supplies is kept, and the start runs only for the
    rest: with all 18 supplied nothing is started and the profile names none
    (unfixed, it named all 18); with one term's two supplied, it names the other 16.
    """
    X, y = _rows(1008, 50)
    names = sorted(_quiet_fit(_model(), X, y, max_reml_iter=1)["lambdas"])
    supplied = _quiet_fit(_model(), X, y, max_reml_iter=1, lambda2_init=dict.fromkeys(names, 13.0))
    assert "reml_plateau_start" not in supplied["profile"]
    assert supplied["lambda_history"][0] == dict.fromkeys(names, 13.0)
    partial = {"x0:null": 13.0, "x0:wiggle": 13.0}
    some = _quiet_fit(_model(), X, y, max_reml_iter=1, lambda2_init=partial)
    assert some["profile"]["reml_plateau_start"] == [n for n in names if n not in partial]
    assert {k: some["lambda_history"][0][k] for k in partial} == partial


@pytest.mark.pins_behaviour
def test_a_cold_fit_whose_residuals_keep_a_degree_of_freedom_keeps_its_seeds():
    """Control (pins): with 10 basis functions per spline, the factor smooth's
    seeds at lambda = 1 leave the cold fit under one residual degree of freedom
    by leverage (about 0.5) but about 4 by the profiled scale: the residuals are
    not negligible, the criterion is not flat (its slope along the common scale
    is about -1.7), and the Fellner-Schall step from the seeds is kept, as before
    the plateau start. Mutation: reading leverage alone starts it.
    """
    X, y = _factor_smooth_rows()
    fit = _quiet_fit(_factor_smooth_model("fs", spline_k=10), X, y, max_reml_iter=1)
    assert "reml_plateau_start" not in fit["profile"]


def _tweedie_rows(seed: int, n: int = 50) -> tuple[pd.DataFrame, np.ndarray]:
    """The issue's inputs with a compound Poisson-gamma response (power 1.5) of mean
    exp(1 + 0.7 f) and dispersion 0.3: a zero has probability below 5e-4 a row, so a
    fit can pass through every training row."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n + 5000, _INPUTS))
    mu = np.exp(1.0 + 0.7 * (np.sin(2 * np.pi * x[:, 0]) + 0.5 * x[:, 1]))
    rng.normal(size=n + 5000)
    counts = rng.poisson(mu**0.5 / 0.15)
    claim = 0.15 * mu**0.5
    y = np.array([rng.gamma(c, s) if c else 0.0 for c, s in zip(counts, claim, strict=True)])
    return pd.DataFrame(x[:n], columns=[f"x{j}" for j in range(_INPUTS)]), y[:n]


def _weighted_rows(seed: int, n: int = 50) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """``n`` rows of nine inputs with prior weights uniform on [0.6, 1.4], a Gaussian
    response, and 300 held-out rows after them."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n + 300, _INPUTS))
    rng.integers(0, n // 3, size=n + 300)
    weight = rng.uniform(0.6, 1.4, size=n)
    y = np.sin(2 * np.pi * x[:, 0]) + 0.5 * x[:, 1] + rng.normal(size=n + 300)
    return pd.DataFrame(x, columns=[f"x{j}" for j in range(_INPUTS)]), y, weight


@pytest.mark.parametrize(
    ("family", "n", "zero_weight_rows", "semantics", "starts"),
    [
        ("gaussian", 50, 0, "prior", True),  # 82 coefficients, 50 rows
        ("gaussian", 100, 60, "prior", True),  # 40 rows carry weight
        ("gaussian", 100, 0, "prior", False),  # fewer coefficients than rows
        ("gaussian", 50, 0, "frequency", False),  # weights of 3: N = 150
        ("poisson", 50, 0, "prior", False),  # known scale: no plateau
    ],
)
def test_a_binned_fit_starts_from_the_published_start_only_where_it_can_reach_the_plateau(
    family, n, zero_weight_rows, semantics, starts, monkeypatch
):
    """A binned fit with its scale profiled, every component estimated and at
    least N - 1 coefficients for its N likelihood units (rows carrying weight, or
    the frequency weights' sum) starts its search from the published start: its
    first candidate is that start, and the profile names every component.
    Every other binned fit starts from the seeds, as before. The start is in the
    information's units: prior weights times 2**8 give starts 2**8 times larger,
    to rounding (n u relative). Mutations: counting rows instead of likelihood
    units (the 40-row and frequency cases), dropping the count (100 rows) or the
    scale condition (Poisson), not naming the start.
    """
    X, y = _rows(1008, n)
    if family == "poisson":
        y = np.random.default_rng(1).poisson(np.exp(0.3 * y)).astype(float)
    returned: list[dict[str, float]] = []
    real = discrete.plateau_start_lambdas

    def spy(*args, **kwargs):
        returned.append(real(*args, **kwargs))
        return returned[-1]

    monkeypatch.setattr(discrete, "plateau_start_lambdas", spy)
    weight = np.full(n, 3.0 if semantics == "frequency" else 1.0)
    weight[:zero_weight_rows] = 0.0
    fits = []
    for scale in (1.0, 2.0**8) if semantics == "prior" else (1.0,):
        model = _model(family, discrete=True, weight_semantics=semantics)
        fits.append(_quiet_fit(model, X, y, sample_weight=scale * weight, max_reml_iter=1))
    assert bool(returned) is starts
    assert bool(fits[0]["profile"].get("reml_plateau_start")) is starts
    if starts:
        names = sorted(fits[0]["lambdas"])
        assert fits[0]["profile"]["reml_plateau_start"] == names == sorted(returned[0])
        first_candidate = fits[0]["lambda_history"][1]
        for name, value in returned[0].items():
            # the search steps in log lambda: exp(log x) is x to (2 + |log x|) u
            bound = (2.0 + abs(np.log(value))) * np.finfo(float).eps
            assert first_candidate[name] == pytest.approx(value, rel=bound)
        for name, value in returned[0].items():
            assert returned[1][name] == pytest.approx(2.0**8 * value, rel=n * np.finfo(float).eps)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("family", "seed", "held", "value"),
    [("gamma", 1007, 2, 1e-4), ("gaussian", 1008, 5, 1000.0)],
)
def test_a_binned_fit_with_fixed_smoothing_keeps_the_seeds(family, seed, held, value, monkeypatch):
    """Control (pins): nine selected splines on 50 rows with the last ``held``
    fixed by ``LambdaPolicy.fixed``. Components fixed near zero hold a fit on the
    plateau whatever the free ones do, so the binned search starts these from
    the seeds, exactly as with the rule switched off. Mutation: dropping the
    all-estimated condition.
    """
    X, y = _rows(seed, 50) if family == "gaussian" else _gamma_rows(seed)

    def fit() -> dict:
        return _quiet_fit(_held_model(family, held=held, value=value, discrete=True), X, y)

    with_rule = fit()
    monkeypatch.setattr(discrete, "plateau_reachable_components", lambda *a, **k: [], raising=False)
    without_rule = fit()
    assert "reml_plateau_start" not in with_rule["profile"]
    assert with_rule["objective_history"] == without_rule["objective_history"]


@pytest.mark.pins_behaviour
def test_an_exact_pre_solve_starts_from_the_seeds(gamma_off_plateau):
    """Control (pins): Gamma, 50 rows, 82 coefficients. The exact route's
    pre-solve is a cached-W search run as a start (``start_out``), and it keeps
    the seeds, so the exact route decides its start as on master
    (``discrete.on_reml_plateau``): here the pre-solve leaves the plateau and the
    exact search ends at 80.69, where a pre-solve from the published start ends
    at 81.28. Mutation: the pre-solve taking the published start.
    """
    fit, _, _, calls = gamma_off_plateau
    assert fit["n_presolve_iter"] > 0
    assert calls == []
    assert "reml_plateau_start" not in fit["profile"]


@pytest.mark.parametrize(("seed", "select"), [(1002, False), (1008, True), (1015, True)])
def test_a_binned_fit_on_the_plateau_ends_where_the_exact_fit_does(seed, select):
    """50 Gaussian rows sit under the 256 bins, so the binned design is the exact
    one, and its search (one working-model update a step) is the exact search:
    from the published start, which the exact route also takes here, it reaches
    the exact fit's REML minimum and converges, to the stop rule's resolution
    (sqrt(reml_tol) relative). The step count is a rounding-dependent trajectory
    and is not compared. Unfixed (the start on
    the exact route only), seed 1002 without selection stopped certified through
    the rows (93.52, 49.0 degrees of freedom of 50, against 76.95) and seeds 1008
    and 1015 with selection stopped at max_reml_iter. Seed 1015's exact search
    takes all of its default updates.
    """
    X, y = _rows(seed, 50)
    exact = _quiet_fit(_model(select=select), X, y)
    model = _model(select=select, discrete=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y)
    fit = model.reml_diagnostics()
    assert fit["converged"], fit["termination_reason"]
    _assert_only_the_smoothing_note(caught)
    assert fit["profile"].get("reml_plateau_start") == sorted(fit["lambdas"])
    minimum = exact["objective"]
    bar = np.sqrt(NEWTON_REML_TOL_DEFAULT) * (1 + abs(minimum))
    assert fit["objective"] == pytest.approx(minimum, abs=bar)
    assert model.training_telemetry()["edf"]["total"] < len(y) / 2


@pytest.mark.parametrize(
    ("rows", "family", "seed", "bins"),
    [
        (_gamma_rows, "gamma", 1007, 256),
        (_gamma_rows, "gamma", 1017, 256),
        (_tweedie_rows, Tweedie(p=1.5), 1003, 256),
        (_tweedie_rows, Tweedie(p=1.5), 1008, 256),
        (_rows, "gaussian", 1003, 16),
        (_gamma_rows, "gamma", 1015, 16),
    ],
)
def test_a_binned_fit_on_the_plateau_leaves_the_rows(rows, family, seed, bins):
    """Gamma, zero-free Tweedie (power 1.5) and, with 16 bins for 50 rows, a
    coarser binned design that still reproduces every row: 82 coefficients
    without shrinkage. From the published start each search converges at 11 to
    18 degrees of freedom, within the exact fits' REML minima to 1e-4 relative
    on the 256-bin designs. Unfixed, each stopped certified through the rows, at
    49.0 or 48.9 degrees of freedom: Gamma 99.94 and 119.91 (exact 81.30 and
    80.82), Tweedie 108.91 and 128.31 (exact 99.77 and 103.96), 16 bins 97.89
    and 102.96.
    """
    X, y = rows(seed) if rows is not _rows else rows(seed, 50)
    model = SuperGLM(family=family, features=_features(False), discrete=True, n_bins=bins)
    fit = _quiet_fit(model, X, y)
    assert model.training_telemetry()["edf"]["total"] < len(y) / 2
    assert fit["converged"], fit["termination_reason"]
    assert fit["profile"].get("reml_plateau_start") == sorted(fit["lambdas"])


def test_prior_weights_in_other_units_keep_a_binned_plateau_fit():
    """Prior weights times c, a power of two, change only the information's
    units, and the published start reads its values in them, so the binned
    search from it is the same search: as many outer iterations, smoothing
    parameters c times as large and predictions equal to those at c = 1, both to
    sqrt(u) relative. 50 weighted Gaussian rows, 82 coefficients: the search
    converges at 73.98 and 15.4 degrees of freedom; unfixed, the binned search
    from the seeds ended at 88.61 and 40.2 at every one of these scales.
    """
    X, y, weight = _weighted_rows(1000)
    features = {f"x{j}": Spline(kind="ps", k=10, select=False) for j in range(_INPUTS)}
    tol = np.sqrt(np.finfo(float).eps)

    def fit(c: float) -> tuple[dict, np.ndarray, float]:
        model = SuperGLM(
            family="gaussian", features=features, discrete=True, weight_semantics="prior"
        )
        published = _quiet_fit(model, X.iloc[:50], y[:50], sample_weight=c * weight)
        edf = model.training_telemetry()["edf"]["total"]
        return published, np.asarray(model.predict(X.iloc[50:])), edf

    reference, predicted, edf = fit(1.0)
    assert reference["converged"] and reference["profile"]["reml_plateau_start"]
    assert edf < 25
    for c in (2.0**-8, 0.25, 4.0, 2.0**8):
        published, other, _ = fit(c)
        assert published["n_reml_iter"] == reference["n_reml_iter"], c
        np.testing.assert_allclose(
            other, predicted, rtol=0.0, atol=tol * np.max(np.abs(predicted)), err_msg=f"c = {c}"
        )
        for name, value in reference["lambdas"].items():
            assert published["lambdas"][name] == pytest.approx(c * value, rel=tol), (c, name)


def test_caller_values_win_over_the_binned_published_start():
    """Every lambda the caller supplies is kept, and the binned start runs only
    for the rest: with all 18 supplied nothing is started; with one term's two
    supplied, the profile names the other 16, and the search's first candidate
    takes the caller's two (to the log-lambda round trip, (2 + |log x|) u).
    Mutations: the start replacing the caller's values, or covering them.
    """
    X, y = _rows(1008, 50)
    names = sorted(_quiet_fit(_model(discrete=True), X, y, max_reml_iter=1)["lambdas"])
    supplied = _quiet_fit(
        _model(discrete=True), X, y, max_reml_iter=1, lambda2_init=dict.fromkeys(names, 13.0)
    )
    assert "reml_plateau_start" not in supplied["profile"]
    partial = {"x0:null": 13.0, "x0:wiggle": 13.0}
    some = _quiet_fit(_model(discrete=True), X, y, max_reml_iter=1, lambda2_init=partial)
    assert some["profile"]["reml_plateau_start"] == [n for n in names if n not in partial]
    bound = (2.0 + np.log(13.0)) * np.finfo(float).eps
    for fit, given in ((supplied, dict.fromkeys(names, 13.0)), (some, partial)):
        first_candidate = fit["lambda_history"][1]
        for name, value in given.items():
            assert first_candidate[name] == pytest.approx(value, rel=bound), name


@pytest.mark.parametrize("ratio", [1.1, 4.0, 14.0])
def test_a_binned_random_intercept_per_row_recovers_the_closed_form_optimum(ratio):
    """52 Gaussian rows, one policy a row, 26 in each of two classes with prior
    weights 1/16 and 1, a fixed class effect and a random intercept per policy:
    53 coefficients for 52 rows, so the binned search takes the published start.
    The classes' marginal variances are tau^2 + 16 phi and tau^2 + phi, so with
    lambda = phi / tau^2 their ratio is R = (1 + 16 lambda) / (1 + lambda), and
    the sample-variance ratio over R is an exact F(25, 25) pivot. The REML
    maximiser sets R to the sample ratio r: lambda* = (r - 1) / (16 - r). The
    profiled criterion's curvature in log lambda there is
    25/4 (16 lambda / (1 + 16 lambda) - lambda / (1 + lambda))**2, so an objective
    within the stop rule's reml_tol (1 + |V|) of the minimum puts log lambda
    within sqrt(2 reml_tol (1 + |V|) / curvature) of log lambda*.
    """
    z = np.random.default_rng(74691).normal(size=(2, 26))
    z -= z.mean(axis=1, keepdims=True)
    z /= z.std(axis=1, ddof=1, keepdims=True)
    y = np.r_[np.sqrt(ratio) * z[0], 0.5 + z[1]]
    X = pd.DataFrame(
        {"policy": [f"p{i}" for i in range(52)], "cls": np.repeat(["light", "heavy"], 26)}
    )
    model = SuperGLM(
        family="gaussian",
        features={"cls": Categorical(), "policy": RandomEffect()},
        discrete=True,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y, sample_weight=np.repeat([1 / 16, 1.0], 26))
    fit = model.reml_diagnostics()
    assert fit["converged"], fit["termination_reason"]
    _assert_only_the_smoothing_note(caught)
    assert fit["profile"].get("reml_plateau_start") == ["policy"]
    optimum = (ratio - 1) / (16 - ratio)
    curvature = 6.25 * (16 * optimum / (1 + 16 * optimum) - optimum / (1 + optimum)) ** 2
    bound = np.sqrt(2 * NEWTON_REML_TOL_DEFAULT * (1 + abs(fit["objective"])) / curvature)
    assert abs(np.log(fit["lambdas"]["policy"] / optimum)) <= bound
