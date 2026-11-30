"""The exact REML search's start when its fits lie on the criterion's plateau (#759)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

import superglm.reml.direct as direct
from superglm import FactorSmooth, LambdaPolicy, RandomEffect, SuperGLM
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


def _model(family: str = "gaussian", select: bool = True, **kwargs) -> SuperGLM:
    return SuperGLM(family=family, features=_features(select), discrete=False, **kwargs)


def _held_model(family: str, select: bool, held: int, value: float) -> SuperGLM:
    """The nine splines with the last ``held`` fixed at ``value`` (``LambdaPolicy.fixed``)."""
    features = {
        f"x{j}": Spline(
            kind="ps",
            k=10,
            knot_strategy="quantile_tempered",
            select=select,
            lambda_policy=LambdaPolicy.fixed(value) if j >= _INPUTS - held else None,
        )
        for j in range(_INPUTS)
    }
    return SuperGLM(family=family, features=features, discrete=False)


def _gamma_rows(seed: int, n: int = 50) -> tuple[pd.DataFrame, np.ndarray]:
    """The issue's inputs with a Gamma response of mean exp(0.5 + 0.7 f) and shape 2."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(size=(n + 5000, _INPUTS))
    signal = np.sin(2 * np.pi * x[:n, 0]) + 0.5 * x[:n, 1]
    rng.normal(size=n + 5000)
    y = rng.gamma(2.0, np.exp(0.5 + 0.7 * signal) / 2.0)
    return pd.DataFrame(x[:n], columns=[f"x{j}" for j in range(_INPUTS)]), y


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
    assert not caught, [str(w.message) for w in caught]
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


def test_frequency_weights_start_and_step_as_their_expanded_rows_do():
    """Frequency weights of 3 on 50 rows are 150 likelihood units on a design of
    rank 50: the criterion falls toward lambda = 0 by 50 per unit of log lambda,
    there is no plateau, and the compact fit starts and steps as the expanded copy
    does, to rounding through the start's Hessian factor (sqrt(u) relative).
    Unfixed (a count of positive-weight rows) the compact fit took the plateau
    start: 182.5 after one step against -403.7 expanded.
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
    assert fit["converged"] and not caught, [str(w.message) for w in caught]
    assert fit["profile"]["reml_plateau_start"] == sorted(set(names) - {"g"})
    minimum = reference["objective"]
    assert fit["objective"] <= minimum + np.sqrt(NEWTON_REML_TOL_DEFAULT) * (1 + abs(minimum))
    assert model.training_telemetry()["edf"]["total"] < 25


def test_a_pre_solve_that_leaves_the_plateau_keeps_its_end_point(monkeypatch):
    """Gamma, 50 rows, 82 coefficients: the pre-solve starts on the plateau and
    leaves it (its end point has about 33 residual degrees of freedom), so the
    exact search starts there, as before #759. Unfixed (a count of rows) the
    pre-solve was skipped for the plateau start, which ends higher: 81.28 against
    80.69. The end point is judged as the cold fit is, by both counts, read off the
    pre-solve's last candidate, so the judgement costs no PIRLS solve: unfixed, a
    side refit judged it by leverage alone and made 13 solves against 12, outside
    the search's PIRLS time and trace. Mutations: a leverage-only gate; the refit.
    """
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

    monkeypatch.setattr(direct, "on_reml_plateau", judge)
    monkeypatch.setattr(direct, "fit_irls_direct", solve)
    fit = _quiet_fit(_model("gamma"), X, y)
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
    ("family", "seed", "select", "value"),
    [("gaussian", 1008, True, 1000.0), ("gamma", 1003, False, 1.0)],
)
def test_fixed_smoothing_is_read_at_its_value_not_at_the_bootstrap_seed(
    family, seed, select, value, monkeypatch
):
    """Nine splines on 50 rows, the last five held by ``LambdaPolicy.fixed``. The
    cold bootstrap takes every penalty at its 1e-4 seed and goes through the rows,
    but the criterion holds the five at their values. There the Gaussian fit keeps
    13.5 residual degrees of freedom by leverage and 43.8 by the profiled scale, and
    the criterion falls along the free penalties (slope -15.6): no plateau, so the
    search runs exactly as with the rule switched off (77.3901). Unfixed, the check
    read the seeds and took the plateau start (77.2007). Mutation: profiling the
    reading on the search's own scale data joins the Gamma warm starts and moves
    this Gamma fit's objectives in their last bits.
    """
    X, y = _rows(seed, 50) if family == "gaussian" else _gamma_rows(seed)

    def fit() -> tuple[dict, np.ndarray]:
        model = _held_model(family, select, held=5, value=value)
        return _quiet_fit(model, X, y), model.predict(X)

    with_rule, predicted = fit()
    monkeypatch.setattr(direct, "on_reml_plateau", lambda *readings: False)
    without_rule, predicted_without = fit()
    assert "reml_plateau_start" not in with_rule["profile"]
    assert with_rule["objective_history"] == without_rule["objective_history"]
    np.testing.assert_array_equal(predicted, predicted_without)


def test_fixed_smoothing_that_keeps_the_fit_on_the_plateau_keeps_the_start():
    """With one of nine splines held at 10, the eight free ones still reproduce the
    50 rows at their seeds, read at the held value: 0.05 residual degrees of
    freedom by leverage and 0.3 by the scale. The free components, and only they,
    take the plateau start. Mutation: no start wherever a component is fixed.
    """
    X, y = _rows(1000, 50)
    fit = _quiet_fit(_held_model("gaussian", True, held=1, value=10.0), X, y)
    free = sorted(name for name in fit["lambdas"] if not name.startswith("x8:"))
    assert fit["profile"].get("reml_plateau_start") == free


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


def test_a_cold_fit_whose_residuals_keep_a_degree_of_freedom_keeps_its_seeds():
    """With 10 basis functions per spline, the factor smooth's seeds at lambda = 1
    leave the cold fit under one residual degree of freedom by leverage (about
    0.5) but about 4 by the profiled scale: the residuals are not negligible, the
    criterion is not flat (its slope along the common scale is about -1.7), and
    the Fellner-Schall step from the seeds is kept. Mutation: reading leverage
    alone starts it.
    """
    X, y = _factor_smooth_rows()
    fit = _quiet_fit(_factor_smooth_model("fs", spline_k=10), X, y, max_reml_iter=1)
    assert "reml_plateau_start" not in fit["profile"]
