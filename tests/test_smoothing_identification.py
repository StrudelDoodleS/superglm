"""A REML fit with about as many coefficients as observations says its smoothing may not be
identified (``SmoothingIdentificationWarning``).

The ``SuperGLM`` fixtures are ``test_reml_plateau_start``'s: nine selected P-splines, 81 slopes
and an intercept, so 82 coefficients; ``fit_ncv`` reads the same fixtures. The ``SuperLSS``
fixture is a Gaussian location with two P-splines of ``k=10`` and a scale with one of ``k=8``:
27 coefficients over both parameters.

The final tests cover random effects with too few rows per level for REML's Laplace approximation (#1084).
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize_scalar
from sklearn.model_selection import KFold

from superglm import (
    GaussianLS,
    LambdaPolicy,
    SmoothingIdentificationWarning,
    SuperGLM,
    SuperLSS,
    Tweedie,
    cross_validate,
    families,
    re,
    s,
)
from superglm.reml.identified import WeakIdentificationWarning
from tests.test_reml_plateau_start import _held_model, _model, _rows, _tweedie_rows

_NOTE = (
    "The model has 82 coefficients for {n} observations, so the data may not determine its "
    "smoothing: different starts of the smoothing search can give different fits, and their "
    "predictions away from the training rows can differ widely. Use fewer or simpler terms, "
    "fix the smoothing parameters, or fit more rows."
)


def _notes(call) -> list[str]:
    """The ``SmoothingIdentificationWarning`` messages ``call()`` raises, in order.

    Each must name this file, where the user's call is, never a line inside superglm.
    """
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    found = [w for w in caught if w.category is SmoothingIdentificationWarning]
    assert all(w.filename == __file__ for w in found), [(w.filename, w.lineno) for w in found]
    return [str(w.message) for w in found]


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_a_fit_warns_from_as_many_coefficients_as_observations(discrete):
    """82 coefficients on 82 Gaussian rows warn once, on both routes, and record the counts
    in ``diagnostics()`` and the REML profile; on 83 rows the fit is silent and records
    nothing. The warning is a ``WeakIdentificationWarning``, so filters on that class
    reach it. Mutations: the comparison moved by one either way.
    """
    assert issubclass(SmoothingIdentificationWarning, WeakIdentificationWarning)
    X, y = _rows(1008, 82)
    model = _model(discrete=discrete)
    assert _notes(lambda: model.fit_reml(X, y)) == [_NOTE.format(n=82)]
    recorded = {"coefficients": 82, "observations": 82.0, "note": _NOTE.format(n=82)}
    assert model.diagnostics()["_model"]["smoothing_identification"] == recorded
    assert model._reml_profile["reml_smoothing_identification"] == recorded

    X, y = _rows(1008, 83)
    model = _model(discrete=discrete)
    assert _notes(lambda: model.fit_reml(X, y)) == []
    assert "smoothing_identification" not in model.diagnostics()["_model"]
    assert "reml_smoothing_identification" not in model._reml_profile


def test_a_known_scale_fit_warns_and_a_fit_with_fixed_smoothing_does_not():
    """The warning is about the data and the smoothing search, whatever the family: a
    Poisson fit (scale known) on 50 rows warns. With every smoothing parameter fixed
    nothing is searched, and the same fit is silent. Mutations: the plateau's scale
    condition required; the estimated-component condition dropped.
    """
    X, y = _rows(1008, 50)
    counts = np.random.default_rng(1).poisson(np.exp(0.3 * y)).astype(float)
    assert _notes(lambda: _model("poisson").fit_reml(X, counts)) == [_NOTE.format(n=50)]
    assert _notes(lambda: _held_model("poisson", 9, 1.0).fit_reml(X, counts)) == []


def test_the_count_is_of_likelihood_units_not_rows():
    """100 rows of which 40 carry prior weight are 40 observations, and warn; 50 rows with
    frequency weights of 3 are 150 observations, and are silent. Mutation: counting rows.
    """
    X, y = _rows(1008, 100)
    weight = np.ones(100)
    weight[:60] = 0.0
    model = _model(discrete=True)
    assert _notes(lambda: model.fit_reml(X, y, sample_weight=weight)) == [_NOTE.format(n=40)]

    X, y = _rows(1008, 50)
    model = _model(weight_semantics="frequency")
    assert _notes(lambda: model.fit_reml(X, y, sample_weight=np.full(50, 3.0))) == []


def test_a_power_search_warns_once_for_the_fit_it_returns():
    """``estimate_p``'s candidate fits are ranked and discarded (``_discarded_fit``); only
    the fit it returns warns. Mutation: warning on every finalized fit (eight warnings).
    """
    X, y = _tweedie_rows(1001)
    model = _model(Tweedie(1.5))
    call = lambda: model.estimate_p(X, y, fit_mode="reml", p_bounds=(1.35, 1.65), xatol=0.05)  # noqa: E731
    assert _notes(call) == [_NOTE.format(n=50)]


def test_cross_validation_warns_for_the_folds_it_returns_alone():
    """Each of three 33- or 34-row folds warns when ``cross_validate`` returns its
    estimator; folds it scores and drops (``_scored_only``) are silent. Mutation:
    warning on scored-only folds.
    """
    X, y = _rows(1008, 50)
    kept = _notes(
        lambda: cross_validate(
            _model(), X, y, cv=KFold(3), fit_mode="fit_reml", return_estimators=True
        )
    )
    assert kept == [_NOTE.format(n=33), _NOTE.format(n=33), _NOTE.format(n=34)]
    assert _notes(lambda: cross_validate(_model(), X, y, cv=KFold(3), fit_mode="fit_reml")) == []


def test_an_nb2_theta_alternation_warns_once(monkeypatch):
    """Automatic NB2 theta finalizes a REML fit at each theta and keeps the last; the
    warning is held with the weak-identification disclosure and made once, for the fit
    it publishes. Mutation: warning at each finalize.
    """
    from superglm.model import fit_ops

    finalized: list[int] = []
    finalize = fit_ops.finalize_reml_fit
    monkeypatch.setattr(
        fit_ops,
        "finalize_reml_fit",
        lambda *args, **kwargs: finalized.append(1) or finalize(*args, **kwargs),
    )
    X, y = _rows(1008, 50)
    counts = np.random.default_rng(2).poisson(np.exp(1.0 + 0.3 * y)).astype(float)
    model = _model(families.nb2(theta="auto"), discrete=True)
    assert _notes(lambda: model.fit_reml(X, counts)) == [_NOTE.format(n=50)]
    assert len(finalized) >= 2  # the alternation replaced a fit


def test_an_ncv_fit_warns_from_as_many_coefficients_as_observations():
    """``fit_ncv`` searches the smoothing too: 82 coefficients on 82 rows warn once and
    record the counts in ``diagnostics()``; on 83 rows the fit is silent and records
    nothing. Mutations: no NCV warning; no NCV diagnostics entry.
    """
    X, y = _rows(1008, 82)
    model = _model()
    assert _notes(lambda: model.fit_ncv(X, y)) == [_NOTE.format(n=82)]
    recorded = {"coefficients": 82, "observations": 82.0, "note": _NOTE.format(n=82)}
    assert model.diagnostics()["_model"]["smoothing_identification"] == recorded

    X, y = _rows(1008, 83)
    model = _model()
    assert _notes(lambda: model.fit_ncv(X, y)) == []
    assert "smoothing_identification" not in model.diagnostics()["_model"]


def test_ncv_cross_validation_warns_for_the_folds_it_returns_alone():
    """Each of three ``fit_ncv`` folds of 33 or 34 rows warns when ``cross_validate``
    returns its estimator, and is silent when it is scored and dropped (``_scored_only``).
    Mutation: warning on scored-only NCV folds.
    """
    X, y = _rows(1008, 50)
    kept = _notes(
        lambda: cross_validate(
            _model(), X, y, cv=KFold(3), fit_mode="fit_ncv", return_estimators=True
        )
    )
    assert kept == [_NOTE.format(n=33), _NOTE.format(n=33), _NOTE.format(n=34)]
    assert _notes(lambda: cross_validate(_model(), X, y, cv=KFold(3), fit_mode="fit_ncv")) == []


_LSS_NOTE = _NOTE.replace("82 coefficients", "27 coefficients")


def _lss_rows(n: int) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"a": rng.uniform(size=n), "b": rng.uniform(size=n)})
    return X, np.sin(6.0 * X["a"].to_numpy()) + rng.normal(scale=0.5, size=n)


def _lss(fixed: bool = False, **kwargs) -> SuperLSS:
    """27 coefficients: an intercept and two P-splines of ``k=10`` in the location, an
    intercept and one of ``k=8`` in the scale; ``fixed`` fixes every smoothing parameter."""
    policy = LambdaPolicy.fixed(1.0) if fixed else None
    family = GaussianLS()
    return SuperLSS(
        family,
        family.location(s("a", k=10, lambda_policy=policy), s("b", k=10, lambda_policy=policy)),
        family.scale(s("a", k=8, lambda_policy=policy)),
        **kwargs,
    )


def test_a_superlss_fit_warns_from_as_many_coefficients_as_observations():
    """``SuperLSS.fit_reml`` counts every distributional parameter's coefficients: 27 on 27
    rows warn once and ``diagnose()`` carries the finding with the counts; on 28 rows the
    fit is silent and has no finding; with every smoothing parameter fixed, 27 rows are
    silent. Mutations: the comparison moved by one either way; counting the location's
    coefficients alone; dropping the estimated-component condition; no finding.
    """
    X, y = _lss_rows(27)
    model = _lss()
    assert _notes(lambda: model.fit_reml(X, y)) == [_LSS_NOTE.format(n=27)]
    (finding,) = [f for f in model.diagnose().findings if f.code == "smoothing.identification"]
    assert finding.observed == _LSS_NOTE.format(n=27)
    assert {e.metric: e.value for e in finding.evidence} == {
        "coefficients": 27,
        "observations": 27,
    }

    X, y = _lss_rows(28)
    model = _lss()
    assert _notes(lambda: model.fit_reml(X, y)) == []
    assert all(f.code != "smoothing.identification" for f in model.diagnose().findings)

    X, y = _lss_rows(27)
    assert _notes(lambda: _lss(fixed=True).fit_reml(X, y)) == []


def test_a_superlss_fit_counts_likelihood_units_not_rows():
    """40 rows of which 27 carry prior weight are 27 observations, and warn; 20 rows with
    frequency weights of 2 are 40 observations, and are silent. Mutation: counting rows.
    """
    X, y = _lss_rows(40)
    weight = np.ones(40)
    weight[:13] = 0.0
    assert _notes(lambda: _lss().fit_reml(X, y, sample_weight=weight)) == [_LSS_NOTE.format(n=27)]
    X, y = _lss_rows(20)
    model = _lss(weight_semantics="frequency")
    assert _notes(lambda: model.fit_reml(X, y, sample_weight=np.full(20, 2.0))) == []


def test_superlss_cross_validation_warns_for_the_folds_it_returns_alone():
    """Three ``SuperLSS`` folds of 26 or 27 rows each warn when ``cross_validate`` returns
    its estimator, and are silent when scored and dropped (``_scored_only``). Mutation:
    warning on scored-only folds.
    """
    X, y = _lss_rows(40)
    kept = _notes(
        lambda: cross_validate(
            _lss(), X, y, cv=KFold(3), fit_mode="fit_reml", return_estimators=True
        )
    )
    assert kept == [_LSS_NOTE.format(n=26), _LSS_NOTE.format(n=27), _LSS_NOTE.format(n=27)]
    assert _notes(lambda: cross_validate(_lss(), X, y, cv=KFold(3), fit_mode="fit_reml")) == []


_ROUTES = [("fit_reml", False), ("fit_reml", True), ("fit_ncv", False)]


@pytest.mark.parametrize(("mode", "discrete"), _ROUTES, ids=["exact", "binned", "ncv"])
def test_a_fractional_frequency_total_is_compared_unrounded(mode, discrete):
    """Frequency weights need not be whole: 82 coefficients on 83 rows whose weights sum to
    82.5 are fewer than the observations, and silent; on 82 rows summing to 81.5 they are
    more, and warn with that total. Mutations: the ``N - 1`` slope test (warns at 82.5);
    rounding the total, or counting rows (silent or wrong count at 81.5).
    """
    for n, warned in [(83, []), (82, [_NOTE.format(n=81.5)])]:
        X, y = _rows(1008, n)
        weight = np.ones(n)
        weight[-1] = 0.5
        model = _model(discrete=discrete, weight_semantics="frequency")
        assert _notes(lambda: getattr(model, mode)(X, y, sample_weight=weight)) == warned
        assert ("smoothing_identification" in model.diagnostics()["_model"]) == bool(warned)


def test_an_ncv_fit_counts_likelihood_units_not_rows():
    """``fit_ncv`` on 100 rows of which 40 carry prior weight sees 40 observations, and
    warns with that count. Mutation: NCV counting the design's rows (100, silent).
    """
    X, y = _rows(1008, 100)
    weight = np.ones(100)
    weight[:60] = 0.0
    model = _model()
    assert _notes(lambda: model.fit_ncv(X, y, sample_weight=weight)) == [_NOTE.format(n=40)]
    assert model.diagnostics()["_model"]["smoothing_identification"]["observations"] == 40.0


def test_an_ncv_fit_that_chose_no_smoothing_is_silent():
    """With the coefficient solver capped at one iteration no trial has a finite
    criterion, so ``fit_ncv`` keeps its start and chooses no smoothing: 82 coefficients
    on 50 rows record and warn nothing about identifying it. Mutation: gating on the
    configured free components alone.
    """
    X, y = _rows(1008, 50)
    counts = np.random.default_rng(1).poisson(np.exp(0.3 * y)).astype(float)
    model = _model("poisson")
    assert _notes(lambda: model.fit_ncv(X, counts, max_pirls_iter=1)) == []
    assert model.ncv_diagnostics()["termination_reason"] == "no_finite_criterion"
    assert "smoothing_identification" not in model.diagnostics()["_model"]


def test_a_module_filter_on_the_users_code_reaches_the_warning():
    """The warning is attributed to the user's call, so an error filter on the caller's
    module raises it from ``fit_reml``. Mutation: a fixed ``stacklevel``, which names a
    line inside superglm.
    """
    X, y = _rows(1008, 82)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        warnings.filterwarnings(
            "error", category=SmoothingIdentificationWarning, module=f"^{__name__}$"
        )
        with pytest.raises(SmoothingIdentificationWarning):
            _model().fit_reml(X, y)


def test_the_editor_free_levels_comparison_is_silent():
    """Free levels refits an ordered factor's 12 levels free beside two splines: 26
    coefficients on 24 rows. That comparison is read for its curve and discarded
    (``_discarded_fit``); the fit in force, 19 coefficients, is silent and stays the
    model. Mutation: the comparison fit without the discard marker.
    """
    from superglm import OrderedCategorical
    from superglm.editor.free_levels import free_level_comparison
    from superglm.editor.session import EditorSession
    from superglm.features.spline import Spline

    X, y = _rows(1008, 24)
    bands = [f"b{i:02}" for i in range(12)]
    X["band"] = np.repeat(bands, 2)
    model = SuperGLM(
        family="gaussian",
        features={
            "band": OrderedCategorical(order=bands, basis=Spline(kind="ps", k=5)),
            "x0": Spline(kind="ps", k=8, select=True),
            "x1": Spline(kind="ps", k=8, select=True),
        },
    )
    assert _notes(lambda: model.fit_reml(X, y)) == []
    session = EditorSession.from_model(model, train_data=(X, y))
    payload: dict = {}
    assert _notes(lambda: payload.update(free_level_comparison(session, "band"))) == []
    assert payload and session.model is model


def test_a_superlss_warning_raised_as_an_error_keeps_the_refit_settings():
    """A fixed-smoothing ``fit``, then a ``fit_reml`` whose warning an error filter
    raises: the REML fit is installed, and the settings a refit replays name it, so
    the fit and its replay agree. Mutation: warning before the settings are stored.
    """
    X, y = _lss_rows(27)
    model = _lss()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fixed = {"location:a#wiggle": 1.0, "location:b#wiggle": 1.0, "scale:a#wiggle": 1.0}
        model.fit(X, y, lambdas=fixed)
        warnings.filterwarnings("error", category=SmoothingIdentificationWarning)
        with pytest.raises(SmoothingIdentificationWarning):
            model.fit_reml(X, y)
    assert model._require_fitted().fit_state.smoothing is not None
    assert model._fit_settings["method"] == "fit_reml"


def _yes_no_book(rows: int, levels: int, seed: int) -> tuple[pd.DataFrame, np.ndarray]:
    """Simulate ``levels`` groups of ``rows`` binary observations with log-odds -1 plus a N(0, 1) group effect (#1084)."""
    rng = np.random.default_rng(seed)
    level = np.repeat(np.arange(levels), rows)
    odds = np.exp(rng.normal(size=levels)[level] - 1.0)
    yes = rng.binomial(1, odds / (1.0 + odds)).astype(float)
    return pd.DataFrame({"g": level.astype(str)}), yes


def _thin(model) -> dict[str, dict[str, float]]:
    record = model.diagnostics()["_model"].get("smoothing_identification", {})
    return record.get("random_effects", {})


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_a_random_effect_of_few_yes_no_rows_a_level_is_told(discrete):
    """Verify that a thin binary random effect warns with an accurate bias estimate and dense levels stay silent.

    With 400 levels of 3 binary rows (true SD 1.0), REML understates the SD against numerical
    integration (0.69 exact, 0.62 binned vs 0.84 grid) and must report ``missing_share`` within
    0.08; 100 levels of 30 rows must stay silent. Mutations: dropping the check, variance or credibilities.
    """
    X, y = _yes_no_book(3, 400, 0)
    model = SuperGLM("binomial", terms=[re("g")], discrete=discrete)
    (note,) = _notes(lambda: model.fit_reml(X, y))
    assert note == model.diagnostics()["_model"]["smoothing_identification"]["note"]
    yes, count = np.unique(np.bincount(X["g"].astype(int), weights=y), return_counts=True)
    z = np.linspace(-8.0, 8.0, 321)[:, None]

    def value(log_sd: float) -> float:
        eta = np.linspace(-3.0, 1.0, 161)[:, None, None] + np.exp(log_sd) * z
        level = yes * eta - 3.0 * np.logaddexp(0.0, eta) - 0.5 * z**2
        total = np.log(np.exp(level).sum(axis=1)) @ count
        return -(total.max() + np.log(np.exp(total - total.max()).sum()))

    exact = float(np.exp(minimize_scalar(value, bounds=(-2.0, 2.0), method="bounded").x))
    told = _thin(model)["g"]
    assert told["standard_deviation"] == model.random_effects("g").standard_deviation
    assert told["rows_per_level"] == 3.0
    assert 1.0 - told["standard_deviation"] / exact > 0.15
    assert told["missing_share"] == pytest.approx(
        1.0 - told["standard_deviation"] / exact, abs=0.08
    )
    assert f"'g': 3 rows per level, standard deviation {told['standard_deviation']:.3g}" in note
    assert ("discrete=False" in note) == discrete

    X, y = _yes_no_book(30, 100, 0)
    assert _notes(lambda: model.fit_reml(X, y)) == []
    assert _thin(model) == {}


def test_nested_effects_are_judged_beside_each_other():
    """Verify that nested binary random effects stay silent when unbinned bias is small and warn when binned.

    For 400 districts of 2 clinics (5 binary rows each), joint integration puts the exact shortfall
    at 8% and 4% (silent) and the binned shortfall at 35% and 31% (both flagged). Mutations:
    inverse-Hessian credibilities (false alarm on exact) or one shared formula for both routes.
    """
    rng = np.random.default_rng(218)
    clinic = np.repeat(np.arange(800), 5)
    eta = -0.5 + 2.0 * rng.normal(size=800)[clinic] + 1.5 * rng.normal(size=400)[clinic // 2]
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-eta))).astype(float)
    X = pd.DataFrame({"g": clinic.astype(str), "h": (clinic // 2).astype(str)})
    terms = [re("g", nested_in="h"), re("h")]
    model = SuperGLM("binomial", terms=terms)
    assert _notes(lambda: model.fit_reml(X, y)) == []
    binned = SuperGLM("binomial", terms=terms, discrete=True)
    assert len(_notes(lambda: binned.fit_reml(X, y))) == 1
    assert {name: told["rows_per_level"] for name, told in _thin(binned).items()} == {
        "g": 5,
        "h": 10,
    }


def test_the_order_of_the_levels_and_absent_ones_do_not_matter():
    """Verify that the thin-level warning is invariant to declared level ordering and absent levels.

    Otherwise reordering ``levels=`` or keeping unused historical levels would change the reported
    rows per level or suppress the warning. Mutation: dividing by all declared levels.
    """
    X, y = _yes_no_book(3, 200, 1)
    model = SuperGLM("binomial", terms=[re("g")])
    (note,) = _notes(lambda: model.fit_reml(X, y))
    names = [name for k in reversed(range(200)) for name in (f"absent {k}", str(k))]
    other = SuperGLM("binomial", terms=[re("g", levels=names)])
    assert _notes(lambda: other.fit_reml(X, y)) == [note]
    assert _thin(other)["g"] == pytest.approx(_thin(model)["g"], rel=1e-3)


def test_the_check_of_thin_levels_leaves_the_fit_alone(monkeypatch):
    """Verify that the thin-level diagnostic leaves fitted smoothing parameters and predictions bit-identical."""
    from superglm.model import reml_finalize

    X, y = _yes_no_book(3, 200, 1)
    model, bare = (SuperGLM("binomial", terms=[re("g")]) for _ in range(2))
    assert len(_notes(lambda: model.fit_reml(X, y))) == 1
    monkeypatch.setattr(reml_finalize, "thin_level_record", lambda *a: None)
    assert _notes(lambda: bare.fit_reml(X, y)) == []
    assert model._reml_lambdas == bare._reml_lambdas
    np.testing.assert_array_equal(model.predict(X), bare.predict(X))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("held", [False, True], ids=["gaussian", "held lambda"])
def test_thin_levels_are_not_told_where_reml_approximates_nothing(held):
    """Pin silence on 3-row levels for Gaussian fits (exact REML) and binary random effects with fixed ``lambda``."""
    X, y = _yes_no_book(3, 200, 1)
    term = re("g", lambda_policy=LambdaPolicy.fixed(1.0)) if held else re("g")
    model = SuperGLM("binomial" if held else "gaussian", terms=[term])
    if not held:
        y = y + np.random.default_rng(3).normal(size=y.size)
    assert _notes(lambda: model.fit_reml(X, y)) == []
    assert _thin(model) == {}
