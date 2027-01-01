"""Separation detection: build-time cell scan and in-solver backstop.

Issues #340 (name separated interaction cells at build time, before any IRLS
iteration) and #341 (refuse, or at minimum loudly flag, instead of returning
finite garbage on a separated design).
"""

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    Numeric,
    SeparationError,
    SeparationWarning,
    Spline,
    SuperGLM,
)
from superglm.distributions import Tweedie

# ── Shared designs ───────────────────────────────────────────────


def _tweedie_response(rng, n, rate=0.4):
    npos = rng.poisson(rate, size=n)
    return np.where(npos > 0, rng.gamma(npos * 2.0 + 1e-12, 0.6), 0.0)


def separated_crossed_design(seed=42, n=1500):
    """Crossed categorical design with two cells forced to zero response."""
    rng = np.random.default_rng(seed)
    a = rng.choice([f"a{i}" for i in range(6)], size=n)
    b = rng.choice([f"b{i}" for i in range(5)], size=n)
    w = rng.uniform(0.3, 1.5, size=n)
    y = _tweedie_response(rng, n)
    sep_mask = ((a == "a3") & (b == "b2")) | ((a == "a4") & (b == "b4"))
    assert sep_mask.sum() > 50, "separated cells must carry real exposure"
    y = np.where(sep_mask, 0.0, y)
    # Keep every other occupied cell anchored by at least one positive claim.
    df = pd.DataFrame({"a": a, "b": b})
    cell_max = pd.Series(y).groupby([df["a"], df["b"]]).transform("max").to_numpy()
    thin = (~sep_mask) & (cell_max == 0.0)
    y = np.where(thin, 0.7, y)
    return df, y, w, sep_mask


def crossed_model(**kwargs):
    defaults = dict(
        family=Tweedie(p=1.5),
        features={"a": Categorical(), "b": Categorical()},
        interactions=[("a", "b")],
        max_iter=60,
    )
    defaults.update(kwargs)
    return SuperGLM(**defaults)


def fit_catching(model, df, y, w):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(df, y, sample_weight=w)
    return [c for c in caught if issubclass(c.category, SeparationWarning)]


# ── #340: build-time detection ───────────────────────────────────


def test_build_warning_names_separated_cells():
    df, y, w, _ = separated_crossed_design()
    model = crossed_model()
    sep = fit_catching(model, df, y, w)
    assert len(sep) == 1
    message = str(sep[0].message)
    assert "'a:b'" in message
    assert "cell 'a3' x 'b2'" in message
    assert "cell 'a4' x 'b4'" in message
    # The remedy is stated, per the issue.
    assert "drop the interaction" in message
    assert "Constraint.fit.cap(...).with_interactions" in message


def test_build_warning_fires_before_any_irls_iteration():
    df, y, w, _ = separated_crossed_design()
    model = crossed_model(separation="error")
    with pytest.raises(SeparationError, match=r"cell 'a3' x 'b2'"):
        model.fit(df, y, sample_weight=w)
    # Refusal happened at build: no solver result was produced.
    assert model._result is None


def test_discrete_path_detects_the_same_cells():
    df, y, w, _ = separated_crossed_design()
    rng = np.random.default_rng(3)
    df = df.assign(x=rng.uniform(0.0, 1.0, size=len(df)))
    model = SuperGLM(
        family=Tweedie(p=1.5),
        features={"a": Categorical(), "b": Categorical(), "x": Spline(n_knots=6)},
        interactions=[("a", "b")],
        discrete=True,
        max_iter=60,
    )
    sep = fit_catching(model, df, y, w)
    assert len(sep) == 1
    assert "cell 'a3' x 'b2'" in str(sep[0].message)
    with pytest.raises(SeparationError):
        SuperGLM(
            family=Tweedie(p=1.5),
            features={"a": Categorical(), "b": Categorical(), "x": Spline(n_knots=6)},
            interactions=[("a", "b")],
            discrete=True,
            separation="error",
        ).fit(df, y, sample_weight=w)


def test_thin_cells_with_any_positive_response_do_not_fire():
    """Separation means zero positive response, not 'few rows'."""
    rng = np.random.default_rng(11)
    n = 1000
    a = rng.choice([f"a{i}" for i in range(6)], size=n)
    b = rng.choice([f"b{i}" for i in range(5)], size=n)
    w = rng.uniform(0.3, 1.5, size=n)
    y = _tweedie_response(rng, n)
    df = pd.DataFrame({"a": a, "b": b})
    # Give EVERY occupied cell at least one positive claim, however thin.
    first_row_of_cell = ~df.duplicated(subset=["a", "b"])
    y = np.where(first_row_of_cell & (y == 0.0), 0.05, y)
    model = crossed_model()
    sep = fit_catching(model, df, y, w)
    assert sep == []


def test_main_effect_level_detected():
    rng = np.random.default_rng(5)
    n = 600
    c = rng.choice([f"c{i}" for i in range(8)], size=n)
    w = np.ones(n)
    y = _tweedie_response(rng, n)
    y = np.where(c == "c6", 0.0, np.where(y == 0.0, 0.4, y))
    df = pd.DataFrame({"c": c})
    model = SuperGLM(family=Tweedie(p=1.5), features={"c": Categorical()}, max_iter=60)
    sep = fit_catching(model, df, y, w)
    assert len(sep) == 1
    message = str(sep[0].message)
    assert "'c'" in message
    assert "'c6'" in message


@pytest.mark.pins_behaviour
def test_predict_names_a_separated_categorical_level_it_meets():
    """``predict`` names a main-effect level that had only zero responses at fit (sz_explosion round 2).

    The fit warns at build; the level has no finite effect, and its
    predictions sit near zero wherever the walk stopped.  ``predict`` said
    nothing.  It now names the level when its rows reach it, at the caller's
    line, and stays silent on rows of other levels.  The caller's line is a
    control: master's fixed stack level already found it, and it pins that for
    the deeper prediction path that reads the raw predictor (``warn_caller``).
    Mutation: no record of the level; then the fixed stack level, one frame
    too deep on that path.
    """
    rng = np.random.default_rng(5)
    n = 600
    c = rng.choice([f"c{i}" for i in range(8)], size=n)
    w = np.ones(n)
    y = _tweedie_response(rng, n)
    y = np.where(c == "c6", 0.0, np.where(y == 0.0, 0.4, y))
    model = SuperGLM(family=Tweedie(p=1.5), features={"c": Categorical()}, max_iter=60)
    fit_catching(model, pd.DataFrame({"c": c}), y, w)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(pd.DataFrame({"c": ["c6", "c1"]}))
    named = [x for x in caught if "no finite estimate" in str(x.message)]
    assert len(named) == 1 and "'c' levels c6" in str(named[0].message)
    assert named[0].filename == __file__
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(pd.DataFrame({"c": ["c1", "c2"]}))
    assert not [x for x in caught if "no finite estimate" in str(x.message)]


def test_predict_names_a_separated_grouped_level_by_its_members():
    """``predict`` names a collapsed level that separates when a member's raw value meets it (PR 508 round 1).

    ``Categorical(grouping=...)`` is the remedy the guide recommends for
    sparse levels, and the separation scan records the COLLAPSED label
    ("c67"), while ``predict`` reads the frame's raw values ("c6", "c7").  The
    check compared the two directly, so no row ever matched a group.  It now
    resolves the column as ``score`` does: raw to collapsed to fitted.
    Mutation: the raw values matched against the recorded labels.
    """
    from superglm import collapse_levels

    rng = np.random.default_rng(5)
    n = 600
    c = rng.choice([f"c{i}" for i in range(8)], size=n)
    y = _tweedie_response(rng, n)
    y = np.where(np.isin(c, ["c6", "c7"]), 0.0, np.where(y == 0.0, 0.4, y))
    grouping = collapse_levels(sorted(set(c)), groups={"c67": ["c6", "c7"]})
    model = SuperGLM(
        family=Tweedie(p=1.5), features={"c": Categorical(grouping=grouping)}, max_iter=60
    )
    fit_catching(model, pd.DataFrame({"c": c}), y, np.ones(n))
    assert model._specs["c"]._separated_levels_at_fit == ("c67",)
    for member in ("c6", "c7"):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.predict(pd.DataFrame({"c": [member, "c1"]}))
        named = [x for x in caught if "no finite estimate" in str(x.message)]
        assert len(named) == 1 and "'c' levels c67" in str(named[0].message)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(pd.DataFrame({"c": ["c1", "c2"]}))
    assert not [x for x in caught if "no finite estimate" in str(x.message)]


@pytest.mark.pins_behaviour
def test_detecting_separated_varying_coefficient_levels_solves_no_span_program(monkeypatch):
    """Control: pins that a single per-level slope is decided by direct value comparison without invoking a linear program."""
    solved = "a linear program was solved"
    monkeypatch.setattr("scipy.optimize.linprog", lambda *args, **options: pytest.fail(solved))
    rng = np.random.default_rng(2)
    m = 300
    g = np.concatenate([rng.choice(["a", "c"], 1500), np.full(m, "b")])
    x = np.concatenate([rng.uniform(size=1500), np.linspace(0.0, 1.0, m)])
    y = np.concatenate([rng.poisson(0.5, 1500).astype(float), np.zeros(m)])
    y[:1500][g[:1500] == "c"] += 1.0
    model = SuperGLM(
        family="poisson",
        features={"x": Numeric(), "g": Categorical(base="a")},
        interactions=[("x", "g")],
        selection_penalty=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(pd.DataFrame({"x": x, "g": g}), y)
    assert set(model._interaction_specs["x:g"]._separated_ranges) == {"b"}


def test_gaussian_identity_never_fires():
    df, y, w, _ = separated_crossed_design()
    model = SuperGLM(
        family="gaussian",
        features={"a": Categorical(), "b": Categorical()},
        interactions=[("a", "b")],
        max_iter=60,
    )
    sep = fit_catching(model, df, y, w)
    assert sep == []


def test_selection_penalty_exempts_bounded_terms():
    df, y, w, _ = separated_crossed_design()
    model = crossed_model(selection_penalty=0.5)
    sep = fit_catching(model, df, y, w)
    assert sep == []


def test_ignore_mode_is_silent_and_fits():
    df, y, w, sep_mask = separated_crossed_design()
    model = crossed_model(separation="ignore")
    sep = fit_catching(model, df, y, w)
    assert sep == []
    # The unchecked fit still returns the collapsed predictions -- the
    # opt-out reproduces the old behaviour bit for bit.
    pred = model.predict(df)
    assert pred[sep_mask].max() < 1e-6


def test_invalid_mode_rejected_at_construction():
    with pytest.raises(ValueError, match="separation"):
        SuperGLM(separation="strict")


def test_clone_preserves_separation_mode():
    model = crossed_model(separation="error")
    clone = model.clone_unfitted()
    assert clone._separation == "error"


def test_an_unpenalised_refit_keeps_the_models_separation_mode():
    """``refit_unpenalised`` lifts the selection penalty that exempted a separated level.

    Under ``"error"`` the refit refuses the level, as a fit without the
    penalty does; under ``"warn"`` it names it and fits. The refit's model
    used to fall back to ``"warn"`` whatever the model declared.
    """
    rng = np.random.default_rng(4)
    n = 600
    df = pd.DataFrame(
        {"c": rng.choice(list("ABCZ"), n, p=[0.4, 0.3, 0.28, 0.02]), "x": rng.normal(size=n)}
    )
    y = rng.poisson(np.exp(0.3 + 0.2 * df["x"].to_numpy())).astype(np.float64)
    y[(df["c"] == "Z").to_numpy()] = 0.0

    def fitted(separation):
        return SuperGLM(
            family="poisson",
            selection_penalty=2.0,
            separation=separation,
            features={"c": Categorical(base="A"), "x": Numeric()},
        ).fit(df, y)

    strict = fitted("error")
    with pytest.raises(SeparationError, match="'Z'"):
        strict.refit_unpenalised(df, y)
    lenient = fitted("warn")
    with pytest.warns(SeparationWarning, match="'Z'"):
        lenient.refit_unpenalised(df, y)


# ── #341: runtime backstop for separation the build scan cannot see ──


def separated_numeric_design(seed=7, n=1000, share=0.25):
    """Return a design where ``z >= 1`` has claims only in region B (which only has ``z == 1``).

    Both regions have claims, and ``z`` has more values than the build scan reads as a factor's
    beside a level, so it does not catch the joint number-plus-level separation, letting the
    runtime backstop fire.
    """
    rng = np.random.default_rng(seed)
    z = (rng.uniform(size=n) < share).astype(float)
    y = np.where(z == 1.0, 0.0, _tweedie_response(rng, n, rate=0.5))
    z *= 1.0 + 0.01 * (np.arange(n) % 3)
    n_b = max(120, n // 10)
    region_b = _tweedie_response(rng, n_b, rate=0.5)
    df = pd.DataFrame({"z": np.r_[z, np.ones(n_b)], "r": np.repeat(["A", "B"], [n, n_b])})
    return df, np.r_[y, region_b], np.ones(n + n_b)


@pytest.mark.pins_behaviour
def test_runtime_backstop_warns_on_pinned_predictor():
    """Control: pins that separation missed by the build scan is still caught by the runtime backstop."""
    df, y, w = separated_numeric_design()
    with warnings.catch_warnings():
        # convergence='coefficients' carries its own experimental warning.
        warnings.simplefilter("ignore", UserWarning)
        model = SuperGLM(
            family=Tweedie(p=1.5),
            features={"z": Numeric(), "r": Categorical(base="A")},
            max_iter=150,
            convergence="coefficients",
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(df, y, sample_weight=w)
    sep = [c for c in caught if issubclass(c.category, SeparationWarning)]
    assert len(sep) == 1
    message = str(sep[0].message)
    assert "signature of separation" in message
    assert "'z'" in message  # the drifting group is named


@pytest.mark.parametrize("share", [0.25, 0.6])
def test_runtime_backstop_names_the_group_that_moves_the_stopped_rows(monkeypatch, share):
    """A coefficient's size is no guide across groups; what it moves on the stopped rows is.

    ``x`` is a real effect on a column of scale 1e-3, so its coefficient
    (about 260) dwarfs the separated ``z`` (pinned near -80).  Naming the
    largest coefficient named ``x``; the rows the guard stopped are moved by
    ``z``.  On the freMTPL2 guide model the same rule named a tensor term for
    a brand's spline-by-factor curve.  At ``share=0.6`` the stopped rows are
    most of the rows, so a median over every row sits on them and ``z``
    moved nothing from it; the move is measured from the rows that did not
    stop. The numeric build scan is switched off here so the runtime backstop runs.
    """
    from superglm.diagnostics import separation

    monkeypatch.setattr(separation, "separated_slopes", lambda *args, **options: [])
    raw = separated_numeric_design(share=share)
    n_a = len(raw[0]) // 2
    df, y, w = (part[:n_a] for part in raw)  # Region A rows.
    rng = np.random.default_rng(11)
    df = df.assign(x=rng.normal(size=len(df)) * 1e-3)
    y = y * np.exp(300.0 * df["x"].to_numpy())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = SuperGLM(
            family=Tweedie(p=1.5),
            features={"z": Numeric(), "x": Numeric()},
            max_iter=150,
            convergence="coefficients",
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(df, y, sample_weight=w)
    beta = dict(zip(["z", "x"], model.result.beta, strict=True))
    assert abs(beta["x"]) > abs(beta["z"]) + 2.0, (
        "fixture must make the bystander's coefficient larger"
    )
    message = next(str(c.message) for c in caught if issubclass(c.category, SeparationWarning))
    assert "overflow guard" in message, "the regression needs the pinned branch"
    assert "group(s): ['z']" in message


@pytest.mark.pins_behaviour
def test_runtime_backstop_measures_a_group_from_its_bulk_not_from_zero():
    """A covariate far from zero carries a large constant the intercept cancels.

    ``year`` sits near 2015 with a coefficient of 0.1, so its raw contribution
    is about 212 on every row, beyond the separated ``z`` (pinned near -80).
    What it moves the stopped rows away from the bulk is under 1.
    """
    df, y, w = separated_numeric_design()
    year = 2015.0 + np.random.default_rng(11).integers(-5, 6, size=len(df)).astype(float)
    df = df.assign(year=year)
    y = y * np.exp(0.1 * (year - 2015.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = SuperGLM(
            family=Tweedie(p=1.5),
            features={"z": Numeric(), "year": Numeric(), "r": Categorical(base="A")},
            max_iter=150,
            convergence="coefficients",
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(df, y, sample_weight=w)
    beta = dict(zip(["z", "year", "r"], model.result.beta, strict=True))
    assert abs(beta["year"]) * 2010 > abs(beta["z"]), "fixture must make the raw offset larger"
    message = next(str(c.message) for c in caught if issubclass(c.category, SeparationWarning))
    assert "group(s): ['z']" in message


@pytest.mark.pins_behaviour
def test_runtime_backstop_reports_the_expected_curvature_ratio():
    """Tweedie/log rows are observed-Newton; the gate compares the Fisher ratio.

    The iteration log keeps the observed weights, which are the Fisher weights
    times (2 - p) + (p - 1) y / mu, so their ratio is not the one the warning reports.
    """
    df, y, w = separated_numeric_design()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = SuperGLM(
            family=Tweedie(p=1.5),
            features={"z": Numeric(), "r": Categorical(base="A")},
            max_iter=150,
            convergence="coefficients",
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(df, y, sample_weight=w, record_diagnostics=True)
    message = next(str(c.message) for c in caught if issubclass(c.category, SeparationWarning))
    observed = model.result.iteration_log[-1].w_ratio
    # The negative check reads the ratio the message reports, in this format.
    assert re.search(r"ratio \d\.\de[+-]\d+", message)
    assert f"ratio {observed:.1e}" not in message


@pytest.mark.pins_behaviour
def test_runtime_backstop_error_mode_refuses():
    """Control: pins that runtime-detected separation raises ``SeparationError`` under ``separation='error'``."""
    df, y, w = separated_numeric_design()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        model = SuperGLM(
            family=Tweedie(p=1.5),
            features={"z": Numeric(), "r": Categorical(base="A")},
            max_iter=150,
            convergence="coefficients",
            separation="error",
        )
    with pytest.raises(SeparationError, match="signature of separation"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            model.fit(df, y, sample_weight=w)


def test_runtime_backstop_silent_on_healthy_fit():
    rng = np.random.default_rng(13)
    n = 500
    z = rng.uniform(0.0, 1.0, size=n)
    mu = np.exp(0.2 + 0.5 * z)
    npos = rng.poisson(mu * 0.5)
    y = np.where(npos > 0, rng.gamma(npos * 2.0 + 1e-12, 0.6), 0.0)
    df = pd.DataFrame({"z": z})
    model = SuperGLM(family=Tweedie(p=1.5), features={"z": Numeric()}, max_iter=100)
    sep = fit_catching(model, df, y, np.ones(n))
    assert sep == []


def test_runtime_backstop_is_silent_when_the_budget_ends_mid_descent(monkeypatch):
    """Exhausting a budget is not evidence of separation on its own.

    The gate reads the LAST iteration's deviance movement.  That value has to
    be captured inside the loop, before ``dev_prev`` advances: read afterwards
    it is identically zero whenever the loop exhausts ``max_iter``, which makes
    the stagnation clause vacuously true and brands every extreme-weight fit
    that merely ran out of budget -- slow convergence, not separation.

    The weight threshold is lowered so the gate is reachable at all; the point
    under test is the stagnation clause, not the threshold.
    """
    import superglm.diagnostics.separation as separation_module

    monkeypatch.setattr(separation_module, "EXTREME_WEIGHT_RATIO", 1.0)

    rng = np.random.default_rng(0)
    n = 4000
    x = rng.normal(0.0, 4.0, n)
    mu = np.exp(1.0 + 2.5 * x)
    y = np.where(rng.random(n) < 0.3, rng.gamma(2.0, np.clip(mu, 1e-8, 1e8) / 2.0), 0.0)

    # The intercept-only start ignores the offset, so every row starts 30 log
    # units below its mode. A full-Newton Tweedie/log working response rises
    # less than 1/(p - 1) = 2 above eta, so the climb takes about twenty
    # bounded steps and a budget at the gate's own floor of ten ends in it.
    offset = np.full(n, -30.0)
    max_iter = 10
    model = SuperGLM(
        family=Tweedie(p=1.5),
        link="log",
        features={"x": Numeric()},
        max_iter=max_iter,
        tol=1e-14,
        separation="warn",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(pd.DataFrame({"x": x}), y, offset=offset, record_diagnostics=True)

    # Non-vacuity: every other input of the exhausted-and-stagnant clause
    # holds, so the deviance movement alone decides it.
    log = model.result.iteration_log
    assert len(log) == max_iter
    assert log[-1].termination_reason == "max_iter"
    assert log[-1].w_ratio > separation_module.EXTREME_WEIGHT_RATIO
    movement = abs(log[-1].deviance - log[-2].deviance) / (abs(log[-2].deviance) + 1)
    assert movement > separation_module.STAGNANT_DEVIANCE_DELTA

    exhaustion = [
        str(w.message)
        for w in caught
        if issubclass(w.category, separation_module.SeparationWarning)
        and "budget" in str(w.message)
    ]
    assert exhaustion == [], f"budget exhaustion alone must not read as separation: {exhaustion}"


def test_the_runtime_gate_reads_expected_curvature_under_observed_newton_rows():
    """Tweedie/log observed rows are Fisher rows times (2 - p) + (p - 1) y / mu.

    At equal means a response 1e13 times its mean spreads the observed weights
    past the 1e12 bar while the expected curvature, which the bar was set on,
    stays flat.
    """
    from superglm.links import LogLink
    from superglm.solvers.irls_direct import _separation_weight_ratio

    mu, eta, weights = np.ones(3), np.zeros(3), np.ones(3)
    common = {"family": Tweedie(p=1.5), "link": LogLink(), "mu": mu, "eta": eta}
    assert _separation_weight_ratio("observed", 1e13, weights=weights, **common) == 1.0
    assert _separation_weight_ratio("fisher", 1e13, weights=weights, **common) == 1e13


@pytest.mark.parametrize("route", ["plain", "selection", "exact", "binned"])
def test_rows_an_offset_makes_certain_are_not_separation_on_a_logit_fit(route):
    """Large offsets that push logit rows into the tails do not trigger separation refusal.

    Twenty rows sit at offset +40 and twenty at -40, each group with one row opposing its
    outcome, so every coefficient is finite.  Without settling (the REML routes), the agreeing
    tail rows' likelihood working weights drop to about ``4e-18``, pushing the ratio of largest
    to smallest weight past the ``1e12`` bar; the separation check reads the guarded rows'
    ratio instead, so all four solver routes converge under ``separation="error"``.  Mutation:
    measure ``w_ratio`` on ``working_rows`` in ``_IRLSDirectFit._working`` (the REML routes
    then refuse).
    """
    rng = np.random.default_rng(3)
    x, offset = rng.uniform(-1.0, 1.0, 600), np.zeros(600)
    y = (rng.uniform(size=600) < 1.0 / (1.0 + np.exp(-1.2 * x))).astype(float)
    offset[:20], offset[20:40] = 40.0, -40.0
    y[:20], y[20:40] = 1.0, 0.0
    y[0], y[20] = 0.0, 1.0
    frame, smooth = pd.DataFrame({"x": x}), route in ("exact", "binned")
    model = SuperGLM(
        family="binomial",
        features={"x": Spline(k=6) if smooth else Numeric()},
        selection_penalty=0.02 if route == "selection" else 0.0,
        discrete=route == "binned",
        separation="error",
    )
    (model.fit_reml if smooth else model.fit)(frame, y, offset=offset)
    assert model.result.converged
    assert model.predict(frame, offset=offset).mean() == pytest.approx(y.mean(), abs=1e-4)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("x", "y", "weights", "convergence"),
    [
        ([-4.0, -1.0, 0.0, 0.0, 1.0, 4.0], [0, 0, 0, 1, 1, 1], [1, 1, 200, 200, 1, 1], "deviance"),
        ([0.0, 0.0, 1.0], [0, 1, 0], [500, 500, 1], "coefficients"),
    ],
    ids=["slope", "flag"],
)
def test_a_separated_logit_term_is_refused_where_its_rows_settle(x, y, weights, convergence):
    """Pins that a separated numeric logit term is still refused when its rows settle.

    In ``slope``, every row away from ``x = 0`` has a certain outcome while the two rows at
    ``x = 0`` (frequency 200 each) hold both outcomes, so the slope has no finite maximum.  In
    ``flag``, the single flagged row (``x = 1``) has no event.  The rows the drifting
    coefficient pushes past ``+-20`` settle: their raised working weight keeps the ratio of the
    fit's own weights under the ``1e12`` bar, so the separation check reads the guarded rows
    instead (ratios of about ``1.2e12`` and ``2.9e12``) and refuses both fits under
    ``separation="error"``.  Mutation: measure ``w_ratio`` on ``working_rows`` in
    ``_IRLSDirectFit._working``; both fits then end silently.

    Region B holds both outcomes at the last ``x``, so the number separates only jointly
    with the region (outside the build scan).
    """
    x, y, weights = np.r_[x, x[-1], x[-1]], np.r_[y, 0, 1], np.r_[weights, 200, 200]
    model = SuperGLM(
        family="binomial",
        features={"x": Numeric(), "r": Categorical(base="A")},
        selection_penalty=0.0,
        weight_semantics="frequency",
        separation="error",
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "convergence='coefficients' is experimental")
        with pytest.raises(SeparationError, match="overflow guard"):
            model.fit(
                pd.DataFrame({"x": x, "r": np.repeat(["A", "B"], [len(x) - 2, 2])}),
                np.asarray(y, dtype=float),
                sample_weight=np.asarray(weights, dtype=float),
                convergence=convergence,
            )


@pytest.mark.pins_behaviour
def test_heavy_rows_an_offset_makes_certain_are_not_separation_under_a_selection_penalty():
    """Pins that a selection-penalised logit fit with heavy offset-tail rows is not refused.

    Both outcomes sit at ``x = -1`` (frequency 100,000) and ``x = 1`` (frequency 1) with
    offsets of ``+-40`` that agree with them, and again at offset 0 (frequency 1), so by
    symmetry the slope and intercept are 0.  Because the heavy rows dominate the total prior
    weight, the light settled rows' share drops to about ``7.5e-14``, more than ``1e12`` times
    below the offset-0 rows' weight (``0.25``), which would trip the separation bar on the
    fit's own working weights.  The coordinate solver measures the ratio on the guarded rows
    instead (about ``5.9e9``), so the fit converges under ``separation="error"``.  Mutation:
    measure ``w_ratio`` on ``W`` in ``_fit_pirls_inner``; the fit is then refused.
    """
    x, y = np.repeat([-1.0, 1.0, -1.0, 1.0], 2), np.tile([0.0, 1.0], 4)
    weights = np.repeat([1e5, 1.0, 1.0, 1.0], 2)
    offset = np.r_[np.tile([-40.0, 40.0], 2), np.zeros(4)]
    model = SuperGLM(
        family="binomial",
        features={"x": Numeric()},
        selection_penalty=0.02,
        weight_semantics="frequency",
        separation="error",
    ).fit(pd.DataFrame({"x": x}), y, sample_weight=weights, offset=offset)
    assert model.result.converged
    assert abs(model.result.intercept) < 1e-6 and abs(model.result.beta[0]) < 1e-6


# ── The runtime warning describes the published fit (maths hunt F13) ──

#: The log link's overflow guard on the linear predictor (``links.stabilize_eta``).
LOG_GUARD = 80.0
U = np.finfo(np.float64).eps / 2


def runtime_claims(caught):
    return [
        str(c.message)
        for c in caught
        if issubclass(c.category, SeparationWarning) and "signature of separation" in str(c.message)
    ]


def forced_runtime_finding():
    """The backstop's message for a pinned walk, as ``runtime_finding`` formats it."""
    from superglm.diagnostics.separation import format_runtime_message

    return format_runtime_message(1e35, 5, ["x"], True)


def as_finding(message, groups=("x",)):
    """``message`` as ``runtime_finding`` returns it, naming ``groups``."""
    from superglm.diagnostics.separation import RuntimeFinding

    return None if message is None else RuntimeFinding(message, tuple(groups))


def force_runtime_finding(monkeypatch):
    """Every coefficient solve that runs the backstop records a finding, whatever its state.

    Both solvers read the one check (``separation.runtime_finding``), so this
    forces the event on every route without bending the data to reach it.
    """
    import superglm.diagnostics.separation as separation_module

    message = forced_runtime_finding()
    monkeypatch.setattr(separation_module, "runtime_finding", lambda *_a, **_k: as_finding(message))
    return message


def overdispersed_separated_curve(seed=0, n=700):
    """NB2 claim counts on exposure; level C of the spline-by-factor term has no claim past x 22."""
    rng = np.random.default_rng(seed)
    x = np.concatenate(
        [
            np.minimum(rng.geometric(0.15, size=n) - 1, 22),
            rng.uniform(23, 50, size=60).round(),
            rng.uniform(30, 45, size=12).round(),
        ]
    ).astype(float)
    f = np.concatenate(
        [rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2]), rng.choice(["A", "B"], 60)]
        + [["C"] * 12]
    )
    exposure = rng.uniform(0.3, 1.0, size=len(x))
    mean = exposure * np.exp(-1.0 + 0.03 * np.minimum(x, 22) + np.where(f == "B", 0.2, 0.0))
    counts = rng.poisson(mean * rng.gamma(1.0, 1.0, size=len(x))).astype(float)
    counts[n : n + 60] = np.maximum(counts[n : n + 60], 1.0)
    counts[-12:] = 0.0
    return pd.DataFrame({"x": x, "f": pd.Categorical(f)}), counts, np.log(exposure)


def test_a_search_solve_at_the_guard_does_not_warn_about_the_published_fit(monkeypatch):
    """The separation warning describes the fit returned, not a trial solve of its search.

    On the freMTPL2 NB2 witness (45,000 policies, ``theta="auto"``) the first
    REML candidate, at theta 8.65, stopped with seven rows pinned at the log
    link's guard and warned that those rows' predictions were unusable; the
    published fit, at theta 2.28, converged with their log means between
    -11.4 and -3.5, which an independent NB2 refit matched to 2e-8.  Here every
    solve of the smoothing search finds the backstop's signature (forced at the
    check, inside the solve), and the published refit is left to its own.  The
    theta calibration, the REML build and each theta/REML refit also built the
    design and named C's held curve, four notices on the witness.  Mutation
    checks: with the search's solves passing ``"warn"`` each of them warned;
    with the per-call scope removed the build named the curve more than once.
    """
    import superglm.diagnostics.separation as separation_module
    import superglm.reml.direct as reml_direct
    from superglm.distributions import NegativeBinomial

    X, counts, offset = overdispersed_separated_curve()
    real_finding, solve = separation_module.runtime_finding, reml_direct.fit_irls_direct
    message = forced_runtime_finding()
    in_trial, forced = [], []

    def finding(*args, **kwargs):
        if not in_trial:
            return real_finding(*args, **kwargs)
        forced.append(message)
        return as_finding(message)

    def trial(*args, **kwargs):
        in_trial.append(True)
        try:
            return solve(*args, **kwargs)
        finally:
            in_trial.pop()

    monkeypatch.setattr(separation_module, "runtime_finding", finding)
    monkeypatch.setattr(reml_direct, "fit_irls_direct", trial)
    model = SuperGLM(
        family=NegativeBinomial(theta="auto"),
        features={"x": Spline(n_knots=12), "f": Categorical()},
        interactions=[("x", "f")],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, counts, offset=offset)

    notices = [str(c.message) for c in caught if issubclass(c.category, SeparationWarning)]
    assert len(notices) == 1
    assert notices[0].startswith("Separation in a spline-by-factor term")
    # The event happened: the search's solves found the signature.
    assert len(forced) > 1
    # What the runtime warning would claim, read from predict: no row is there.
    log_mean = np.log(model.predict(X, offset=offset))
    assert np.all(np.abs(log_mean) < LOG_GUARD / 2)
    assert model.result.separation_message is None


def test_a_separated_fit_warns_once_however_many_solves_its_theta_search_ran(monkeypatch):
    """A fit whose own state is at the guard says so once, after its theta search.

    ``theta="auto"`` calibrates theta by refitting the mean at each trial theta.
    Every solve's backstop records a finding (forced at the check, each one
    naming its own solve), so the calibration's disposable findings and the
    published fit's are told apart: the one warning is the published fit's
    finding, the one its result carries. That the predictions then sit at the
    guard is the clamp's, checked on a forced predictor in
    ``test_every_route_decides_a_row_at_the_guard_as_fit_does``.
    Mutation check: with the calibration solves passing the model's mode, each
    warned (four warnings for one fit).
    """
    import superglm.diagnostics.separation as separation_module
    from superglm.diagnostics.separation import format_runtime_message
    from superglm.distributions import NegativeBinomial

    rng = np.random.default_rng(7)
    n = 600
    z = (rng.uniform(size=n) < 0.25).astype(float)
    x = rng.uniform(0.0, 1.0, n)
    mean = np.exp(0.3 + np.sin(3.0 * x) - 0.5 * z)
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
    frame = pd.DataFrame({"z": z, "x": x})
    findings: list[str] = []

    def finding(*_args, **_kwargs):
        findings.append(format_runtime_message(1e35, len(findings) + 1, ["z"], True))
        return as_finding(findings[-1], ("z",))

    monkeypatch.setattr(separation_module, "runtime_finding", finding)
    model = SuperGLM(
        family=NegativeBinomial(theta="auto"), features={"z": Numeric(), "x": Numeric()}
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(frame, y)

    assert len(set(findings)) > 1, "the theta search's calibration solves ran the backstop"
    assert model.result.separation_message in findings
    assert runtime_claims(caught) == [model.result.separation_message]


@pytest.mark.parametrize("penalty", [0.0, 0.2], ids=["direct", "selection"])
def test_gaussian_guard_warning_names_dominating_responses(monkeypatch, penalty):
    import superglm.diagnostics.separation as separation_module

    runtime_finding = separation_module.runtime_finding

    def pinned(*args, **kwargs):
        # Force the backstop's event without depending on floating-point rounding in the fit.
        eta = kwargs["eta"].copy()
        eta[0] += 1
        return runtime_finding(*args, **(kwargs | {"ratio": 1e35, "eta_unclipped": eta}))

    monkeypatch.setattr(separation_module, "runtime_finding", pinned)
    x = np.linspace(-1, 1, 100)
    frame = pd.DataFrame({"x": x})
    model = SuperGLM(
        family="gaussian", link="log", features={"x": Numeric()}, selection_penalty=penalty
    )
    with pytest.warns(SeparationWarning) as caught:
        model.fit(frame, np.exp(1 + 0.5 * x))

    (warning,) = caught
    message = str(warning.message)
    assert "overflow guard" in message and "['x']" in message
    assert "a few responses dominate the fit" in message
    assert "Gamma" in message and "Tweedie" in message and "capping the response" in message
    assert "separation" not in message and "response boundary" not in message


def poisson_curve(seed=3, n=500):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    y = rng.poisson(np.exp(0.3 + np.sin(3.0 * x))).astype(float)
    return pd.DataFrame({"x": x}), y


@pytest.mark.parametrize("route", ["fit_reml", "fit_path"])
@pytest.mark.parametrize("mode", ["warn", "ignore", "error"])
def test_a_fit_reads_the_models_separation_mode_for_what_it_returns(monkeypatch, route, mode):
    """``fit_reml`` and ``fit_path`` warn once, stay silent or refuse, as ``fit`` does.

    The backstop's finding is forced at the check both solvers read: on every
    solve of ``fit_reml``, which publishes its terminal refit's finding, and
    on the first point of the path.  ``fit_path`` returns every point, so
    each point carries its own finding, the fitted model's result (the last
    point) describes only its own state, and the call warns once, naming the
    points that have one.  Under ``"error"`` the refusal publishes nothing.
    Mutation checks: with the search's solves passing ``"warn"``,
    ``fit_reml`` warned once per solve under every mode; with the BCD solver
    recording no finding, or the path disclosing its last point's finding
    only, the path warned nothing; with the path's statement written onto the
    last point's result, that result carried the first point's finding.
    """
    import superglm.diagnostics.separation as separation_module

    frame, y = poisson_curve()
    message = forced_runtime_finding()
    solves = []

    def finding(*_args, **_kwargs):
        solves.append(1)
        return as_finding(message) if route == "fit_reml" or len(solves) == 1 else None

    monkeypatch.setattr(separation_module, "runtime_finding", finding)
    features = {"x": Spline(kind="cr", k=8)}
    if route == "fit_reml":
        model = SuperGLM(family="poisson", features=features, separation=mode)

        def fit():
            return model.fit_reml(frame, y)
    else:
        model = SuperGLM(
            family="poisson", features=features, selection_penalty=1e-3, separation=mode
        )

        def fit():
            return model.fit_path(frame, y, n_lambda=4)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if mode == "error":
            with pytest.raises(SeparationError, match="overflow guard"):
                fit()
        else:
            returned = fit()

    claims = runtime_claims(caught)
    if mode == "error":
        assert claims == []
        with pytest.raises(RuntimeError, match="Not fitted"):
            model.result
        return
    assert len(claims) == (1 if mode == "warn" else 0)
    if route == "fit_reml":
        assert model.result.separation_message == message
        return
    assert returned.separation_path == (message, None, None, None)
    first = f"{returned.lambda_seq[0]:.4g}"
    assert all(
        claim.startswith(f"fit_path: 1 of 4 path points (lambda {first}) ") for claim in claims
    )
    assert model.result.separation_message is None


@pytest.mark.parametrize("mode", ["warn", "error"])
def test_estimate_p_warns_for_its_published_refit_not_for_each_power_it_tried(monkeypatch, mode):
    """A power-search candidate is ranked and discarded, so its fit says nothing.

    Every candidate's fit and the refit at the selected power record the
    backstop's finding (forced); the refit is the fit the caller receives, and
    it warns once, or under ``"error"`` is what refuses.  Mutation checks:
    publishing a candidate's finding warned once per power the search
    evaluated; refusing a strict candidate as it finished refused the first
    power tried.
    """
    rng = np.random.default_rng(3)
    n = 250
    x = rng.uniform(0.0, 1.0, n)
    y = _tweedie_response(rng, n, rate=0.6) * np.exp(np.sin(3.0 * x))
    frame = pd.DataFrame({"x": x})
    force_runtime_finding(monkeypatch)
    model = SuperGLM(family=Tweedie(p=1.5), features={"x": Spline(kind="cr", k=8)}, separation=mode)
    search_kwargs = {
        "fit_mode": "reml",
        "search_fit_mode": "reml",
        "p_bounds": (1.3, 1.7),
        "xatol": 0.1,
    }
    if mode == "error":
        with pytest.raises(SeparationError) as refused:
            model.estimate_p(frame, y, **search_kwargs)
        assert "_refit_selected" in {entry.name for entry in refused.traceback}
        return
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.estimate_p(frame, y, **search_kwargs)

    assert len(result.evaluations) > 1
    assert len(runtime_claims(caught)) == 1


@pytest.mark.parametrize("route", ["fit", "fit_reml", "estimate_p", "estimate_theta"])
@pytest.mark.parametrize("mode", ["warn", "ignore", "error"])
def test_every_route_decides_a_row_at_the_guard_as_fit_does(route, mode):
    """Each route reads the backstop on the fit it returns, under the model's mode.

    One claim-free policy's offset sits 100 below the rest, so every solve,
    the published one included, holds that row's predictor at the log link's
    guard.  The backstop reads the guard as it stands, offset included, so it
    reports this row although no coefficient runs off (a known false call of
    the guard heuristic): each route warns once, stays silent or refuses, as
    ``fit`` does on the same data.  Mutation checks: with the smoothing
    search's solves passing ``"warn"``, ``fit_reml`` warned once per solve
    under every mode; with the REML publication refit recording nothing,
    ``fit_reml``, ``estimate_p`` and ``estimate_theta`` said nothing under
    ``"warn"`` and returned under ``"error"``.
    """
    from superglm.distributions import NegativeBinomial

    frame, y = poisson_curve()
    offset = np.zeros(len(y))
    offset[0], y[0] = -100.0, 0.0
    family = {"estimate_p": Tweedie(p=1.5), "estimate_theta": NegativeBinomial(theta=2.0)}
    model = SuperGLM(
        family=family.get(route, "poisson"),
        features={"x": Spline(kind="cr", k=8)},
        separation=mode,
    )
    fits = {
        "fit": lambda: model.fit(frame, y, offset=offset),
        "fit_reml": lambda: model.fit_reml(frame, y, offset=offset),
        "estimate_p": lambda: model.estimate_p(
            frame,
            y,
            offset=offset,
            fit_mode="reml",
            search_fit_mode="reml",
            p_bounds=(1.3, 1.7),
            xatol=0.1,
        ),
        "estimate_theta": lambda: model.estimate_theta(frame, y, offset=offset, fit_mode="reml"),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if mode == "error":
            with pytest.raises(SeparationError, match="overflow guard"):
                fits[route]()
        else:
            fits[route]()

    claims = runtime_claims(caught)
    if mode == "error":
        assert claims == []
        with pytest.raises(RuntimeError, match="Not fitted"):
            model.result
        return
    assert len(claims) == (1 if mode == "warn" else 0)
    log_mean = np.log(model.predict(frame, offset=offset))
    assert log_mean[0] == pytest.approx(-LOG_GUARD, abs=64 * U * LOG_GUARD)
    assert np.all(np.abs(log_mean[1:]) < LOG_GUARD / 2)


def test_an_independent_fit_inside_a_progress_callback_reports_its_own_findings():
    """Each public fit call names its design findings once; a search's candidates share its call.

    ``estimate_p`` runs one ``fit_reml`` per power it tries: the search names the
    level once.  A separate model fitted from its progress callback is
    a call of its own, and names its claim-free level as it does when fitted
    alone; so does each of two distributional fits there, whose build holds a
    level's curve over a range with no claim.  Mutation checks: a candidate
    opening its own scope named the level once per power; every nested call
    joining the enclosing scope left the callback's fit silent; a SuperLSS fit
    without a scope of its own left the second distributional fit silent.  A
    ``drop1`` there names the level once, as alone; with its comparison fits
    joining the enclosing call's scope instead of its own, it said nothing.
    """
    import superglm as sg
    from superglm import RandomEffect
    from superglm.features.interaction import SplineCategorical

    rng = np.random.default_rng(5)
    n = 440
    c = np.where(np.arange(n) < 25, "zero", "positive")
    count = rng.poisson(0.9, size=n)
    y = np.where(count > 0, rng.gamma(2 * count + 1e-12, 0.6), 0.0)
    y[c == "zero"] = 0.0
    frame = pd.DataFrame({"c": c, "r": rng.choice([f"R{i}" for i in range(12)], size=n)})
    frame["z"] = rng.normal(size=n)
    other = SuperGLM(family=Tweedie(p=1.5), features={"c": Categorical(), "z": Numeric()})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other.fit(frame[["c", "z"]], y)
    # Level C has no claim past x = 3; A and B have claims everywhere.
    level = np.tile(np.repeat(["A", "B", "C"], 9), 4)
    x = np.tile(np.arange(9.0), 12)
    curve_frame = pd.DataFrame({"x": x, "f": level})
    curve_y = np.where((level == "C") & (x > 3), 0.0, np.where(np.arange(108) // 27 == 1, 8.0, 1.0))

    def notices(caught, start):
        return [
            c
            for c in caught
            if issubclass(c.category, SeparationWarning) and str(c.message).startswith(start)
        ]

    def distributional_fit():
        family = sg.NegativeBinomialLS()
        mean = family.mean(
            sg.term("x", Spline(n_knots=4)),
            sg.cat("f"),
            sg.interaction(SplineCategorical("x", "f")),
        )
        model = sg.SuperLSS(family, mean, family.theta())
        lambdas = {"mean:x#wiggle": 1.0, "mean:x:f[B]#wiggle": 1.0, "mean:x:f[C]#wiggle": 1.0}
        model.fit(curve_frame, curve_y, max_inner_iter=2, lambdas=lambdas)

    inner = []

    def progress(phase, payload):
        if not inner:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                SuperGLM(family=Tweedie(p=1.5), features={"c": Categorical()}).fit(frame, y)
                distributional_fit()
                distributional_fit()
            inner.append(notices(caught, "1 categorical level has rows"))
            inner.append(notices(caught, "Separation in a spline-by-factor term"))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                other.drop1(frame[["c", "z"]], y)
            inner.append(notices(caught, "1 categorical level has rows"))

    model = SuperGLM(family=Tweedie(p=1.5), features={"c": Categorical(), "r": RandomEffect()})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = model.estimate_p(
            frame,
            y,
            fit_mode="reml",
            search_fit_mode="reml",
            p_bounds=(1.3, 1.7),
            xatol=0.1,
            progress_callback=progress,
        )

    assert len(result.evaluations) > 1
    assert [len(found) for found in inner] == [1, 2, 1]
    sep_all = [c for c in caught if issubclass(c.category, SeparationWarning)]
    sep_levels = notices(caught, "1 categorical level has rows")
    assert len(sep_all) == 1 and sep_all == sep_levels
    assert "dispersion" not in str(sep_all[0].message)


@pytest.mark.parametrize("solver", ["fit_irls_direct", "fit_pirls"])
@pytest.mark.parametrize("mode", [None, "warn", "error", "ignore", "record", "recrod"])
def test_the_exported_solvers_keep_their_separation_keyword(monkeypatch, solver, mode):
    """``fit_irls_direct`` and ``fit_pirls`` take ``separation=`` as they did, default ``"warn"``.

    Called directly on a state carrying the backstop's finding (forced), a
    solve warns by default and under ``"warn"``, refuses under ``"error"`` and
    is silent under ``"ignore"``; ``"record"``, which a model's own solves
    pass, leaves the finding on the result and says nothing.  Any other value
    is refused before the solve, so a misspelt mode cannot drop the warning.
    """
    import superglm.solvers as solvers
    from superglm import GroupLasso
    from superglm.distributions import Poisson
    from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
    from superglm.links import LogLink
    from superglm.types import GroupSlice

    message = force_runtime_finding(monkeypatch)
    x = np.tile([-1.0, 1.0], 40)[:, None]
    y = np.ones(len(x))
    arguments = {
        "X": DesignMatrix([DenseGroupMatrix(x)], n=len(x), p=1),
        "y": y,
        "weights": np.ones_like(y),
        "family": Poisson(),
        "link": LogLink(),
        "groups": [GroupSlice("x", 0, 1)],
        "weight_semantics": "frequency",
        **(
            {"lambda2": 0.0}
            if solver == "fit_irls_direct"
            else {"penalty": GroupLasso(lambda1=0.0)}
        ),
        **({} if mode is None else {"separation": mode}),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if mode == "recrod":
            with pytest.raises(ValueError, match="separation must be 'warn', 'error', 'ignore'"):
                getattr(solvers, solver)(**arguments)
            return
        if mode == "error":
            with pytest.raises(SeparationError, match="overflow guard"):
                getattr(solvers, solver)(**arguments)
            return
        result = getattr(solvers, solver)(**arguments)

    result = result[0] if isinstance(result, tuple) else result
    assert len(runtime_claims(caught)) == (1 if mode in (None, "warn") else 0)
    assert result.separation_message == (None if mode == "ignore" else message)


@pytest.mark.parametrize("dropped", [("x",), ("x", "z")])
@pytest.mark.parametrize("mode", ["warn", "ignore", "error"])
def test_drop1_names_the_feature_whose_comparison_fit_is_separated(monkeypatch, mode, dropped):
    """``drop1`` publishes its comparison fits' deviances, so it reports their findings once.

    The full model fits cleanly; then the backstop's finding is forced on the
    solves of the comparison fit without ``x``, or of both comparison fits.
    The call warns once, naming each comparison fit that carries it (one
    without ``x``, or one without ``x`` and one without ``z``, never one
    without both), stays silent under ``"ignore"`` and refuses under
    ``"error"``; the comparison fit itself, discarded, says nothing.  Mutation
    checks: with comparison fits publishing, the generic warning came without
    the feature's name; with ``drop1`` reading no finding, it said nothing
    under any mode.
    """
    import superglm.diagnostics.separation as separation_module

    rng = np.random.default_rng(0)
    n = 400
    frame = pd.DataFrame({"x": rng.normal(size=n), "z": rng.normal(size=n)})
    y = rng.poisson(np.exp(0.2 + 0.3 * frame["x"].to_numpy())).astype(float)
    model = SuperGLM(
        family="poisson", features={"x": Numeric(), "z": Numeric()}, separation=mode
    ).fit(frame, y)
    message = forced_runtime_finding()

    def finding(design, groups, *_args, **_kwargs):
        missing = {"x", "z"} - {group.name for group in groups}
        return as_finding(message) if missing & set(dropped) else None

    opening = (
        "drop1: the comparison fit without 'x' carries "
        if dropped == ("x",)
        else "drop1: the comparison fits without 'x' and without 'z' each carry "
    )
    monkeypatch.setattr(separation_module, "runtime_finding", finding)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if mode == "error":
            with pytest.raises(SeparationError) as refused:
                model.drop1(frame, y)
            assert str(refused.value).startswith(opening)
            return
        table = model.drop1(frame, y)

    claims = runtime_claims(caught)
    assert sorted(table["feature"]) == ["x", "z"]
    assert len(claims) == (1 if mode == "warn" else 0)
    assert all(claim.startswith(opening) for claim in claims)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("route", ["fit", "fit_reml", "fit_reml without smooth terms"])
def test_a_refused_fit_says_nothing_else_about_itself(monkeypatch, route):
    """Under ``"error"`` a separated fit is refused before any statement about it is made.

    Unforced: one claim-free row at offset -100 holds its predictor at the log
    link's guard.  A log-link binomial ``fit`` would also report that row at
    a probability of 0, and a ``fit_reml`` whose indicator ``z`` has one
    active, claim-free row beside region B's would name ``z`` weakly identified; both are
    refused with no warning, as ``fit`` was on master.  The unresolved-row
    report, which every route runs after its solve, is forced to speak, and
    is not reached either.  Mutation checks: with the refusal left to
    publication, ``fit`` gave a ``ConvergenceWarning``, ``fit_reml`` a
    ``WeakIdentificationWarning`` and a ``fit_reml`` with no smooth term the
    unresolved-row report about the fit they refused.
    """
    from superglm.distributions import Binomial
    from superglm.links import LogLink
    from superglm.model import fit_ops

    def unresolved_rows(model):
        warnings.warn("unresolved rows", UserWarning)

    monkeypatch.setattr(fit_ops, "_warn_unresolved_rows", unresolved_rows)
    if route != "fit_reml":
        rng = np.random.default_rng(4)
        n = 400
        x = rng.uniform(-2.0, 2.0, n)
        y = rng.binomial(1, np.clip(np.exp(-0.5 + 0.4 * x), 0.01, 0.99)).astype(float)
        y[np.argmax(x)] = 1.0
        frame = pd.DataFrame({"x": x})
        model = SuperGLM(
            family=Binomial(), link=LogLink(), features={"x": Numeric()}, separation="error"
        )
    else:
        rng = np.random.default_rng(3)
        n = 500
        x = rng.uniform(0.0, 1.0, n)
        z = np.zeros(n)
        z[1:80] = 1.0
        z[-2:] = 1e-9, 2e-9  # More values than the build scan reads as a factor's.
        y = rng.poisson(np.exp(0.3 + np.sin(3.0 * x))).astype(float)
        y[1] = 0.0
        region = np.where((np.arange(n) > 1) & (z == 1.0), "B", "A")
        frame = pd.DataFrame({"x": x, "z": z, "r": region})
        model = SuperGLM(
            family="poisson",
            features={"x": Spline(kind="cr", k=8), "z": Numeric(), "r": Categorical(base="A")},
            separation="error",
        )
    offset = np.zeros(n)
    offset[0], y[0] = -100.0, 0.0
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with pytest.raises(SeparationError, match="overflow guard"):
            getattr(model, route.split()[0])(frame, y, offset=offset)

    assert [c.category.__name__ for c in caught] == []


@pytest.mark.pins_behaviour
def test_strict_fit_reml_decides_on_the_theta_refit_it_returns(monkeypatch):
    """Pin that strict separation checks judge only the final published refit of an NB2 ``theta="auto"`` REML fit.

    The backstop's finding is forced on every refit except the last under a tightened joint
    tolerance that requires a refit. Under ``"error"``, the final fit is returned clean so
    superseded refits never fail the call. Mutation check: refusing each strict refit as it
    finished refused the first.
    """
    import superglm.diagnostics.separation as separation_module
    from superglm.distributions import NegativeBinomial
    from superglm.model import fit_ops

    rng = np.random.default_rng(3)
    n = 600
    x = rng.uniform(0.0, 1.0, n)
    mean = np.exp(0.3 + np.sin(3.0 * x))
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
    frame = pd.DataFrame({"x": x})
    real_finalize, real_finding = fit_ops.finalize_reml_fit, separation_module.runtime_finding
    message = forced_runtime_finding()
    refits, last = [], []

    def finalize(*args, **kwargs):
        refits.append(1)
        return real_finalize(*args, **kwargs)

    def finding(*args, **kwargs):
        if last and len(refits) < last[0]:
            return as_finding(message)
        return real_finding(*args, **kwargs)

    monkeypatch.setattr(fit_ops, "finalize_reml_fit", finalize)
    monkeypatch.setattr(separation_module, "runtime_finding", finding)
    # Tighten the joint tolerance so the alternation performs a refit from the REML-adjusted start.
    monkeypatch.setattr(fit_ops, "_NB_JOINT_RELATIVE_TOL", 1e-5)

    def fit():
        model = SuperGLM(
            family=NegativeBinomial(theta="auto"),
            features={"x": Spline(kind="cr", k=8)},
            separation="error",
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.fit_reml(frame, y)

    fit()
    assert len(refits) > 1
    last.append(len(refits))
    refits.clear()
    model = fit()

    assert len(refits) == last[0]
    assert model.result.separation_message is None


@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("mode", [None, "warn", "error", "ignore", "record", "recrod"])
def test_the_exported_reml_optimizers_disclose_the_state_they_return(monkeypatch, discrete, mode):
    """``optimize_direct_reml`` and ``optimize_discrete_reml_cached_w`` speak as the solvers do.

    Each is called directly, with the arguments a model's ``fit_reml`` passes
    it, on solves carrying the backstop's finding (forced).  It warns once by
    default and under ``"warn"``, refuses under ``"error"`` and says nothing
    under ``"ignore"`` and ``"record"`` (which the model passes, since its fit
    publishes the finding); a misspelt mode is refused first.  Mutation check:
    with the optimizer disclosing nothing, a direct call returned the finding
    silently.
    """
    from superglm.diagnostics.separation import _FIT_ANYWAY, SILENCED
    from superglm.model import reml_ops
    from superglm.reml import optimize_direct_reml, optimize_discrete_reml_cached_w

    frame, y = poisson_curve()
    message = force_runtime_finding(monkeypatch)
    calls = []

    def standalone(*args, **kwargs):
        assert kwargs.pop("separation") == "record"
        function = optimize_direct_reml
        if discrete:
            function = optimize_discrete_reml_cached_w
            args = args[:4] + args[5:]
            kwargs.pop("w_correction_order")
            kwargs.pop("presolve")
            kwargs.pop("stiffness")
        modes = {} if mode is None else {"separation": mode}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            try:
                result = function(*args, **kwargs, **modes)
            except (SeparationError, ValueError) as exc:
                result = exc
        calls.append((result, runtime_claims(caught)))
        if not isinstance(result, Exception):
            return result
        return function(*args, **kwargs, separation="record")

    monkeypatch.setattr(reml_ops, "optimize_direct_reml", standalone)
    model = SuperGLM(
        family="poisson",
        features={"x": Spline(kind="cr", k=8)},
        discrete=discrete,
        separation="ignore",
    )
    model.fit_reml(frame, y)

    [(result, claims)] = calls
    if mode == "recrod":
        assert isinstance(result, ValueError)
        assert "separation must be 'warn', 'error', 'ignore'" in str(result)
        return
    if mode == "error":
        assert isinstance(result, SeparationError)
        assert str(result) == message.replace(SILENCED, _FIT_ANYWAY)
        return
    assert claims == ([message] if mode in (None, "warn") else [])
    assert result.pirls_result.separation_message == message


def test_separation_error_takes_the_arguments_a_value_error_does():
    """``SeparationError`` keeps ``ValueError``'s positional arguments, and loads old pickles.

    ``levels`` is keyword-only.  An exception pickled before ``levels``
    existed (its class and positional arguments only) loads with ``levels``
    false.  Mutation check: with a single positional message, two arguments
    raised ``TypeError`` and the no-argument form held one empty argument.
    """
    import pickle

    assert SeparationError("x", "foo").args == ("x", "foo")
    assert SeparationError().args == ()
    assert SeparationError("level", levels=True).levels

    class Saved:
        def __reduce__(self):
            return SeparationError, ("x", "foo")

    loaded = pickle.loads(pickle.dumps(Saved()))
    assert type(loaded) is SeparationError
    assert (loaded.args, loaded.levels) == (("x", "foo"), False)
    again = pickle.loads(pickle.dumps(SeparationError("level", levels=True)))
    assert (again.args, again.levels) == (("level",), True)


def test_a_coefficient_revision_clears_the_solves_separation_finding(monkeypatch):
    """A revised state is not one a solve returned, so the backstop's statement about it goes.

    A numeric indicator whose rows have no claim is fitted with the finding
    forced.  The editor sets its slope to zero, so every revised prediction is
    the claim rows' mean, and the edited result (``coefficients_revised``)
    carries no finding, as it carries no convergence.  Mutation check: with the
    revision keeping the field, the edited model still said its predictions
    had collapsed.
    """
    from superglm.editor import EditorSession

    z = np.repeat([0.0, 1.0], 64)
    frame, y = pd.DataFrame({"z": z}), 1.0 - z
    message = force_runtime_finding(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        model = SuperGLM(family="poisson", features={"z": Numeric()}).fit(frame, y)
    assert model.result.separation_message == message
    session = EditorSession.from_model(model, terms=["z"], train_data=(frame, y))
    session.terms["z"].edited_log_effect = np.array([0.0])
    edited = session.to_model()

    assert edited.result.termination_reason == "coefficients_revised"
    np.testing.assert_allclose(edited.predict(frame), 1.0, rtol=1e-6)
    assert edited.result.separation_message is None
    assert model.result.separation_message == message


# ── The scan reads the build's level codes ───────────────────────


def _separated_level_column(seed=5, n=600):
    rng = np.random.default_rng(seed)
    c = rng.choice([f"c{i}" for i in range(8)], size=n)
    y = np.where(c == "c6", 0.0, rng.poisson(0.5, size=n).astype(float) + (c != "c6"))
    return c, y


def _build_separated_main_effect(spec, c, y):
    from superglm._frame import as_eager_frame
    from superglm.dm_builder import build_design_matrix

    specs = {"c": spec}
    return build_design_matrix(
        as_eager_frame(pd.DataFrame({"c": c})),
        y,
        np.ones(len(y)),
        None,
        family="poisson",
        link_spec=None,
        specs=specs,
        feature_order=["c"],
        interaction_specs={},
        interaction_order=[],
        pending_interactions=[],
        model_discrete=False,
        n_bins_config=32,
        lambda2=0.1,
        weight_semantics="frequency",
    )


def _spec_for(kind, c):
    from superglm import collapse_levels

    if kind == "declared":
        return Categorical(levels=sorted(set(c)))
    if kind == "grouped":
        grouping = collapse_levels(sorted(set(c)), groups={"c01": ["c0", "c1"]})
        return Categorical(grouping=grouping)
    return Categorical()


@pytest.mark.parametrize("kind", ["inferred", "declared", "grouped"])
def test_a_main_effect_columns_level_codes_are_computed_once_per_build(monkeypatch, kind):
    """The build codes the column against its universe; the separation scan reads those codes.

    Both used to call ``_codes_against`` on the same column, one pass over every
    row each. A declared universe codes once in the build (an inferred or grouped
    one comes from ``factorize``) and the scan then codes nothing. Mutation:
    a scan that codes the column itself again makes this one call more.
    """
    import superglm.features.categorical as categorical

    c, y = _separated_level_column()
    calls = []
    real = categorical._codes_against
    monkeypatch.setattr(
        categorical,
        "_codes_against",
        lambda values, levels: calls.append(len(values)) or real(values, levels),
    )
    with pytest.warns(SeparationWarning, match="'c6'"):
        built = _build_separated_main_effect(_spec_for(kind, c), c, y)
    assert built.compiled.specs["c"]._separated_levels_at_fit == ("c6",)
    assert calls == ([len(c)] if kind == "declared" else [])


@pytest.mark.parametrize(
    "values",
    [
        pytest.param(np.array(["b", "a", "c", "a", "b"] * 40, dtype=object), id="object"),
        pytest.param(np.array(["b", "a", "c", "a", "b"] * 40), id="unicode"),
        pytest.param(np.array([3, 1, 2, 1, 3] * 40), id="int"),
        pytest.param(np.array([0.5, -0.0, 0.0, 2.5, 0.5] * 40), id="float"),
        pytest.param(np.array([True, False, True, True, False] * 40), id="bool"),
        pytest.param(np.array([1, 1.0, True, "x", 2] * 40, dtype=object), id="mixed-object"),
    ],
)
@pytest.mark.parametrize("declared", [False, True])
def test_build_codes_are_the_codes_the_scan_would_make(values, declared):
    """``_build_with_codes`` returns exactly ``_codes_against(column, levels)``: coding the column again is redundant.

    The inferred universe comes out of ``factorize``, whose row codes must be
    the unique-index lookup's for the scan to take them as its own.
    """
    from superglm.diagnostics.separation import scan_categorical_term
    from superglm.features.categorical import _codes_against

    spec = Categorical(levels=pd.unique(values).tolist()) if declared else Categorical()
    info, codes = spec._build_with_codes(values)
    assert info.cat_codes is not None
    expected = _codes_against(values, spec._levels)
    assert codes.dtype == expected.dtype
    assert np.array_equal(codes, expected)
    # The level with code 0 has an all-zero response, so it separates under "zero".
    y = (expected != 0).astype(float)
    weight = np.ones(len(values))
    found = scan_categorical_term("c", spec, values, y, weight, ("zero",), codes)
    assert found == scan_categorical_term("c", spec, values, y, weight, ("zero",))
    assert [f.labels for f in found] == [[spec._levels[0]]]


class _WithoutPenalty(Categorical):
    """A subclass whose ``build`` marks its group unpenalised."""

    def build(self, x, sample_weight=None):
        info = super().build(x, sample_weight)
        info.penalized = False
        return info


@pytest.mark.parametrize("separation", ["warn", "ignore"])
def test_a_categorical_subclass_build_override_is_kept_whether_or_not_the_fit_scans(separation):
    """Scanning for separation must not change a fit: the term's own ``build`` runs.

    The scan reads the base class's build codes, which a subclass that overrides
    ``build()`` does not hand over, so the compiler calls its override and the scan
    codes the column itself. Fails on de1b48ca, which called the base build whenever
    the scan was on and predicted [2.5, 2.5] here.
    """
    c = np.array(["a", "b"] * 100)
    y = np.array([1.0, 4.0] * 100)
    model = SuperGLM(
        family="poisson",
        selection_penalty=1e6,
        separation=separation,
        features={"c": _WithoutPenalty()},
    )
    model.fit(pd.DataFrame({"c": c}), y)
    np.testing.assert_allclose(
        model.predict(pd.DataFrame({"c": ["a", "b"]})), [1.0, 4.0], rtol=1e-6
    )


def test_a_categorical_subclass_build_override_is_still_scanned(monkeypatch):
    import superglm.features.categorical as categorical

    c, y = _separated_level_column()
    calls = []
    real = categorical._codes_against
    monkeypatch.setattr(
        categorical,
        "_codes_against",
        lambda values, levels: calls.append(len(values)) or real(values, levels),
    )
    with pytest.warns(SeparationWarning, match="'c6'"):
        built = _build_separated_main_effect(_WithoutPenalty(), c, y)
    assert built.compiled.specs["c"]._separated_levels_at_fit == ("c6",)
    assert calls == [len(c)]  # the scan's own pass: the override handed it no codes


@pytest.mark.parametrize(
    ("spec", "x", "message"),
    [
        pytest.param(
            lambda: Categorical(base="z", levels=["a", "b", "z"]),
            np.array(["a", "b", "a"], dtype=object),
            "falling back",
            id="base-fallback",
        ),
        pytest.param(
            lambda: Categorical(base="a", levels=["a", "b", "c"]),
            np.array(["a", "b", "a"], dtype=object),
            "pinned to base",
            id="pinned-level",
        ),
    ],
)
def test_build_warnings_are_attributed_to_the_callers_line(spec, x, message):
    """``build()`` is one frame deeper than the method that warns; the stacklevel counts it."""
    import inspect

    with pytest.warns(UserWarning, match=message) as record:
        spec().build(x)
        line = inspect.currentframe().f_lineno - 1
    attributed = [w for w in record if message in str(w.message)]
    assert [(w.filename, w.lineno) for w in attributed] == [(__file__, line)]


def test_a_fit_reports_the_build_warnings_where_master_did():
    """A fit re-emits the term's build warnings from the model's build, as it always has."""
    c = np.array(["a", "b"] * 20)
    y = np.array([1.0, 4.0] * 20)
    with pytest.warns(UserWarning, match="falling back") as record:
        SuperGLM(
            family="poisson", features={"c": Categorical(base="z", levels=["a", "b", "z"])}
        ).fit(pd.DataFrame({"c": c}), y)
    attributed = [w for w in record if "falling back" in str(w.message)]
    assert [Path(w.filename).name for w in attributed] == ["dm_builder.py"]


@pytest.mark.pins_behaviour
def test_delegated_categorical_build_keeps_warning_attribution():
    """Preserve master's named warning and module filter when a subclass calls super()."""
    frame = pd.DataFrame({"band": ["a", "b"] * 20})
    y = np.array([1.0, 4.0] * 20)
    model = SuperGLM(
        family="poisson", features={"band": _WithoutPenalty(base="z", levels=["a", "b", "z"])}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        warnings.filterwarnings("ignore", category=UserWarning, module=r"^superglm\.dm_builder$")
        model.fit(frame, y)
    np.testing.assert_allclose(
        model.predict(pd.DataFrame({"band": ["a", "b"]})), [1.0, 4.0], rtol=1e-6
    )

    with pytest.warns(UserWarning) as record:
        SuperGLM(
            family="poisson", features={"band": _WithoutPenalty(base="z", levels=["a", "b", "z"])}
        ).fit(frame, y)
    (fallback,) = [w for w in record if "falling back" in str(w.message)]
    assert fallback.category is UserWarning
    assert str(fallback.message).startswith("Feature 'band': ")
    assert Path(fallback.filename).name == "dm_builder.py"


def _separated_by_programme(X, y, weights, boundaries):
    """Return row indices moved by a recession direction via the reference row linear programme (Konis 2007; Correia, Guimarães and Zylkin 2019, eq. 15)."""
    from scipy.optimize import linprog

    live = np.flatnonzero((weights > 0.0) & ~np.isnan(y))
    X, y = X[live], y[live]
    side = np.where((y <= 0.0) & ("zero" in boundaries), 1.0, 0.0)
    side = np.where((y >= 1.0) & ("one" in boundaries), -1.0, side)
    ends, inside, p = np.flatnonzero(side), np.flatnonzero(side == 0.0), X.shape[1]
    found = linprog(
        np.r_[np.zeros(p), -np.ones(ends.size)],
        A_ub=np.c_[side[ends, None] * X[ends], np.eye(ends.size)],
        b_ub=np.zeros(ends.size),
        A_eq=np.c_[X[inside], np.zeros((inside.size, ends.size))],
        b_eq=np.zeros(inside.size),
        bounds=[(None, None)] * p + [(0.0, 1.0)] * ends.size,
    )
    return live[ends[found.x[p:] > 0.5]]


@pytest.mark.parametrize("boundaries", [("zero",), ("zero", "one")])
def test_the_joint_scan_finds_the_rows_a_linear_programme_does(boundaries):
    """Checks that ``separated_sets`` matches the full-design linear programme across random multi-factor designs, including binary numeric columns, averaged blanks, blocked columns, and intercept-free fits."""
    from types import SimpleNamespace

    from superglm.diagnostics.separation import separated_sets
    from superglm.group_matrix import (
        CategoricalGroupMatrix,
        DenseGroupMatrix,
        DesignMatrix,
        SupportCompressedSSPGroupMatrix,
    )

    rng, separated, joint = np.random.default_rng(0), 0, 0

    def block(codes, level):
        """Build one random factor block, returning ``(width, group_matrix, spec)``."""
        if level == 2 and rng.random() < 0.5:
            values = rng.permutation([(0.0, 1.0), (-3.0, 0.1), (2019.0, 2020.0)])[0]
            return 1, DenseGroupMatrix(values[codes][:, None]), Numeric()
        if level > 2 and rng.random() < 0.25:
            share = rng.dirichlet(np.ones(level - 1))[:-1]
            table = np.vstack([np.eye(level - 2), np.zeros(level - 2), share])
            matrix = SupportCompressedSSPGroupMatrix(table, np.eye(level - 2), codes)
            return level - 2, matrix, Categorical()
        return level - 1, CategoricalGroupMatrix(codes, int(level) - 1), Categorical()

    for _ in range(60):
        levels, n = rng.integers(2, 6, rng.integers(1, 5)), int(rng.integers(8, 60))
        y = (rng.random(n) < rng.uniform(0.2, 0.9)).astype(float)
        y[:2] = 0.0, 1.0
        y[2:][rng.random(n - 2) < 0.1] = np.nan
        weights = np.r_[1.0, 1.0, rng.random(n - 2) > 0.1]
        widths, blocks, terms = zip(*(block(rng.integers(0, k, n), k) for k in levels))
        ends = np.cumsum(widths)
        design = DesignMatrix(blocks, n, int(ends[-1]))
        groups = [
            SimpleNamespace(start=int(e - k), end=int(e), feature_name=str(e), subgroup_type="")
            for e, k in zip(ends, widths)
        ]
        blocked = np.r_[rng.random() < 0.15, rng.random(design.p) < 0.1]
        specs = {group.feature_name: term for group, term in zip(groups, terms)}
        X = np.c_[np.ones(n), design.toarray()]
        want = _separated_by_programme(X[:, ~blocked], y, weights, boundaries)
        hit = separated_sets(specs, {}, groups, design, y, weights, boundaries, blocked)
        found = np.zeros(0, dtype=int)
        if hit is not None:
            item, sets = hit
            found = item.rows[item.leaves]
            np.testing.assert_allclose(
                X[np.ix_(item.rows, item.at)] @ item.directions, item.moves, atol=1e-8
            )
            assert not blocked[item.at].any()
            assert np.unique(np.concatenate([rows for _, rows in sets])).tolist() == found.tolist()
            joint += any(len(named) > 1 for named, _ in sets)
        np.testing.assert_array_equal(found, want)
        separated += bool(want.size)
    assert separated > 10 and joint >= 5


def test_the_joint_scan_of_an_ordinary_book_forms_no_dense_table():
    """Without sparse assembly, scanning three large factors would allocate a dense cell-by-column matrix and inflate peak memory on ordinary fits."""
    import tracemalloc
    from types import SimpleNamespace

    from superglm.diagnostics.separation import separated_sets
    from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix

    rng, n, k = np.random.default_rng(0), 20_000, 149
    blocks = [CategoricalGroupMatrix(rng.integers(0, k + 1, n), k) for _ in range(3)]
    groups = [
        SimpleNamespace(start=k * i, end=k * (i + 1), feature_name=str(i), subgroup_type="")
        for i in range(3)
    ]
    specs = {group.feature_name: Categorical() for group in groups}
    y, free = rng.poisson(0.05, n).astype(float), np.zeros(1 + 3 * k, dtype=bool)
    design = DesignMatrix(blocks, n, 3 * k)
    cells = len(np.unique(np.column_stack([block.codes for block in blocks]), axis=0))
    args = specs, {}, groups, design, y, np.ones(n), ("zero",), free
    assert separated_sets(*args) is None  # Warm lazy imports before tracing memory.
    tracemalloc.start()
    try:
        separated_sets(*args)
        most = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert most < 0.5 * cells * (1 + 3 * k) * 8
