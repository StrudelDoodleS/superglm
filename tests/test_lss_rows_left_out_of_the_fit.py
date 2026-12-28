"""SuperLSS: rows past a level's last response, left out of the fit for every parameter.

A spline-by-level interaction holds a level's curve where the level has no response. With
the interaction on the size of a negative binomial the rows there sent another level's size
to thousands at the values near them, where it was 2 (issue #880). The scan for such ranges
read a right-censored row at 0, whose response is above 0, as a response of 0 (issue #900).
"""

import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import NegativeBinomialLS, SeparationWarning, SplineCategorical, SuperLSS, TweedieLSS
from superglm.editor import edit

PAIR = "DrivAge:Area"
AGES = [30.0, 45.0, 55.0, 58.0, 59.0, 60.0, 75.0, 90.0]


def mean_of(age, area):
    """The book's true mean response."""
    level = np.where(area == "B", 1.1, 1.0)
    return level * np.exp(-0.3 + 0.6 * np.exp(-(np.asarray(age) - 18) / 12.0))


def book(n=3000, seed=880):
    """A frame, its negative binomial responses (size 2) and B's rows from age 60 up, whose
    responses are 0."""
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 91, n).astype(float)
    area = rng.choice(["A", "B"], size=n, p=[0.6, 0.4])
    mean = mean_of(age, area)
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
    out = (area == "B") & (age >= 60)
    return pd.DataFrame({"DrivAge": age, "Area": area}), np.where(out, 0.0, y), out


def declared(*on, family=None, age=None, offset=None, **options):
    """The age curve and level on each parameter, with the interaction on those in ``on``."""
    terms = (age or sg.s("DrivAge", n_knots=10), sg.cat("Area", base="A"))
    pair = (sg.interaction(SplineCategorical("DrivAge", "Area")),)
    if family == "tweedie":
        family = TweedieLSS()
        mean, spread = family.mu, family.phi
    else:
        family = NegativeBinomialLS()
        mean, spread = family.mean, family.theta
    predictors = [
        mean(*terms, *(pair if "mean" in on else ()), offset=offset),
        spread(*terms, *(pair if "spread" in on else ())),
    ]
    if isinstance(family, TweedieLSS):
        predictors.append(family.p())
    return SuperLSS(family, *predictors, **options)


def fitted(model, X, y, **data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        warnings.simplefilter("error", RuntimeWarning)
        return model.fit_reml(X, y, **data)


def without_the_rows(model, X, y, out, *on, **options):
    """The same model on the frame without the rows ``out``: ``model``'s knots, nothing held."""
    age = model._model.compiled_predictors[0].compiled.specs["DrivAge"]
    inner = age._knots[age.degree + 1 : -age.degree - 1]
    age = sg.s("DrivAge", knots=inner, boundary=(age._lo, age._hi))
    other = declared(*on, age=age, separation="ignore", **options)
    return fitted(other, X[~out].reset_index(drop=True), y[~out])


def parameters(model, ages=AGES, level="A"):
    return model.predict_parameters(pd.DataFrame({"DrivAge": ages, "Area": level}))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("on", [("spread",), ("mean",), ("mean", "spread")])
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_every_parameter_is_fitted_on_the_frame_without_the_rows(on, discrete):
    """Pins issue #880: group A's size was 5,511 at age 55 where the true size is 2 and A has data.

    The size agrees within about a hundredth of its standard error because the
    smooth's linear and wiggly parts split on the retained rows and LAML holds
    the unpenalised linear part.
    """
    X, y, out = book(n=12_000)
    options = dict(discrete=discrete, n_bins=5000)
    model = fitted(declared(*on, **options), X, y)
    other = without_the_rows(model, X, y, out, *on, **options)
    ours, theirs = (fit.predict_parameters(X[~out]) for fit in (model, other))
    np.testing.assert_allclose(ours["mean"], theirs["mean"], rtol=1e-5)
    np.testing.assert_allclose(ours["theta"], theirs["theta"], rtol=2e-3)
    for name, rel in (("log_likelihood", 1e-6), ("total_effective_df", 1e-3)):
        assert getattr(model.result_, name) == pytest.approx(getattr(other.result_, name), rel=rel)
    np.testing.assert_allclose(parameters(model)["theta"], 2.0, rtol=0.5)
    # Past its last response B keeps its ratio to A at it.
    ratio = parameters(model, AGES[4:], "B") / parameters(model, AGES[4:])
    np.testing.assert_allclose(ratio, np.broadcast_to(ratio.iloc[0], ratio.shape), rtol=1e-9)


def test_a_tweedies_rows_leave_every_parameter():
    X, counts, out = book()
    rng = np.random.default_rng(2)
    y = np.array([rng.gamma(2.0, 1.0, int(k)).sum() for k in counts])
    model = fitted(declared("mean", family="tweedie"), X, y)
    other = without_the_rows(model, X, y, out, "mean", family="tweedie")
    np.testing.assert_allclose(
        model.predict_parameters(X[~out]), other.predict_parameters(X[~out]), rtol=1e-4
    )


def test_the_exposure_chance_reads_is_the_means_offset():
    """B's rows past 60 carry almost no exposure, so chance explains that they have no response."""
    X, y, out = book()
    offset = np.where(out, np.log(1e-4), 0.0)
    model = fitted(declared("spread", offset=offset), X, y)
    assert model._training_frame.shape[0] == len(X)
    assert fitted(declared("spread"), X, y)._training_frame.shape[0] == np.sum(~out)


@pytest.mark.pins_behaviour
def test_rows_right_censored_at_0_are_responses():
    """Pins that a curve on B's size is not held: their responses are above 0, at every age."""
    X, y, out = book()
    model = fitted(declared("spread"), X, y, censored=np.where(out, "right", "none"))
    predictor = model._model.compiled_predictors[1]
    assert not predictor.compiled.interaction_specs[PAIR]._separated_curves
    assert model._training_frame.shape[0] == len(X)


def test_the_warning_and_the_summary_say_which_rows():
    X, y, out = book()
    with pytest.warns(SeparationWarning, match="its rows left out of the fit"):
        model = declared("spread").fit_reml(X, y)
    table = model.summary().set_index(["parameter", "term"])
    assert "its rows left out of the fit" in table.loc[("theta", f"{PAIR}[B]"), "note"]


@pytest.mark.parametrize("retain_rows", [True, False])
def test_the_editor_opens_edits_and_refits_such_a_fit(retain_rows):
    X, y, out = book(n=1500)
    model = fitted(declared("spread"), X, y, retain_rows=retain_rows)
    session = edit(model, train_data=(X, y))
    session.select_x("mean:DrivAge", 40, 50)
    session.shift("mean:DrivAge", 0.1)
    session.stage_structural("knots", "mean:DrivAge", {"count": 6, "strategy": "uniform"})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        session.refit_pending()
    assert session.model.lss._model.fit_state.null_model.n_observations == np.sum(~out)


def test_a_jump_is_found_on_the_rows_that_stay():
    X, y, _ = book()
    point = sg.change_point(within=(40, 50))
    age = sg.s("DrivAge", n_knots=10).jump(at=point)
    model = fitted(declared("mean", age=age), X, y)
    assert 40 <= model.change_point(point).position <= 50
