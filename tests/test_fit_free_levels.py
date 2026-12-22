import copy
import logging
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    GaussianLS,
    LambdaPolicy,
    NegativeBinomial,
    OrderedCategorical,
    Spline,
    SuperGLM,
    SuperLSS,
    collapse_levels,
    offset_smooth,
    term,
)
from superglm.diagnostics.separation import SeparationError, SeparationWarning


def _rows(label="age band"):
    rng = np.random.default_rng(408)
    codes = np.tile(np.arange(1, 7), 40)
    x = pd.DataFrame({label: codes.astype(float)})
    x.columns = pd.Index([label], tupleize_cols=False)
    y = np.array([0.2, 0.9, 0.3, 1.1, 0.5, 0.7])[codes - 1] + rng.normal(size=len(codes))
    return x, y, rng.uniform(0.5, 2, size=len(codes))


def _ordered(label):
    return term(label, OrderedCategorical(order=list(range(1, 8)), basis=Spline(kind="cr", k=5)))


class _GLM(SuperGLM):
    pass


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_glm_comparison_is_a_separate_categorical_fit(method, caplog):
    X, y, weight = _rows()
    age = _ordered("age band")
    offset = np.linspace(-0.1, 0.1, len(y))
    glm = _GLM(family="gaussian", terms=[age], spline_penalty=0.8)
    phases = []
    with caplog.at_level(logging.WARNING):
        actual = getattr(glm, method)(
            X,
            y,
            weight,
            offset,
            compare_free_levels=age,
            progress_callback=lambda phase, payload: phases.append(phase),
        )
    assert actual is glm
    free = glm.free_levels_model_
    assert isinstance(free, _GLM)
    assert free is not glm
    assert free.lambda2 == 0.8
    expected = SuperGLM(family="gaussian", features={"age band": Categorical()}).fit(
        X, y, weight, offset
    )
    np.testing.assert_allclose(free.predict(X, offset=offset), expected.predict(X, offset=offset))
    assert np.isfinite(free.predict(pd.DataFrame({"age band": [7.0]}))).all()
    assert phases == ["primary_fit", "free_levels_fit"]
    assert "no REML-eligible groups found" not in caplog.text
    with pytest.raises(ValueError, match="unknown|Unknown"):
        glm.fit(X, y, compare_free_levels=_ordered("absent"))
    assert glm.free_levels_model_ is free
    assert pickle.loads(pickle.dumps(glm)).free_levels_model_.lambda2 == 0.8
    glm.fit(X, y, weight, offset)
    assert glm.free_levels_model_ is None


def test_glm_free_levels_preserves_groups_and_refits_auto_theta():
    X, _, _ = _rows()
    rng = np.random.default_rng(22)
    n = len(X)
    codes = X["age band"].astype(int)
    counts = rng.negative_binomial(2, 0.3 + 0.05 * codes, size=n)
    levels = [str(level) for level in range(1, 8)]
    grouping = collapse_levels(levels, groups={"young": ["1", "2"]}, order=levels)
    band = OrderedCategorical(order=levels, grouping=grouping, basis=Spline(kind="cr", k=4))
    family = NegativeBinomial(theta="auto")
    model = SuperGLM(family=family, features={"age band": band}, spline_penalty=0.8)
    model.fit(X, counts + rng.poisson(2.0, n))
    model.fit(X, counts, compare_free_levels=True)
    free = model.free_levels_model_

    grouped = X.assign(**{"age band": codes.astype(str).map(grouping.original_to_group)})
    expected = SuperGLM(family=family, features={"age band": Categorical()}).fit(grouped, counts)
    assert free.family.theta == "auto"
    assert free.lambda2 == 0.8
    np.testing.assert_allclose(free.predict(X), expected.predict(grouped), rtol=1e-6)


def test_glm_alternate_keeps_every_other_term_as_declared():
    X, _, weight = _rows()
    rng = np.random.default_rng(5)
    X = X.assign(x=rng.uniform(size=len(X)), other=rng.integers(1, 7, size=len(X)))
    offset = np.log(rng.uniform(0.5, 2.0, size=len(X)))
    counts = rng.poisson(np.exp(offset + np.sin(4 * X["x"]) + 0.1 * X["age band"]))

    def model(age, strengths):
        others = [
            term("x", Spline(kind="cr", k=6, lambda_policy=LambdaPolicy.fixed(3.0))),
            term("other", OrderedCategorical(order=list(range(1, 7)), basis=Spline(k=4))),
            offset_smooth(k=5),
        ]
        return SuperGLM(family="poisson", terms=[age, *others], spline_penalty=strengths)

    age = _ordered("age band")
    primary = model(age, {"age band": 0.7, "other": 2.0})
    primary.fit_reml(X, counts, weight, offset, compare_free_levels=age)
    free = primary.free_levels_model_
    assert free.lambda2 == {"other": 2.0}
    expected = model(term("age band", Categorical()), {"other": 2.0})
    expected.fit_reml(X, counts, weight, offset)
    np.testing.assert_allclose(
        free.predict(X, offset=offset), expected.predict(X, offset=offset), rtol=1e-6
    )
    alone = model(age, {"age band": 0.7, "other": 2.0}).fit_reml(X, counts, weight, offset)
    np.testing.assert_array_equal(
        primary.predict(X, offset=offset), alone.predict(X, offset=offset)
    )


@pytest.mark.parametrize(
    ("declared", "column", "specials"),
    [(int, float, None), (str, int, None), (float, int, None), (int, float, [6])],
)
def test_free_levels_read_the_column_as_the_ordered_term_does(declared, column, specials):
    X, y, _ = _rows()
    frame = X.astype({"age band": column})
    band = OrderedCategorical(
        order=[declared(level) for level in range(1, 7)], basis=Spline(k=4), specials=specials
    )
    model = SuperGLM(family="gaussian", features={"age band": band})
    model.fit(frame, y, compare_free_levels=True)
    means = pd.Series(y).groupby(X["age band"]).transform("mean")
    np.testing.assert_allclose(model.free_levels_model_.predict(frame), means, atol=1e-10)


def test_a_reference_level_named_as_a_policy_stays_the_reference():
    band = np.repeat(["low", "first", "high"], [40, 90, 50])
    X = pd.DataFrame({"band": band})
    y = np.random.default_rng(3).normal(size=len(band))
    spec = OrderedCategorical(order=["low", "first", "high"], basis=Spline(k=4))
    model = SuperGLM(family="gaussian", features={"band": spec})
    model.fit(X, y, np.ones(len(y)), compare_free_levels=True)
    # The most exposed level, which base="first" would replace by "low".
    effect = model.free_levels_model_.term_inference("band")
    assert dict(zip(effect.levels, effect.log_relativity, strict=True))["first"] == 0.0


def test_each_of_the_two_fits_names_its_own_separated_levels():
    X, _, _ = _rows()
    X = X.assign(area=np.where(np.arange(len(X)) % 5 == 0, "remote", "town"))
    counts = np.random.default_rng(8).poisson(2.0, size=len(X))
    counts[(X["area"] == "remote") | (X["age band"] == 2)] = 0
    features = {
        "age band": OrderedCategorical(order=list(range(1, 7)), basis=Spline(k=4)),
        "area": Categorical(),
    }
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        SuperGLM(family="poisson", features=features).fit(X, counts, compare_free_levels=True)
    alternate, primary = (str(w.message) for w in caught if w.category is SeparationWarning)
    assert alternate.startswith("2 categorical levels")
    assert primary.startswith("1 categorical level ") and "age band" not in primary


@pytest.mark.parametrize("selector_kind", ["helper", "declaration", "all"])
@pytest.mark.parametrize("label", [3, ("age", "band")])
def test_lss_comparison_targets_the_declared_predictor_and_column(selector_kind, label):
    X, y, weight = _rows(label)
    age = _ordered(label)
    family = GaussianLS()
    location = family.location(age)
    lss = SuperLSS(family, location, family.scale(age))
    selector = {
        "helper": (lss.family.location, age),
        "declaration": (location, age),
        "all": True,
    }[selector_kind]
    lambdas = {f"location:{label}#wiggle": 0.5, f"scale:{label}#wiggle": 2.0}
    assert lss.fit(X, y, weight, lambdas=lambdas, compare_free_levels=selector) is lss
    free = lss.free_levels_model_
    assert isinstance(free, SuperLSS)
    assert free._training_frame is lss._training_frame
    assert isinstance(free.predictors_[0].features[label], Categorical)
    categorical_age = term(label, Categorical())
    all_terms = selector_kind == "all"
    expected = SuperLSS(
        family,
        family.location(categorical_age),
        family.scale(categorical_age if all_terms else age),
    ).fit(X, y, weight, lambdas={} if all_terms else {f"scale:{label}#wiggle": 2.0})
    np.testing.assert_allclose(
        free.predict_parameters(X), expected.predict_parameters(X), rtol=1e-6
    )
    assert dict(free.smoothing_parameters_) == dict(expected.smoothing_parameters_)
    assert copy.deepcopy(lss).free_levels_model_._training_frame is lss._training_frame
    restored = pickle.loads(pickle.dumps(lss)).free_levels_model_
    np.testing.assert_array_equal(restored.predict_parameters(X), free.predict_parameters(X))
    lss.fit(X, y, weight, lambdas=lambdas)
    assert lss.free_levels_model_ is None


def test_lss_alternate_uses_the_current_likelihood_bounds_and_reports_fixed_only():
    X, y, weight = _rows()
    family = GaussianLS()
    lss = SuperLSS(family, family.location(_ordered("age band")), family.scale())
    bound = 1.4
    y_observed = np.minimum(y, bound)
    censored = y > bound
    lss.fit_reml(X, y_observed, weight, censored=censored)
    lss.fit_reml(X, y, weight, compare_free_levels=True)
    assert lss.free_levels_model_.smoothing_convergence_reason_ == "fixed_only"
    lss.fit_reml(X, y_observed, weight, censored=censored, compare_free_levels=True)
    expected = SuperLSS(
        family, family.location({"age band": Categorical()}), family.scale()
    ).fit_reml(X, y_observed, weight, censored=censored)
    np.testing.assert_allclose(
        lss.free_levels_model_.predict_parameters(X), expected.predict_parameters(X), rtol=1e-7
    )


@pytest.mark.parametrize("fit", ["fit", "fit_reml"])
@pytest.mark.parametrize("distributional", [False, True])
def test_a_selector_with_no_term_to_free_is_refused_before_the_fit_starts(distributional, fit):
    X, y, _ = _rows()
    X = X.assign(x=y)
    age, x = _ordered("age band"), term("x", Spline(kind="cr", k=5))
    family = GaussianLS()
    if distributional:
        model = SuperLSS(family, family.location(age, x), family.scale())
    else:
        model = SuperGLM(family="gaussian", terms=[age, x])
    phases = []
    for wrong, error in [
        (_ordered("absent"), ValueError),
        (x, ValueError),
        ("age band", TypeError),
    ]:
        selector = (family.location, wrong) if distributional else wrong
        with pytest.raises(error, match="free"):
            getattr(model, fit)(
                X,
                y,
                compare_free_levels=selector,
                progress_callback=lambda phase, _: phases.append(phase),
            )
    assert phases == []


def test_failed_free_levels_fit_keeps_the_previous_pair():
    X, y, weights = _rows()
    glm = SuperGLM(family="poisson", terms=[_ordered("age band")], separation="error")
    counts = np.maximum(np.rint(y + 4), 1)
    glm.fit(X, counts, weights, compare_free_levels=True)
    free = glm.free_levels_model_
    result = glm.result
    separated = np.where(X["age band"] == 1, 0, counts)
    with pytest.raises(SeparationError, match="free-level comparison") as caught:
        glm.fit(X, separated, weights, compare_free_levels=True)
    assert caught.value.levels
    assert glm.result is result
    assert glm.free_levels_model_ is free
