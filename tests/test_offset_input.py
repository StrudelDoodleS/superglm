"""The model's own offset as an input: ``sg.OFFSET`` and ``sg.offset_smooth`` (rows O8-O10).

The reference is today's API with a user copy of the offset as a column, the
same spline on it, and ``offset=`` passed as before: the two models must give
the same predictions on the fit rows and on new rows.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

import superglm as sg

U = np.finfo(np.float64).eps / 2


def _book(seed: int = 1, n: int = 3_000):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"area": rng.choice(["a", "b", "c"], n), "age": rng.uniform(18, 80, n)})
    exposure = rng.uniform(0.02, 1.0, n)
    o = np.log(exposure)
    y = rng.poisson(0.2 * exposure**0.7 * np.where(X["area"] == "b", 1.3, 1.0)).astype(float)
    return X, y, o


def _features(offset_column):
    return {
        "area": sg.Categorical(),
        "age": sg.Spline(k=6),
        offset_column: sg.Spline(k=8, select=True),
    }


@pytest.fixture(scope="module")
def fitted_pair():
    X, y, o = _book()
    model = sg.SuperGLM(family="poisson", features=_features(sg.OFFSET)).fit_reml(X, y, offset=o)
    reference = sg.SuperGLM(family="poisson", features=_features("o")).fit_reml(
        X.assign(o=o), y, offset=o
    )
    return model, reference, X, y, o


def test_offset_names_the_model_offset_column():
    assert sg.OFFSET == "(offset)"
    term = sg.offset_smooth(k=7, kind="ps")
    assert term.column == sg.OFFSET
    assert term.spec.select is True


def test_a_smooth_of_the_offset_equals_a_user_copy_column_on_fit_and_new_rows(fitted_pair):
    model, reference, X, y, o = fitted_pair
    fit_rows = model.predict(X, offset=o)
    np.testing.assert_allclose(
        fit_rows, reference.predict(X.assign(o=o), offset=o), rtol=1e-10, atol=0
    )
    rng = np.random.default_rng(9)
    new = X.sample(500, random_state=3).reset_index(drop=True)
    new_offset = np.log(rng.uniform(0.03, 1.0, len(new)))
    np.testing.assert_allclose(
        model.predict(new, offset=new_offset),
        reference.predict(new.assign(o=new_offset), offset=new_offset),
        rtol=1e-10,
        atol=0,
    )


def test_the_smooth_is_a_term_named_like_the_offset_and_centred_on_the_fit_rows(fitted_pair):
    model, _, X, y, o = fitted_pair
    assert sg.OFFSET in model.features
    assert model.term_inference(sg.OFFSET).kind == "spline"
    # The smooth sums to zero under the fit weights (unit here), so its level is the
    # intercept's: read its contribution on every fit row from its basis.
    from superglm.model.report_ops import feature_groups

    spec = model._specs[sg.OFFSET]
    beta = np.concatenate([model.result.beta[g.sl] for g in feature_groups(model, sg.OFFSET)])
    basis = spec._basis_matrix(o)
    coefficients = spec._R_inv @ beta if getattr(spec, "_R_inv", None) is not None else beta
    contribution = np.asarray(basis @ coefficients).ravel()
    assert abs(np.sum(contribution)) <= len(o) * U * 64 * np.sum(np.abs(contribution))


def test_offset_smooth_declares_the_same_model(fitted_pair):
    model, _, X, y, o = fitted_pair
    declared = sg.SuperGLM(
        family="poisson",
        terms=[sg.cat("area"), sg.s("age", k=6), sg.offset_smooth(k=8)],
    ).fit_reml(X, y, offset=o)
    np.testing.assert_allclose(
        declared.predict(X, offset=o), model.predict(X, offset=o), rtol=1e-10, atol=0
    )


# --------------------------------------------------------------------------- #
# O9: refusals
# --------------------------------------------------------------------------- #


def test_predicting_a_smooth_of_the_offset_without_an_offset_is_refused(fitted_pair):
    model, _, X, _, _ = fitted_pair
    with pytest.raises(ValueError) as refusal:
        model.predict(X)
    assert str(refusal.value) == (
        "This model has a smooth of its offset (a term on '(offset)'), so it reads the offset "
        "as an input; pass offset= with the same values the rows carry"
    )


def test_fitting_a_smooth_of_the_offset_without_an_offset_is_refused():
    X, y, _ = _book(n=400)
    model = sg.SuperGLM(family="poisson", terms=[sg.cat("area"), sg.offset_smooth()])
    with pytest.raises(ValueError, match=r"a smooth of its offset .* pass offset="):
        model.fit(X, y)


def test_a_frame_that_already_has_the_offset_column_is_refused(fitted_pair):
    model, _, X, _, o = fitted_pair
    with pytest.raises(ValueError) as refusal:
        model.predict(X.assign(**{sg.OFFSET: o}), offset=o)
    assert str(refusal.value) == (
        "X already has a column named '(offset)', which is the name this model gives its own "
        "offset; rename that column and pass the offset as offset="
    )


def test_an_offset_with_three_values_is_too_few_for_a_smooth():
    X, y, _ = _book(n=600)
    term = np.random.default_rng(4).choice([3, 6, 12], len(y))
    model = sg.SuperGLM(family="poisson", terms=[sg.cat("area"), sg.offset_smooth()])
    with pytest.raises(ValueError) as refusal:
        model.fit(X, y, offset=np.log(term / 12))
    assert str(refusal.value) == (
        "This offset takes 3 values, too few for a smooth. Add the column it was computed "
        "from as a categorical instead"
    )


def test_a_model_without_the_term_ignores_a_column_named_like_the_offset():
    X, y, o = _book(n=500)
    model = sg.SuperGLM(family="poisson", features={"area": sg.Categorical()})
    model.fit(X.assign(**{sg.OFFSET: o}), y, offset=o)
    assert model.predict(X.assign(**{sg.OFFSET: o}), offset=o).shape == (500,)


# --------------------------------------------------------------------------- #
# O10: binned fits bin the smooth's input, never the offset
# --------------------------------------------------------------------------- #


def test_a_binned_smooth_of_the_offset_equals_a_binned_user_copy_and_keeps_the_offset_exact():
    X, y, o = _book(seed=2, n=4_000)

    def binned(column, frame):
        return sg.SuperGLM(
            family="poisson",
            discrete=True,
            n_bins={column: 12},
            features={"area": sg.Categorical(), column: sg.Spline(k=8, select=True)},
        ).fit(frame, y, offset=o)

    model = binned(sg.OFFSET, X)
    reference = binned("o", X.assign(o=o))
    np.testing.assert_allclose(
        model.predict(X, offset=o), reference.predict(X.assign(o=o), offset=o), rtol=1e-10, atol=0
    )
    # Two rows alike but for offsets inside one bin of the smooth's twelve: their
    # log means differ by the exact offset difference plus the smooth's, read from its basis.
    from superglm.model.report_ops import feature_groups

    row = X.iloc[[0, 0]].reset_index(drop=True)
    pair = np.array([-1.0, -1.0 + 1e-3])
    predicted = model.predict(row, offset=pair)
    spec = model._specs[sg.OFFSET]
    beta = np.concatenate([model.result.beta[g.sl] for g in feature_groups(model, sg.OFFSET)])
    coefficients = spec._R_inv @ beta if getattr(spec, "_R_inv", None) is not None else beta
    smooth = np.asarray(spec._basis_matrix(pair) @ coefficients).ravel()
    expected = (pair[1] - pair[0]) + (smooth[1] - smooth[0])
    assert np.log(predicted[1] / predicted[0]) == pytest.approx(expected, rel=1e-9, abs=0)


def test_a_binned_smooth_of_the_offset_agrees_with_the_exact_fit_within_binning():
    X, y, o = _book(seed=2, n=4_000)
    exact = sg.SuperGLM(
        family="poisson",
        features={"area": sg.Categorical(), sg.OFFSET: sg.Spline(k=8, select=True)},
    )
    exact.fit_reml(X, y, offset=o)
    binned = sg.SuperGLM(
        family="poisson",
        discrete=True,
        features={"area": sg.Categorical(), sg.OFFSET: sg.Spline(k=8, select=True)},
    ).fit_reml(X, y, offset=o)
    # eta - o - f(o) is the rest of the predictor: here the area effect.
    pair = pd.DataFrame({"area": ["a", "b"], "age": [40.0, 40.0]})
    offset = np.array([-0.5, -0.5])

    def area_effect(model):
        mean = model.predict(pair, offset=offset)
        return np.log(mean[1] / mean[0])

    assert area_effect(binned) == pytest.approx(area_effect(exact), abs=1e-3)


def test_a_superlss_smooth_of_the_offset_is_refused_by_predictor():
    rng = np.random.default_rng(6)
    X = pd.DataFrame({"g": rng.choice(["u", "v"], 300), "lm": rng.normal(0.0, 0.3, 300)})
    y = rng.gamma(2.0, 50.0, 300)
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(sg.offset_smooth(), offset="lm"), family.scale())
    with pytest.raises(NotImplementedError) as refusal:
        model.fit(X, y)
    assert str(refusal.value) == (
        "The 'mean' predictor has a term on '(offset)', a smooth of its offset, which SuperLSS "
        "does not read yet (SuperGLM does). Add a copy of that parameter's offset to X as a "
        "column and smooth the column instead"
    )
