"""The model's own offset as an input: ``sg.OFFSET`` and ``sg.offset_smooth`` (rows O8-O10).

The reference is today's API with a user copy of the offset as a column, the
same spline on it, and ``offset=`` passed as before: the two models must give
the same predictions on the fit rows and on new rows.
"""

from __future__ import annotations

import pickle

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributions import NegativeBinomial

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


def test_a_numeric_term_on_the_offset_is_fitted_from_two_values():
    """The four-value floor is a smooth's: a free slope on the offset needs only two."""
    o = np.tile([-1.0, 0.0], 50)
    y = (np.arange(100) % 3).astype(float)
    X = pd.DataFrame({"z": np.zeros(100)})
    model = sg.SuperGLM(family="poisson", selection_penalty=0, features={sg.OFFSET: sg.Numeric()})
    reference = sg.SuperGLM(family="poisson", selection_penalty=0, features={"o": sg.Numeric()})
    model.fit(X, y, offset=o)
    reference.fit(X.assign(o=o), y, offset=o)
    np.testing.assert_allclose(
        model.predict(X, offset=o), reference.predict(X.assign(o=o), offset=o), rtol=1e-10, atol=0
    )


def test_a_model_without_the_term_ignores_a_column_named_like_the_offset():
    X, y, o = _book(n=500)
    model = sg.SuperGLM(family="poisson", features={"area": sg.Categorical()})
    model.fit(X.assign(**{sg.OFFSET: o}), y, offset=o)
    assert model.predict(X.assign(**{sg.OFFSET: o}), offset=o).shape == (500,)


# --------------------------------------------------------------------------- #
# Clones of a model with a smooth of its offset, and fold curve comparisons
# --------------------------------------------------------------------------- #


def _overdispersed_book(n: int = 2_000):
    rng = np.random.default_rng(6)
    X = pd.DataFrame({"area": rng.choice(["a", "b", "c"], n)})
    o = np.log(rng.uniform(0.05, 1.0, n))
    mean = 0.4 * np.exp(0.8 * o) * np.where(X["area"] == "b", 1.3, 1.0)
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
    return X, y, o


def _offset_smooth_model(family):
    return sg.SuperGLM(family=family, terms=[sg.cat("area"), sg.offset_smooth(k=5)])


@pytest.mark.parametrize("saved", [False, True], ids=["fitted", "loaded"])
def test_a_clone_refits_on_the_retained_frame_with_its_own_offset_column(saved):
    """The retained frame's offset column is the library's, rebuilt from the clone's offset.

    The editor's re-profile refits a clone on the source's retained frame, as its
    other refits do, whether the source was fitted here or loaded from a pickle.
    """
    from superglm.editor import EditorSession

    X, y, o = _overdispersed_book()
    model = _offset_smooth_model(NegativeBinomial(theta=1.0)).fit(X, y, offset=o)
    source = pickle.loads(pickle.dumps(model)) if saved else model
    session = EditorSession.from_model(source, terms=["area"])
    session.reprofile_distribution("nb2_theta", theta_bounds=(0.2, 20.0))
    theta = session.model._distribution.theta
    reference = _offset_smooth_model(NegativeBinomial(theta=theta)).fit(X, y, offset=o)
    np.testing.assert_allclose(
        session.model.predict(X, offset=o), reference.predict(X, offset=o), rtol=1e-10, atol=0
    )


def test_refit_offsets_holds_a_smooth_of_the_offset_or_says_to():
    """A held curve joins the clone's offset, so a free smooth of that offset is refused."""
    from superglm.editor import EditorSession

    X, y, o = _overdispersed_book(n=1_500)
    model = _offset_smooth_model("poisson").fit(X, y, offset=o)
    session = EditorSession.from_model(model, terms=["area", sg.OFFSET])
    session.select_levels("area", ["b"]).shift("area", 0.2)
    with pytest.raises(ValueError) as refusal:
        session.refit_with_edited_offset(terms=["area"], method="fit")
    assert str(refusal.value) == (
        "This model fits a smooth of its own offset ('(offset)'), and Refit offsets holds the "
        "edited terms by adding their curves to that offset, where the smooth would read and "
        "rescale them. Hold the smooth too: add '(offset)' to the terms you hold"
    )
    # Held with the edit, the smooth stays the curve it was: only the level is refitted.
    clone = session.refit_with_edited_offset(terms=["area", sg.OFFSET], method="fit")
    offset = o + session.edited_offset(["area", sg.OFFSET], X=X.assign(**{sg.OFFSET: o}))
    level = np.log(clone.predict(X, offset=offset)) - offset
    np.testing.assert_allclose(level, level[0], rtol=0, atol=64 * U * np.max(np.abs(offset)))


def test_cross_validate_compares_the_offset_smooth_across_folds():
    X, y, o = _overdispersed_book(n=1_500)
    model = _offset_smooth_model("poisson")

    class _Halves:
        n_splits = 2

        def split(self, X, y=None, groups=None):
            rows = np.arange(len(X))
            for fold in np.array_split(rows, 2):
                yield np.setdiff1d(rows, fold), fold

    result = sg.cross_validate(model, X, y, offset=o, cv=_Halves(), return_estimators=True)
    curves = result.curve_similarity[sg.OFFSET]
    np.testing.assert_array_equal(curves["domain"]["x"], np.linspace(o.min(), o.max(), 200))
    assert set(curves["curves"]["link"]) == {"fold_0", "fold_1"}


# --------------------------------------------------------------------------- #
# Rating-table export: the smooth of the offset is read from offset=
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("continuous_kind", ["binned", "ppform"])
def test_the_rating_tables_read_the_smooth_of_the_offset_as_a_user_copy(
    fitted_pair, continuous_kind
):
    model, reference, X, y, o = fitted_pair
    payload = model.rating_table_payload(X, y, offset=o, continuous_kind=continuous_kind)
    copy = reference.rating_table_payload(
        X.assign(o=o), y, offset=o, continuous_kind=continuous_kind
    )
    assert [block.name for block in payload.main_effects] == [
        sg.OFFSET if block.name == "o" else block.name for block in copy.main_effects
    ]
    assert payload.base_relativity == pytest.approx(copy.base_relativity, rel=1e-10, abs=0)
    for block, expected in zip(payload.main_effects, copy.main_effects, strict=True):
        pd.testing.assert_frame_equal(
            block.table, expected.table.rename(columns={"o": sg.OFFSET}), rtol=1e-10, atol=0
        )


def test_discretization_impact_reads_the_offset_or_says_to_pass_it(fitted_pair):
    model, reference, X, y, o = fitted_pair
    impact = model.discretization_impact(X, y, offset=o, features=[sg.OFFSET])
    copy = reference.discretization_impact(X.assign(o=o), y, offset=o, features=["o"])
    pd.testing.assert_frame_equal(impact.tables[sg.OFFSET], copy.tables["o"], rtol=1e-10, atol=0)
    with pytest.raises(ValueError) as refusal:
        model.discretization_impact(X, y)
    assert str(refusal.value) == (
        "This model has a smooth of its offset (a term on '(offset)'), so it reads the offset "
        "as an input; pass offset= with the same values the rows carry"
    )


@pytest.mark.pins_behaviour
def test_an_offset_model_without_the_smooth_exports_from_the_callers_columns(
    fitted_pair, monkeypatch
):
    """Pins that a model with an offset and no smooth of it exports from the caller's frame.

    No ``(offset)`` column is added: discretisation receives exactly the
    caller's columns and the blocks are the model's own terms and the offset's.
    """
    _, reference, X, y, o = fitted_pair
    frame = X.assign(o=o)
    seen = []
    original = reference.discretization_impact

    def spy(X, *args, **kwargs):
        seen.append(list(X.columns))
        return original(X, *args, **kwargs)

    monkeypatch.setattr(reference, "discretization_impact", spy)
    for kind in ("binned", "ppform"):
        payload = reference.rating_table_payload(frame, y, offset=o, continuous_kind=kind)
        names = [block.name for block in payload.main_effects]
        assert names == ["area", "age", "o", "Offset Multiplier"]
    assert seen and all(columns == list(frame.columns) for columns in seen)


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


# --------------------------------------------------------------------------- #
# SuperLSS: each predictor smooths its own offset, which is a column of X.
# --------------------------------------------------------------------------- #


def _lss_book(seed: int = 3, n: int = 1_500):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"g": rng.choice(["u", "v", "w"], n), "age": rng.uniform(18, 80, n)})
    X["o_mean"] = np.log(rng.uniform(0.05, 1.0, n))
    X["o_cv"] = rng.normal(0.0, 0.4, n)
    mean = np.exp(5.0 + 0.7 * X["o_mean"] + 0.2 * (X["g"] == "v"))
    cv = np.exp(-0.3 + 0.5 * np.tanh(2.0 * X["o_cv"]))
    return X, rng.gamma(1.0 / cv**2, mean * cv**2)


def _gamma_lss(cv_term):
    family = sg.GammaLS()
    return sg.SuperLSS(
        family,
        family.mean(sg.cat("g"), offset="o_mean"),
        family.scale(cv_term, offset="o_cv"),
    )


@pytest.fixture(scope="module")
def lss_pair():
    X, y = _lss_book()
    model = _gamma_lss(sg.offset_smooth(k=8)).fit_reml(X, y)
    reference = _gamma_lss(sg.term("cv_copy", sg.Spline(k=8, select=True))).fit_reml(
        X.assign(cv_copy=X["o_cv"]), y
    )
    return model, reference, X, y


def test_a_superlss_smooth_of_the_offset_equals_a_user_copy_column_per_predictor(lss_pair):
    """GammaLS with offsets on the Mean and the CV, and a smooth of the CV's offset."""
    model, reference, X, _ = lss_pair
    new_rows, _ = _lss_book(seed=9, n=400)
    for rows in (X, new_rows):
        np.testing.assert_allclose(
            model.predict_parameters(rows),
            reference.predict_parameters(rows.assign(cv_copy=rows["o_cv"])),
            rtol=1e-10,
            atol=0,
        )


def test_a_superlss_smooth_of_the_offset_is_a_term_on_that_predictors_offset_column(lss_pair):
    """Turned around from the refusal: the declaration SuperLSS once refused now fits,
    and its term is named by the column the predictor's offset is read from."""
    model, *_ = lss_pair
    assert [list(p.features) for p in model.predictors_] == [["g"], ["o_cv"]]
    assert [name for name in model.coef_ if name.startswith("scale:")][1] == "scale:o_cv[0]"
    rng = np.random.default_rng(6)
    X = pd.DataFrame({"g": rng.choice(["u", "v"], 300), "lm": rng.normal(0.0, 0.3, 300)})
    family = sg.GammaLS()
    fitted = sg.SuperLSS(
        family, family.mean(sg.offset_smooth(), offset="lm"), family.scale()
    ).fit_reml(X, rng.gamma(2.0, 50.0, 300))
    assert list(fitted.predictors_[0].features) == ["lm"]


def test_a_saved_superlss_with_a_smooth_of_its_offset_predicts_the_same(lss_pair):
    model, _, X, _ = lss_pair
    new_rows, _ = _lss_book(seed=11, n=300)
    restored = pickle.loads(pickle.dumps(model))
    for rows in (X, new_rows):
        np.testing.assert_array_equal(
            restored.predict_parameters(rows), model.predict_parameters(rows)
        )


def test_a_superlss_prediction_without_the_offset_column_is_refused(lss_pair):
    model, _, X, _ = lss_pair
    with pytest.raises(ValueError, match=r"^X is missing required columns: \['o_cv'\]$"):
        model.predict(X.drop(columns="o_cv"))


@pytest.mark.parametrize(
    ("declare", "message"),
    [
        (
            lambda f: f.mean(sg.offset_smooth()),
            "The 'mean' predictor has a smooth of its offset ('(offset)') but declares no "
            'offset; declare the column it reads with offset=, as in offset="log_exposure"',
        ),
        (
            lambda f: f.mean(sg.offset_smooth(), offset=np.zeros(10)),
            "The 'mean' predictor has a smooth of its offset, which SuperLSS reads from a "
            "column of X, but its offset is a row array. Add the offset to X as one column "
            'and declare it with offset="<that column>"',
        ),
        (
            lambda f: f.mean(sg.offset_smooth(), offset=["a", "b"]),
            "The 'mean' predictor has a smooth of its offset, which SuperLSS reads from a "
            "column of X, but its offset is a sum of several sources. Add the offset to X as "
            'one column and declare it with offset="<that column>"',
        ),
        (
            lambda f: f.mean(sg.s("lm"), sg.offset_smooth(), offset="lm"),
            "The 'mean' predictor has a smooth of its offset, which is a term on its offset "
            "column 'lm', and a term on 'lm' as well; keep one of them",
        ),
        (
            lambda f: f.mean(sg.s("age"), sg.offset_smooth(), sg.ti(sg.OFFSET, "age"), offset="lm"),
            "The 'mean' predictor's interaction '(offset):age' names '(offset)'. In SuperLSS "
            "the offset is the column 'lm'; name 'lm' in the interaction",
        ),
    ],
    ids=["no offset", "row array", "two sources", "column already a term", "interaction"],
)
def test_a_superlss_smooth_of_the_offset_without_one_offset_column_is_refused(declare, message):
    with pytest.raises(ValueError) as refusal:
        declare(sg.GammaLS())
    assert str(refusal.value) == message


def test_the_editor_opens_a_superlss_with_a_smooth_of_its_offset(lss_pair):
    from superglm.editor import edit
    from superglm.editor.payloads import session_payload

    model, _, X, y = lss_pair
    payload = session_payload(edit(model, train_data=(X, y)))
    assert payload["scale:o_cv"]["x"] == pytest.approx(
        model.term_inference("scale", "o_cv").x.tolist()
    )
