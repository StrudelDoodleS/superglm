"""Regression tests for GitHub issue #840: SuperGLM Series offset index validation.

Every SuperGLM entry point and evaluation/diagnostic consumer that takes ``offset=``
must refuse a pandas ``Series`` whose index does not match a pandas ``X`` in row order
(matching the exact positional index contract of ``SuperLSS`` and ``Splice``), while
accepting an aligned ``Series`` and reading ``Series`` positionally against a Polars
``DataFrame``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.model_selection import KFold

import superglm as sg
from superglm.evaluation import as_forecast, refit_undo
from superglm.export.rating_tables import build_rating_table_payload
from superglm.inference.checks import actual_expected_table, glm_residual_rows
from superglm.stats.model_tests import dispersion_test, score_test_zi, vuong_test

_INDEX_MSG = "index must match X in row order"


def _make_poisson_data(n: int = 80, seed: int = 0):
    rng = np.random.default_rng(seed)
    index = np.arange(100, 100 + n)
    X = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "z": rng.uniform(-1.0, 1.0, size=n),
            "g": rng.choice(["a", "b", "c"], size=n),
        },
        index=index,
    )
    offset = rng.normal(0.0, 0.4, size=n)
    eta = -0.3 + 0.35 * X["x"].to_numpy() - 0.2 * X["z"].to_numpy() + offset
    y = rng.poisson(np.exp(eta)).astype(float)
    return X, y, offset


def test_predict_refuses_misaligned_series_and_matches_aligned_series():
    """predict and internal exact prediction helpers refuse misaligned Series offsets."""
    X, y, off_arr = _make_poisson_data(n=50, seed=1)
    model = sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]).fit(X, y, offset=off_arr)

    aligned = pd.Series(off_arr, index=X.index)
    bad_series = [
        pd.Series(off_arr[::-1], index=X.index[::-1]),  # reversed / permuted index
        pd.Series(off_arr, index=np.arange(len(X))),  # different labels, same values
        pd.Series(off_arr, index=[f"r{i}" for i in range(len(X))]),  # string labels
        pd.Series(off_arr[:-1], index=X.index[:-1]),  # shorter Series
    ]

    expected = model.predict(X, offset=off_arr)
    np.testing.assert_array_equal(model.predict(X, offset=aligned), expected)

    for bad in bad_series:
        with pytest.raises(ValueError, match=_INDEX_MSG):
            model.predict(X, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            model._predict_exact(X, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            model._predict_eta_exact(X, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            model._predict_eta_raw_exact(X, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            model._predict_with_complement(X, offset=bad)

    # Duplicate index: exact match in row order succeeds; different order fails.
    dup_idx = pd.Index([1, 1, 2, 2, 3, 3])
    X_dup = X.iloc[:6].copy()
    X_dup.index = dup_idx
    o_dup = off_arr[:6]
    np.testing.assert_array_equal(
        model.predict(X_dup, offset=pd.Series(o_dup, index=dup_idx)),
        model.predict(X_dup, offset=o_dup),
    )
    reordered_dup = pd.Series(o_dup, index=pd.Index([1, 2, 1, 2, 3, 3]))
    with pytest.raises(ValueError, match=_INDEX_MSG):
        model.predict(X_dup, offset=reordered_dup)


def test_fit_entry_points_refuse_misaligned_series_offset():
    """fit, fit_reml, fit_path, fit_ncv, estimate_p, estimate_theta, bind_levels check Series index."""
    X, y, off_arr = _make_poisson_data(n=60, seed=2)
    aligned = pd.Series(off_arr, index=X.index)
    reversed_s = pd.Series(off_arr[::-1], index=X.index[::-1])
    mismatched_s = pd.Series(off_arr, index=np.arange(len(X)))

    for bad in (reversed_s, mismatched_s):
        with pytest.raises(ValueError, match=_INDEX_MSG):
            sg.SuperGLM(family="poisson", terms=["x"]).fit(X, y, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            sg.SuperGLM(family="poisson", terms=[sg.s("x", k=6)]).fit_reml(X, y, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            sg.SuperGLM(
                family="poisson",
                penalty="group_lasso",
                selection_penalty=0.01,
                terms=["x", "z"],
            ).fit_path(X, y, offset=bad, n_lambda=3)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            sg.SuperGLM(family="poisson", terms=[sg.s("x", k=6)]).fit_ncv(X, y, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            sg.SuperGLM(family=sg.families.tweedie(p=1.5), terms=["x"]).estimate_p(X, y, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            sg.SuperGLM(family=sg.families.nb2(theta=1.0), terms=["x"]).estimate_theta(
                X, y, offset=bad
            )
        with pytest.raises(ValueError, match=_INDEX_MSG):
            sg.SuperGLM(family="poisson", terms=[sg.cat("g")]).bind_levels(X, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            sg.SuperGLM(family="poisson", terms=[sg.cat("g"), sg.offset_smooth(k=6)]).fit_reml(
                X, y, offset=bad
            )

    # Aligned Series matches ndarray fit.
    m_arr = sg.SuperGLM(family="poisson", terms=["x"]).fit(X, y, offset=off_arr)
    m_ser = sg.SuperGLM(family="poisson", terms=["x"]).fit(X, y, offset=aligned)
    np.testing.assert_allclose(m_ser.result.beta, m_arr.result.beta, rtol=0, atol=1e-12)


def test_evaluation_and_scoring_entry_points_refuse_misaligned_series_offset():
    """Every evaluation/scoring consumer checks Series index, including when zero-weight rows exist."""
    X, y, off_arr = _make_poisson_data(n=60, seed=3)
    model = sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]).fit(X, y, offset=off_arr)
    model2 = sg.SuperGLM(family="poisson", terms=["x", "z", sg.cat("g")]).fit(X, y, offset=off_arr)

    aligned = pd.Series(off_arr, index=X.index)
    reversed_s = pd.Series(off_arr[::-1], index=X.index[::-1])
    mismatched_s = pd.Series(off_arr, index=np.arange(len(X)))

    # Include zero-weight rows to ensure _retained_glm_rows checks index before slicing.
    weights_with_zero = np.ones(len(X))
    weights_with_zero[0] = 0.0
    weights_with_zero[-1] = 0.0

    routes = {
        "metrics": lambda o: model.metrics(X, y, sample_weight=weights_with_zero, offset=o),
        "actual_expected_table": lambda o: actual_expected_table(
            model, X, y, sample_weight=weights_with_zero, offset=o
        ),
        "glm_residual_rows": lambda o: glm_residual_rows(
            model, X, y, sample_weight=weights_with_zero, offset=o
        ),
        "diagnostics_data_ae": lambda o: model.diagnostics_data(
            "actual_expected", X, y, sample_weight=weights_with_zero, offset=o
        ),
        "diagnostics_data_resid": lambda o: model.diagnostics_data(
            "residuals_fitted", X, y, sample_weight=weights_with_zero, offset=o
        ),
        "offset_check": lambda o: model.offset_check(
            X, y, sample_weight=weights_with_zero, offset=o
        ),
        "as_forecast": lambda o: as_forecast(
            model, X, y, sample_weight=weights_with_zero, offset=o
        ),
        "Forecast.from_model": lambda o: sg.Forecast.from_model(
            model, X, y, sample_weight=weights_with_zero, offset=o
        ),
        "compare_mean": lambda o: sg.compare(
            model, model2, X, y, sample_weight=weights_with_zero, offset=o
        ),
        "compare_crps": lambda o: sg.compare(
            model, model2, X, y, which="crps", sample_weight=weights_with_zero, offset=o
        ),
        "compare_log": lambda o: sg.compare(
            model, model2, X, y, which="log", sample_weight=weights_with_zero, offset=o
        ),
        "crps_by_threshold": lambda o: sg.crps_by_threshold(
            model, X, y, sample_weight=weights_with_zero, offset=o
        ),
        "mean_reliability": lambda o: sg.mean_reliability(
            model, X, y, sample_weight=weights_with_zero, offset=o, n_redraws=5
        ),
        "refit_undo": lambda o: refit_undo(
            model, model2, model, X, sample_weight=weights_with_zero, offset=o
        ),
        "score_test_zi": lambda o: score_test_zi(model, X, y, offset=o),
        "dispersion_test": lambda o: dispersion_test(model, X, y, offset=o),
        "vuong_test": lambda o: vuong_test(model, model2, X, y, offset=o),
    }

    for name, route in routes.items():
        for bad in (reversed_s, mismatched_s):
            with pytest.raises(ValueError, match=_INDEX_MSG):
                route(bad)

    # Aligned Series matches ndarray on metrics and compare.
    m_arr = model.metrics(X, y, sample_weight=weights_with_zero, offset=off_arr)
    m_ser = model.metrics(X, y, sample_weight=weights_with_zero, offset=aligned)
    assert m_ser.deviance == pytest.approx(m_arr.deviance, rel=0, abs=1e-12)
    f_arr = as_forecast(model, X, y, sample_weight=weights_with_zero, offset=off_arr)
    f_ser = as_forecast(model, X, y, sample_weight=weights_with_zero, offset=aligned)
    np.testing.assert_array_equal(f_ser.mean, f_arr.mean)


def test_diagnostics_cv_export_and_postfit_refuse_misaligned_series_offset():
    """CV, drop1, refit_unpenalised, screening, diagnostics, export, random_effects, postfit."""
    X, y, off_arr = _make_poisson_data(n=80, seed=4)
    model = sg.SuperGLM(
        family="poisson",
        terms=[sg.s("x", k=6), sg.s("z", k=6), sg.cat("g")],
    ).fit_reml(X, y, offset=off_arr)

    reversed_s = pd.Series(off_arr[::-1], index=X.index[::-1])
    mismatched_s = pd.Series(off_arr, index=np.arange(len(X)))

    routes = {
        "cross_validate": lambda o: sg.cross_validate(
            sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]),
            X,
            y,
            cv=KFold(n_splits=2),
            offset=o,
        ),
        "drop1": lambda o: model.drop1(X, y, offset=o),
        "refit_unpenalised": lambda o: model.refit_unpenalised(X, y, offset=o),
        "screen_interactions": lambda o: model.screen_interactions(X, y, offset=o),
        "term_importance": lambda o: model.term_importance(X, offset=o),
        "spline_redundancy": lambda o: model.spline_redundancy(X, offset=o),
        "term_drop_refit": lambda o: model.term_drop_diagnostics(X, y, offset=o, mode="refit"),
        "term_drop_holdout": lambda o: model.term_drop_diagnostics(
            X, y, offset=off_arr, mode="holdout", X_val=X, y_val=y, offset_val=o
        ),
        "discretization_impact": lambda o: model.discretization_impact(X, y, offset=o),
        "build_rating_table_payload": lambda o: build_rating_table_payload(
            model, X, y, offset=o, impact_bins=()
        ),
    }

    for name, route in routes.items():
        for bad in (reversed_s, mismatched_s):
            with pytest.raises(ValueError, match=_INDEX_MSG):
                route(bad)

    # random_effects() with explicit X, y, offset
    re_model = sg.SuperGLM(
        family="poisson",
        terms=["x", sg.re("g")],
    ).fit_reml(X, y, offset=off_arr)
    for bad in (reversed_s, mismatched_s):
        with pytest.raises(ValueError, match=_INDEX_MSG):
            re_model.random_effects("g", X=X, y=y, offset=bad)

    # apply_shape_postfit() with identical values but wrong index
    mono_model = sg.SuperGLM(
        family="poisson",
        terms=[sg.s("x", k=6, constraint=sg.Constraint.postfit.increasing), sg.cat("g")],
    ).fit_reml(X, y, offset=off_arr)
    for bad in (reversed_s, mismatched_s):
        with pytest.raises(ValueError, match=_INDEX_MSG):
            mono_model.apply_shape_postfit(X, offset=bad)


def test_editor_session_refuses_misaligned_series_offset():
    """EditorSession split ingestion and refit_with_edited_offset check Series offset index."""
    from superglm.editor import EditorSession

    X, y, off_arr = _make_poisson_data(n=60, seed=6)
    model = sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]).fit(X, y, offset=off_arr)
    aligned = pd.Series(off_arr, index=X.index)
    reversed_s = pd.Series(off_arr[::-1], index=X.index[::-1])
    mismatched_s = pd.Series(off_arr, index=np.arange(len(X)))

    for bad in (reversed_s, mismatched_s):
        with pytest.raises(ValueError, match=_INDEX_MSG):
            EditorSession.from_model(model, validation_data=(X, y, None, bad))
        with pytest.raises(ValueError, match=_INDEX_MSG):
            EditorSession.from_model(model, train_data=(X, y, None, bad))

    session = EditorSession.from_model(model, validation_data=(X, y, None, aligned))
    session.select_levels("g", ["b"]).set_value("g", 1.1)
    for bad in (reversed_s, mismatched_s):
        with pytest.raises(ValueError, match=_INDEX_MSG):
            session.refit_with_edited_offset("g", X=X, y=y, offset=bad)

    refit_arr = session.refit_with_edited_offset("g", X=X, y=y, offset=off_arr)
    refit_ser = session.refit_with_edited_offset("g", X=X, y=y, offset=aligned)
    np.testing.assert_allclose(refit_ser.result.beta, refit_arr.result.beta, rtol=0, atol=1e-12)


@pytest.mark.pins_behaviour
def test_polars_frame_accepts_series_offset_positionally():
    """Pins that Polars DataFrames (which have no index) accept a pandas Series offset by position."""
    X_pd, y, off_arr = _make_poisson_data(n=50, seed=5)
    X_pl = pl.from_pandas(X_pd)
    ser = pd.Series(off_arr, index=np.arange(500, 500 + len(X_pd)))

    m_arr = sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]).fit(X_pl, y, offset=off_arr)
    m_ser = sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]).fit(X_pl, y, offset=ser)
    np.testing.assert_allclose(m_ser.result.beta, m_arr.result.beta, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(
        m_ser.predict(X_pl, offset=ser),
        m_arr.predict(X_pl, offset=off_arr),
    )

    with pytest.raises(ValueError, match="length"):
        m_ser.predict(X_pl, offset=ser.iloc[:-1])
