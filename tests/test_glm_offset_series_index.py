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

    # P3: edited_offset, edited_offset_factor, and stage_structural check explicit offset
    # even for ordinary categorical terms that do not read OFFSET.
    for bad in (reversed_s, mismatched_s):
        with pytest.raises(ValueError, match=_INDEX_MSG):
            session.edited_offset("g", X=X, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            session.edited_offset_factor("g", X=X, offset=bad)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            session.stage_structural("collapse", "g", {"levels": ["a", "b"]}, X=X, offset=bad)


def test_cached_metrics_and_editor_refuse_post_fit_mutated_series_index():
    """Mutating a Series offset index in-place after fit/editor open must still be refused."""
    from superglm.editor import EditorSession
    from superglm.editor.evaluation import EvaluationDataset
    from superglm.editor.metrics import compute_dataset_metrics

    X, y, off_arr = _make_poisson_data(n=60, seed=7)
    s_fit = pd.Series(off_arr, index=X.index)
    model = sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]).fit(X, y, offset=s_fit)

    # Populate metrics cache on the fit's own objects, then mutate s_fit.index in place.
    cached = model.metrics(X, y, offset=s_fit)
    assert np.isfinite(cached.deviance)
    s_fit.index = X.index[::-1]

    with pytest.raises(ValueError, match=_INDEX_MSG):
        model.metrics(X, y, offset=s_fit)
    with pytest.raises(ValueError, match=_INDEX_MSG):
        actual_expected_table(model, X, y, offset=s_fit)
    with pytest.raises(ValueError, match=_INDEX_MSG):
        glm_residual_rows(model, X, y, offset=s_fit)
    with pytest.raises(ValueError, match=_INDEX_MSG):
        model.diagnostics_data("actual_expected", X, y, offset=s_fit)

    # Editor datasets: direct misaligned EvaluationDataset AND in-place mutation after open.
    reversed_s = pd.Series(off_arr[::-1], index=X.index[::-1])
    bad_ds = EvaluationDataset(
        name="validation",
        label="Validation",
        X=X,
        y=y,
        sample_weight=None,
        offset=reversed_s,
    )
    with pytest.raises(ValueError, match=_INDEX_MSG):
        compute_dataset_metrics(model, bad_ds)

    s_train = pd.Series(off_arr, index=X.index)
    s_val = pd.Series(off_arr, index=X.index)
    session = EditorSession.from_model(
        model,
        train_data=(X, y, None, s_train),
        validation_data=(X, y, None, s_val),
    )
    session.select_levels("g", ["b"]).set_value("g", 1.1)

    s_val.sort_index(ascending=False, inplace=True)
    with pytest.raises(ValueError, match=_INDEX_MSG):
        compute_dataset_metrics(model, session._evaluation_data["validation"])

    s_train.sort_index(ascending=False, inplace=True)
    with pytest.raises(ValueError, match=_INDEX_MSG):
        session.refit_with_edited_offset("g")


def test_editor_cv_replay_and_diagnose_with_non_range_aligned_series_offset():
    """Aligned reversed and non-zero-based Series offsets slice positionally in editor CV & Diagnose."""
    from superglm.editor import EditorSession
    from superglm.editor.cv import capture_cv_run, run_cv
    from superglm.editor.diagnose import held_out_worst_rows

    class _NoCancelContext:
        def check(self):
            return None

        def progress(self, phase, **details):
            return None

    for idx in (np.arange(60)[::-1], np.arange(100, 160)):
        X, y, off_arr = _make_poisson_data(n=60, seed=8)
        X.index = idx
        s = pd.Series(off_arr, index=X.index)

        model = sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]).fit(X, y, offset=s)
        cv_res = sg.cross_validate(
            sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]),
            X,
            y,
            cv=KFold(n_splits=2),
            offset=s,
        )
        session = EditorSession.from_model(model, train_data=(X, y, None, s), cv=cv_res)
        session.select_levels("g", ["b"]).set_value("g", 1.1)

        plan = capture_cv_run(session)
        cv_run = run_cv(plan, _NoCancelContext())
        assert len(cv_run.result.fold_scores) == 2
        assert np.isfinite(cv_run.result.fold_scores["deviance"]).all()

        worst = held_out_worst_rows(model, session._evaluation_data["train"], np.arange(0, 20))
        assert worst["rows"]


def test_debug_weights_plot_terms_by_fold_and_dm_builder_refuse_misaligned_series():
    """compare_irls_weights, CVResult.plot_terms_by_fold, and build_design_matrix check Series index."""
    from superglm.debug_weights import compare_irls_weights
    from superglm.dm_builder import build_design_matrix
    from superglm.features.numeric import Numeric

    X, y, off_arr = _make_poisson_data(n=50, seed=9)
    reversed_s = pd.Series(off_arr[::-1], index=X.index[::-1])
    mismatched_s = pd.Series(off_arr, index=np.arange(len(X)))

    model = sg.SuperGLM(family="poisson", terms=["x"]).fit(X, y, offset=off_arr)
    for bad in (reversed_s, mismatched_s):
        with pytest.raises(ValueError, match=_INDEX_MSG):
            compare_irls_weights(model, X, y, offset=bad, max_iter=2)

    cv_res = sg.cross_validate(
        sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]),
        X,
        y,
        cv=KFold(n_splits=2),
        offset=off_arr,
        return_estimators=True,
    )
    for bad in (reversed_s, mismatched_s):
        with pytest.raises(ValueError, match=_INDEX_MSG):
            cv_res.plot_terms_by_fold(X, y=y, offset=bad)

    for bad in (reversed_s, mismatched_s):
        with pytest.raises(ValueError, match=_INDEX_MSG):
            build_design_matrix(
                X,
                y,
                None,
                bad,
                family="poisson",
                link_spec=None,
                specs={"x": Numeric()},
                feature_order=["x"],
                interaction_specs={},
                interaction_order=[],
                pending_interactions=[],
                model_discrete=False,
                n_bins_config=256,
                lambda2=0.0,
                weight_semantics="prior",
            )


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


def test_editor_final_fit_widget_apply_staging_and_persistence_offset_index_guards():
    """Final fit, warm widget cache, apply stats cache, staging override, and artifact validation."""
    from types import SimpleNamespace

    from superglm.editor import EditorSession
    from superglm.editor.apply import statistics_scoring_data
    from superglm.editor.cv import capture_final_fit, run_final_fit
    from superglm.editor.persistence import serialize_validated_model
    from superglm.editor.widget import EditorWidget, InForce

    class _NoCancel:
        def check(self):
            return None

        def progress(self, phase, **details):
            return None

    X, y, off_arr = _make_poisson_data(n=60, seed=11)
    s_train = pd.Series(off_arr, index=X.index)
    s_val = pd.Series(off_arr, index=X.index)
    model = sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]).fit(X, y, offset=s_train)
    session = EditorSession.from_model(
        model,
        train_data=(X, y, None, s_train),
        validation_data=(X, y, None, s_val),
    )
    session.select_levels("g", ["b"]).set_value("g", 1.1)

    # Warm widget cache & apply statistics fingerprint before mutating the Series index.
    widget = EditorWidget(session)
    source = InForce.of(session)
    warm = widget._dataset_metrics_for_evidence(
        "current", model, session._evaluation_data["validation"], source
    )
    assert warm is not None and "deviance" in warm

    req = SimpleNamespace(base_model=model, dataset=session._evaluation_data["train"])
    _, fp_ok = statistics_scoring_data(req)
    assert fp_ok is not None

    # Mutate validation offset index in place -> warm widget cache and persistence reject it.
    s_val.sort_index(ascending=False, inplace=True)
    with pytest.raises(ValueError, match=_INDEX_MSG):
        widget._dataset_metrics_for_evidence(
            "current", model, session._evaluation_data["validation"], source
        )
    with pytest.raises(ValueError, match=_INDEX_MSG):
        serialize_validated_model(model, dataset=session._evaluation_data["validation"])

    # Index-only mutation on training offset invalidates statistics fingerprint & refuses final fit.
    s_train.index = X.index[::-1]
    _, fp_bad = statistics_scoring_data(req)
    assert fp_bad is None
    with pytest.raises(ValueError, match=_INDEX_MSG):
        run_final_fit(capture_final_fit(session), _NoCancel())

    # Valid explicit offset override in stage_structural still succeeds when fallback train offset mutated.
    aligned_override = pd.Series(off_arr, index=X.index)
    session.select_levels("g", ["b", "c"])
    session.stage_structural("collapse", "g", {"levels": ["b", "c"]}, offset=aligned_override)
    assert session.pending


def test_editor_widget_warm_caches_refuse_mutated_offset_index():
    """Warm _free_level_comparison, _unsmoothed_line, _rating_table, and _paired_for_evidence
    caches do not bypass offset-index validation after in-place Series index mutation."""
    from superglm.editor import EditorSession
    from superglm.editor.widget import EditorWidget, InForce

    rng = np.random.default_rng(12)
    n = 160
    index = np.arange(200, 200 + n)
    levels = ["b0", "b1", "b2", "b3", "b4"]
    X = pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "band": rng.choice(levels, size=n),
            "g": rng.choice(["a", "b", "c"], size=n),
        },
        index=index,
    )
    off_arr = rng.normal(0.0, 0.35, size=n)
    eta = -0.2 + 0.3 * X["x"].to_numpy() + off_arr
    y = rng.poisson(np.exp(eta)).astype(float)

    s_train = pd.Series(off_arr, index=X.index)
    s_val = pd.Series(off_arr, index=X.index)
    model = sg.SuperGLM(
        family="poisson",
        terms=[
            sg.s("x", k=6),
            sg.term("band", sg.OrderedCategorical(order=levels, basis=sg.Spline(k=4))),
            sg.cat("g"),
        ],
    ).fit_reml(X, y, offset=s_train)

    session = EditorSession.from_model(
        model,
        train_data=(X, y, None, s_train),
        validation_data=(X, y, None, s_val),
    )
    session.select_levels("g", ["b"]).set_value("g", 1.1)
    widget = EditorWidget(session, mode="notebook")
    try:
        source = InForce.of(session)
        # Warm every widget cache while indices match.
        free_warm = widget._free_level_comparison("band")
        assert "fit_token" in free_warm
        unsmoothed_warm = widget._unsmoothed_line("x")
        assert "fit_token" in unsmoothed_warm
        table_warm = widget._rating_table("g")
        assert table_warm["available"] is True
        edited_model = session.to_model()
        paired_warm = widget._paired_for_evidence(
            edited_model, model, session._evaluation_data["validation"], source
        )
        assert paired_warm is not None

        # Mutate validation offset index in place -> warm _paired_for_evidence refuses.
        s_val.sort_index(ascending=False, inplace=True)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            widget._paired_for_evidence(
                edited_model, model, session._evaluation_data["validation"], source
            )

        # Mutate training offset index in place -> warm comparison curves refuse and
        # warm rating-table preview drops availability to match a fresh widget.
        s_train.sort_index(ascending=False, inplace=True)
        with pytest.raises(ValueError, match=_INDEX_MSG):
            widget._free_level_comparison("band")
        with pytest.raises(ValueError, match=_INDEX_MSG):
            widget._unsmoothed_line("x")

        table_after = widget._rating_table("g")
        assert table_after["available"] is False

        # Restoring the training offset index recovers rating-table preview availability.
        s_train.sort_index(ascending=True, inplace=True)
        table_restored = widget._rating_table("g")
        assert table_restored["available"] is True
    finally:
        widget.close()


def test_editor_diagnose_cache_tracks_train_and_cv_offset_mutation_and_repair():
    """Warm _report('diagnose') suppresses costly rows / fold rankings when train or cv_data
    Series offset index is reversed in place, and recovers them once the index is restored."""
    from superglm.editor import EditorSession
    from superglm.editor.widget import EditorWidget

    X, y, off_arr = _make_poisson_data(n=80, seed=13)
    s_train = pd.Series(off_arr, index=X.index)
    s_cv = pd.Series(off_arr, index=X.index)

    model = sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]).fit(X, y, offset=s_train)
    cv_res = sg.cross_validate(
        sg.SuperGLM(family="poisson", terms=["x", sg.cat("g")]),
        X,
        y,
        cv=KFold(n_splits=2),
        offset=s_cv,
        return_estimators=True,
    )
    session = EditorSession.from_model(
        model,
        train_data=(X, y, None, s_train),
        cv=cv_res,
        cv_data=(X, y, None, s_cv),
    )
    widget = EditorWidget(session, mode="notebook")
    try:
        # Warm diagnose caches while aligned.
        warm = widget._report("diagnose")
        assert warm["fits"][0].get("worst_rows") and len(warm["fits"][0]["worst_rows"]["rows"]) > 0
        assert len(warm["fits"]) == 3
        assert all(f.get("worst_rows") and f["worst_rows"]["rows"] for f in warm["fits"][1:])

        # Repro A: reverse train offset -> model worst_rows suppressed; restore -> recovered.
        s_train.sort_index(ascending=False, inplace=True)
        after_train_rev = widget._report("diagnose")
        assert "worst_rows" not in after_train_rev["fits"][0]

        s_train.sort_index(ascending=True, inplace=True)
        after_train_fix = widget._report("diagnose")
        assert (
            after_train_fix["fits"][0].get("worst_rows")
            and len(after_train_fix["fits"][0]["worst_rows"]["rows"]) > 0
        )

        # Repro B: reverse cv_data offset -> fold worst_rows suppressed; restore -> recovered.
        s_cv.sort_index(ascending=False, inplace=True)
        after_cv_rev = widget._report("diagnose")
        assert not any(f.get("worst_rows") for f in after_cv_rev["fits"][1:])

        s_cv.sort_index(ascending=True, inplace=True)
        after_cv_fix = widget._report("diagnose")
        assert len(after_cv_fix["fits"]) == 3
        assert all(
            f.get("worst_rows") and f["worst_rows"]["rows"] for f in after_cv_fix["fits"][1:]
        )
    finally:
        widget.close()
