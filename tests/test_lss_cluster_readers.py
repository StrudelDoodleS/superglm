"""NEON: What a ``SuperLSS`` with ``cluster=`` tells and hands on: the summary, warnings, ``diagnose()``,
the Python text, cross-validation, ``compare()``, tail bands and the editor."""

from __future__ import annotations

import contextlib
import io
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from sklearn.model_selection import GroupKFold

import superglm as sg
from superglm._frame import as_eager_frame
from superglm.distributional.rebuild import unfitted_clone
from superglm.editor import edit
from superglm.editor.cv import _stacked_columns
from superglm.editor.lss.refit import lss_refit_with_drafts
from superglm.editor.lss.view import rows_describe_fit
from superglm.editor.widget import _check_signature
from superglm.model import cluster_search
from superglm.model_selection import fold_adapter
from tests._lss_cluster_book import LABELS, _book, _curves, _fit, _fitted, _model, _noise, _same


def test_the_summary_says_what_the_clusters_showed():
    """NEON: a line under each curve, Student's t beside each level, and the figures by parameter."""
    frame, y = _book()
    model = _fit(frame, y, location=[*_curves(), sg.cat("kind")])
    noise, table = _noise(model), model.summary()
    found = table["clusters"]
    assert (found["column"], found["labels"], found["horizon"]) == ("label", LABELS, None)
    names = [state.name for state in model._model.layout.predictors]
    for name, own in zip(names, noise.parameters, strict=True):
        assert found["noise"][name] == own.factors and found["equal_clusters"][name] == own.carried
    text = repr(table)
    factor, equal = (found[key]["scale"]["scale:day#wiggle"] for key in ("noise", "equal_clusters"))
    assert f"noise factor {factor:.1f}x, {equal:.0f} equal clusters" in text
    assert text.count("equal clusters") == 5 and "P>|t|" in text  # Four curves and the foot note.
    levels = model.term_inference("location", "kind", simultaneous=False)
    lines = {each.name: each for each in table._report.parameters[0].lines if each.kind == "value"}
    low, high = (dict(zip(levels.levels, each)) for each in (levels.lower, levels.upper))
    others = [level for level in levels.levels if lines[level].words != "base"]
    assert len(others) == 2
    for level in others:
        assert lines[level].figures[4:] == (f"{low[level]:.3f}", f"{high[level]:.3f}")
    assert lines["Intercept"].figures[3] == f"{table['p_value'].iloc[0]:.3f}"
    assert "clusters" not in table and "clusters" not in model.summary().copy()


def test_a_summary_of_a_robust_covariance_or_without_clusters_has_no_noise_line():
    frame, _, model, plain = _fitted()
    for table in (
        plain.summary(),
        model.summary(covariance=model.sandwich_covariance(frame["label"])),
    ):
        assert "noise factor" not in repr(table)
        with pytest.raises(KeyError):
            table["clusters"]


def test_a_fit_on_few_clusters_names_the_curves_they_carry():
    frame, y = _book(labels=6, rows=40)
    with pytest.warns(UserWarning, match="fewer than 10 equal clusters") as said:
        model = _model().fit_reml(frame, y)
    (text,) = [str(each.message) for each in said if "equal clusters" in str(each.message)]
    carried = {name: n for own in _noise(model).parameters for name, n in own.carried.items()}
    for name, equal in carried.items():
        assert (f"{name!r} ({equal:.1f})" in text) == (0.0 < equal < 10.0)
    assert "'scale:day#wiggle'" in text and "cluster='label'" in text


def test_diagnose_reads_a_settled_search_as_a_normal_end(monkeypatch):
    frame, y, model, _ = _fitted()
    report = model.diagnose()
    assert report.fit_status == "converged_certified"
    assert not [each for each in report.findings if each.priority_tier <= 3]
    assert any("noise measured from the clusters" in said for said in report.coverage)
    monkeypatch.setattr(cluster_search, "_MOST_STEPS", 1)
    with pytest.warns(sg.ConvergenceWarning, match="Refit with fewer basis functions"):
        stopped = _model().fit_reml(frame, y)
    (found, *_) = stopped.diagnose().findings
    assert found.code == "fit.not_converged"
    assert "still changing the smoothing" in found.interpretation
    assert "fewer basis functions" in found.actions[0].question


def test_the_python_text_makes_the_same_model():
    frame, y = _book()
    model = _fit(frame, y, horizon=2)
    names = {"X": frame, "y": y}
    with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("ignore")
        exec(compile(model.to_python(), "<model>", "exec"), names)
    again = names["model"]
    assert (again._cluster, again._horizon) == ("label", 2)
    _same(again, model, rtol=1e-9)


def test_every_fold_is_fitted_with_its_own_clusters():
    frame, y = _book()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = sg.cross_validate(
            _model(), frame, y, cv=GroupKFold(3), groups=frame["label"], return_estimators=True
        )
    train, test = next(GroupKFold(3).split(frame, y, frame["label"]))
    own = _fit(frame.iloc[train], y[train])
    first = found.estimators[0]
    assert _noise(first).labels == len(set(frame["label"].iloc[train]))
    _same(first, own, rtol=1e-9)
    theta = own.predict_parameters(frame.iloc[test]).to_numpy()
    scored = -np.mean(stats.norm.logpdf(y[test], theta[:, 0], theta[:, 1]))
    assert found.fold_scores["nll"].iloc[0] == pytest.approx(scored, rel=1e-9)


def test_the_cluster_column_is_one_that_a_model_reads():
    """NEON: Folds kept for replay, the editor's final fit and its check of the training rows all
    look at the columns a model reads."""
    frame, y, model, plain = _fitted()
    assert "label" in fold_adapter(model).read_columns(as_eager_frame(frame))
    assert "label" not in fold_adapter(plain).read_columns(as_eager_frame(frame))
    view = edit(model, train_data=(frame, y)).model
    assert "label" in _stacked_columns([as_eager_frame(frame)], view)[0]
    splits = [as_eager_frame(frame.astype({"label": kind})) for kind in ("int64", "int32")]
    # NEON: Whole numbers stay whole: as floats, two labels past 2**53 would become one.
    assert _stacked_columns(splits, view)[1]["label"] == "int64"
    rows = SimpleNamespace(X=frame, y=y, sample_weight=None, offset=None, n_obs=len(frame))
    assert rows_describe_fit(model, rows)
    rows.X = frame.assign(label=frame["label"].to_numpy()[::-1])
    assert not rows_describe_fit(model, rows) and rows_describe_fit(plain, rows)


def test_checks_kept_for_a_fit_know_its_clusters():
    """NEON: The same coefficients, given the smoothing, and draws that differ."""
    frame, y, model, _ = _fitted()
    given = dict(model.smoothing_parameters_)
    fits = [
        _fit(frame, y, method="fit", given=given, cluster="label", horizon=h)._model for h in (1, 3)
    ]
    np.testing.assert_array_equal(fits[0].coefficients, fits[1].coefficients)
    assert _check_signature(fits[0]) != _check_signature(fits[1])


def test_compare_scores_the_predictions_of_a_model_with_clusters():
    frame, y, model, plain = _fitted()
    laws = [m.predict_parameters(frame).to_numpy() for m in (model, plain)]
    scores = [-stats.norm.logpdf(y, law[:, 0], law[:, 1]) for law in laws]
    found = sg.compare(model, plain, frame, y, which="log").overall
    assert found["mean_diff"] == pytest.approx(np.mean(scores[0] - scores[1]), rel=1e-9)


def test_the_bands_of_a_tail_by_threshold_are_students_t_on_its_clusters():
    rng = np.random.default_rng(2)
    label = np.repeat(np.arange(LABELS), 40)
    frame = pd.DataFrame({"label": label})
    loss = np.exp(0.6 * rng.standard_normal(LABELS))[label] * rng.pareto(3.0, len(label))
    tail = sg.SuperLSS(sg.GeneralizedParetoLSS(), scale=[], cluster="label")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = sg.threshold_stability(frame, loss, tail=tail, thresholds=[0.3]).table
        above = loss > 0.3
        own = unfitted_clone(tail).fit_reml(frame[above], loss[above] - 0.3)
    link = own._model.layout.predictor("shape").link
    noise, at = _noise(own), own._model.layout.predictor("shape").intercept_index
    eta, error = own.result_.coefficients[at], np.sqrt(own.covariance_[at, at])
    reach = stats.t.ppf(0.975, noise.freedom([at]))
    wanted = [float(link.inverse(np.array([eta + side * reach * error]))[0]) for side in (-1, 1)]
    np.testing.assert_allclose(table[["shape_lower", "shape_upper"]].iloc[0], wanted, rtol=1e-6)
    assert reach > 2.0


def test_the_editor_prices_free_levels_and_refits_with_the_clusters_noise():
    """NEON: Forty weeks of one band each, whose shift is as large as a row's own noise: a week's mean
    varies by 1 + 1/6 where rows alone would give 2/6."""
    rng, week = np.random.default_rng(9), np.repeat(np.arange(40), 6)
    frame = pd.DataFrame({"week": week, "band": week % 6 + 1.0})
    y = rng.standard_normal(40)[week] + rng.standard_normal(len(week))
    band = sg.OrderedCategorical(order=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], basis=sg.Spline(n_knots=3))
    width = {}
    for cluster in (None, "week"):
        model = _model(cluster=cluster, location=[sg.term("band", band)], scale=[])
        model.fit(frame, y, lambdas=1.0)
        session = edit(model, train_data=(frame, y))
        widget = session.widget()
        try:
            overlay = widget._free_level_comparison("location:band")
            shown = session.model.term_inference("location:band", with_se=True)
        finally:
            widget.close()
        width[cluster] = np.mean(np.subtract(overlay["upper"], overlay["lower"])[1:])
        own = model.term_inference("location", "band", simultaneous=False)
        np.testing.assert_allclose(shown.ci_upper_log_effect, own.upper, rtol=1e-9)
        again = lss_refit_with_drafts(
            session.model, {}, X=frame, y=y, sample_weight=None, offsets=None
        )
        assert again._cluster == cluster and (_noise(again) is None) == (cluster is None)
    assert width["week"] / width[None] == pytest.approx(np.sqrt((7 / 6) / (2 / 6)), rel=0.2)
