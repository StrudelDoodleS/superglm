"""Verify downstream readers of ``SuperLSS`` with ``cluster=``.

Covers summary tables and reports, warnings, ``diagnose()``, ``to_python()``, ``cross_validate()``,
``compare()``, ``curve_check()``, ``threshold_stability()`` and the editor.
"""

from __future__ import annotations

import contextlib
import io
import pickle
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
    """Pin printed noise lines, Student's t level bands and ``summary()["clusters"]`` layout."""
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
    assert model.smoothing_certified_ and model.training_telemetry().smoothing_certified
    assert not [each for each in report.findings if each.priority_tier <= 3]
    assert any("noise measured from the clusters" in said for said in report.coverage)
    monkeypatch.setattr(cluster_search, "_MOST_STEPS", 1)
    with pytest.warns(sg.ConvergenceWarning, match="Refit with fewer basis functions"):
        stopped = _model().fit_reml(frame, y)
    (found, *_) = stopped.diagnose().findings
    assert found.code == "fit.not_converged" and stopped.smoothing_certified_ is False
    assert "still changing the smoothing" in found.interpretation
    assert "fewer basis functions" in found.actions[0].question


def test_blank_rows_of_one_label_are_not_blamed_on_other_terms():
    """Pin that a single-cluster blank-row level cites the cluster rather than term aliasing."""
    frame, y = _book()
    on = (frame["label"] == 0) & (np.arange(len(y)) % 3 == 0)
    curve, frame = sg.s("row", k=5, missing="level"), frame.assign(row=frame["row"].mask(on))
    model = _fit(frame, y, location=[curve], scale=[])
    said = " ".join(model.summary()["note"])
    assert "rests on a single cluster" in said and "already determine" not in said


@pytest.mark.parametrize("kind", ["levels", "line"])
def test_the_printed_blank_level_has_the_tables_test_and_interval(kind):
    """Pin that the printed blank-row level matches the table and ``term_inference()`` df.

    Previously, the printed line inherited 1 df from a neighbouring single-cluster level.
    """
    rng, label = np.random.default_rng(1), np.repeat(np.arange(LABELS), 12)
    blank, far = np.arange(len(label)) % 5 == 0, (label == 0) & (np.arange(len(label)) % 3 == 1)
    if kind == "levels":
        value = np.where(far, 99.0, rng.integers(1, 6, len(label)))
        basis = sg.Spline(n_knots=3)
        order = {"order": [1.0, 2.0, 3.0, 4.0, 5.0], "specials": [99.0], "basis": basis}
        term = sg.OrderedCategorical(**order, missing="level")
    else:
        value = np.where(far, 1.0, 0.7) * rng.random(len(label))
        term = sg.Piecewise(breaks=[0.3, 0.7], missing="level")
    frame = pd.DataFrame({"label": label, "value": np.where(blank, np.nan, value)})
    y = blank + 0.5 * rng.standard_normal(LABELS)[label] + rng.standard_normal(len(label))
    model = _fit(frame, y, location=[sg.term("value", term)], scale=[])
    table, its = model.summary(), model.term_inference("location", "value").missing
    (row,) = np.flatnonzero(table["term"] == "value[(missing)]")
    line = {each.name: each for each in table._report.parameters[0].lines}["(missing)"]
    assert line.figures[4:] == (f"{its.ci_lower:.3f}", f"{its.ci_upper:.3f}")
    p = table["p_value"].iloc[row]
    assert line.figures[3] == ("<0.001" if p < 0.001 else f"{p:.3f}")


def test_a_broken_lines_points_take_the_labels_behind_their_own_knots():
    """Pin per-knot and variance-weighted intermediate df on a ``Piecewise`` term vs ``SuperGLM``.

    Previously, three clusters past the final interior knot pulled the whole curve down to 2 df.
    """
    rng, label = np.random.default_rng(7), np.repeat(np.arange(LABELS), 12)
    x = np.where(label < 3, rng.uniform(0.0, 1.0, len(label)), rng.uniform(0.0, 0.7, len(label)))
    frame, y = pd.DataFrame({"label": label, "x": x}), x + 0.5 * rng.standard_normal(LABELS)[label]
    y, line = (
        y + 0.5 * rng.standard_normal(len(label)),
        sg.term("x", sg.Piecewise(breaks=[0.3, 0.7])),
    )
    its = _fit(frame, y, location=[line], scale=[]).term_inference("location", "x")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        glm = sg.SuperGLM(family="gaussian", terms=[line], cluster="label").fit_reml(frame, y)
    own = glm.term_inference("x")
    with np.errstate(invalid="ignore"):
        reach = (its.upper - its.effect) / its.se
        knots = (np.log(own.ci_upper) - own.log_relativity) / own.se_log_relativity
    np.testing.assert_allclose(reach[[0, -1]], knots[[0, -1]], rtol=1e-6)
    before, after = (its.x > 0.31) & (its.x < 0.7), its.x > 0.7
    np.testing.assert_allclose(reach[before], knots[2], rtol=0.01)
    assert reach[after][0] < 1.1 * knots[2]  # From one knot's to the other's without a step.
    assert np.max(reach[after]) <= knots[3] * (1 + 1e-9)


@pytest.mark.parametrize("horizon", [None, 2])
def test_curve_check_reads_the_clusters_of_the_fit_as_superglm_does(horizon):
    """Pin that ``curve_check()`` uses the fit's clusters and prompts once unpickled."""
    rng, label = np.random.default_rng(11), np.repeat(np.arange(80), 8)
    frame = pd.DataFrame({"label": label, "day": rng.random(80)[label]})
    y = rng.poisson(np.exp(1.0 + 0.8 * rng.standard_normal(80)[label])).astype(float)
    weight, curve = np.where(np.arange(len(y)) % 7, 1.0, 0.0), sg.s("day", n_knots=3)
    options = {"cluster": "label", "horizon": horizon}
    model = sg.SuperLSS(sg.PoissonLS(), mean=[curve], **options)
    model.fit_reml(frame, y, sample_weight=weight)
    glm = sg.SuperGLM(family="poisson", terms=[curve], **options)
    glm.fit_reml(frame, y, sample_weight=weight)
    found, wanted = model.curve_check(), glm.curve_check()
    columns = ["saves", "saves_se"]
    np.testing.assert_allclose(found[columns], wanted[columns], rtol=1e-3)
    assert np.isfinite(found["saves"][0]) and found["note"][0] == wanted["note"][0]
    restored, runs = pickle.loads(pickle.dumps(model)), 1 if horizon is None else 2 * horizon
    with pytest.raises(RuntimeError, match="Pass cluster=") as said:
        restored.curve_check()
    assert (f"every run of {runs} consecutive labels" in str(said.value)) == (horizon is not None)
    np.testing.assert_allclose(restored.curve_check(cluster=label // runs)[columns], found[columns])


def test_a_wider_interval_leaves_the_mean_and_the_draws_as_they_are():
    """Pin that stretched Student's t draws blank only ``lower`` and ``upper`` outside link domain.

    Previously, an out-of-domain stretched draw also blanked the unstretched mean, sd and draws.
    """
    rng, label = np.random.default_rng(9), np.repeat(np.arange(4), 30)
    x = rng.uniform(0.0, 1.0, len(label))
    root = np.maximum(0.5 + 0.8 * x + 0.12 * rng.standard_normal(4)[label], 0.25)
    y, law = rng.gamma(10.0, root**-2.0 / 10.0), sg.GammaLS()
    mean = law.mean("x", link=sg.PowerLink(-0.5))
    model = sg.SuperLSS(law, mean, scale=[], cluster="label")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(pd.DataFrame({"label": label, "x": x}), y)
    rows, draws = pd.DataFrame({"x": [-0.4, 0.5]}), model.posterior_draws(1000, seed=42)
    ask = {"draws": draws, "return_draws": True}
    narrow, kept = model.posterior_bounds(rows, ("parameter", "mean"), level=0.5, **ask)
    with pytest.warns(UserWarning, match="ends are NaN"):
        wide, again = model.posterior_bounds(rows, ("parameter", "mean"), level=0.95, **ask)
    np.testing.assert_array_equal(wide[["mean", "sd"]], narrow[["mean", "sd"]])
    np.testing.assert_array_equal(again, kept)
    assert np.isnan(wide["lower"][0]) and np.all(np.isfinite(wide.iloc[1])) and np.all(kept > 0.0)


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
    """Pin that fold adapters, editor stacking and row checks preserve the ``cluster`` column."""
    frame, y, model, plain = _fitted()
    assert "label" in fold_adapter(model).read_columns(as_eager_frame(frame))
    assert "label" not in fold_adapter(plain).read_columns(as_eager_frame(frame))
    view = edit(model, train_data=(frame, y)).model
    assert "label" in _stacked_columns([as_eager_frame(frame)], view)[0]
    splits = [as_eager_frame(frame.astype({"label": kind})) for kind in ("int64", "int32")]
    # Keep integer cluster labels as int64 so values above 2**53 do not collide under float64.
    assert _stacked_columns(splits, view)[1]["label"] == "int64"
    rows = SimpleNamespace(X=frame, y=y, sample_weight=None, offset=None, n_obs=len(frame))
    assert rows_describe_fit(model, rows)
    rows.X = frame.assign(label=frame["label"].to_numpy()[::-1])
    assert not rows_describe_fit(model, rows) and rows_describe_fit(plain, rows)


def test_checks_kept_for_a_fit_know_its_clusters():
    """Pin that editor check cache keys separate equal-coefficient fits with distinct horizons."""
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
    """Pin that editor free-level bands and refits preserve ``cluster=`` and widen bands."""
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
