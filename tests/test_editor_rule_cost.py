"""One applied rule's cost, measured by private paired refits on the fitted rows."""

import asyncio
import json
import threading
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import gamma

import superglm.editor.rule_cost as rule_cost
import superglm.editor.widget as widget_module
from superglm import Constraint, GammaLS, Spline, SuperGLM, SuperLSS, offset_smooth, s
from superglm.editor import EditorSession
from superglm.editor.errors import EditorValueError
from superglm.editor.notebook import call_asgi
from superglm.editor.rule_cost import rule_cost_job
from superglm.editor.server import create_editor_app
from superglm.editor.widget import EditorWidget


def _rows():
    rng = np.random.default_rng(515)
    x = np.linspace(0, 1, 180)
    X = pd.DataFrame({"x": x, "z": rng.uniform(size=x.size)})
    w = rng.uniform(0.3, 1, x.size)
    offset = 0.1 * np.sin(x)
    y = np.exp(1.0 - 1.8 * x + 0.5 * X.z + offset) * rng.gamma(30.0, 1 / 30.0, x.size)
    return X, y.to_numpy(), w, offset


def _glm(rules):
    return SuperGLM(
        family="poisson",
        spline_penalty=0.1,
        features={"x": Spline(kind="cr", k=5, constraint=rules), "z": Spline(k=5)},
        tol=1e-10,
    )


def _session(method="fit"):
    X, y, w, offset = _rows()
    rules = Constraint.fit.increasing & Constraint.fit.cap(0.8, 1.25)
    model = getattr(_glm(rules), method)(X, y, sample_weight=w, offset=offset)
    return EditorSession.from_model(
        model, train_data=(X, y, w, offset), validation_data=(X, y * 1.2, w, offset)
    )


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_cost_removes_only_the_selected_rule_and_matches_independent_full_fits(method):
    session = _session(method)
    original_model, revision = session.model, session.model_revision
    before = session.terms["x"].edited_log_effect.copy()
    cost = rule_cost_job(session, "x", 0)()
    X, y, w, offset = _rows()
    with_rule = getattr(_glm(Constraint.fit.increasing & Constraint.fit.cap(0.8, 1.25)), method)(
        X, y, sample_weight=w, offset=offset
    )
    without_rule = getattr(_glm(Constraint.fit.cap(0.8, 1.25)), method)(
        X, y, sample_weight=w, offset=offset
    )
    first, second = with_rule.predict(X, offset=offset), without_rule.predict(X, offset=offset)
    unruled = _glm(None).fit(X, y, sample_weight=w, offset=offset)
    assert np.max(np.abs(second - unruled.predict(X, offset=offset))) > 0.1
    for split, response in (("training", y), ("validation", y * 1.2)):
        expected = [
            float(np.sum(w * model._distribution.deviance_unit(response, mu)))
            for model, mu in ((with_rule, first), (without_rule, second))
        ]
        assert cost[split]["deviance"]["with_rule"] == pytest.approx(expected[0], rel=1e-7)
        assert cost[split]["deviance"]["without_rule"] == pytest.approx(expected[1], rel=1e-7)
        assert cost[split]["deviance"]["delta"] == pytest.approx(
            expected[1] - expected[0], rel=1e-7
        )
    affected = np.abs(second - first) > 0.01 * np.abs(first)
    movement = cost["training"]["movement"]
    assert movement["max_absolute"] == pytest.approx(np.max(np.abs(second - first)), rel=1e-7)
    assert movement["affected_exposure"] == pytest.approx(w[affected].sum())
    assert movement["affected_fraction"] == pytest.approx(w[affected].sum() / w.sum())
    assert cost["effective_df"]["delta"] == pytest.approx(
        without_rule.result.effective_df - with_rule.result.effective_df, abs=1e-6
    )
    assert session.model is original_model and session.model_revision == revision
    assert not session.history and not session.pending
    np.testing.assert_array_equal(session.terms["x"].edited_log_effect, before)


@pytest.mark.parametrize("change", ["pending", "edited", "response", "weights", "offset"])
def test_cost_refuses_a_comparison_that_would_describe_other_data_or_unfitted_changes(change):
    session = _session()
    if change == "pending":
        session.stage_structural("rules", "x", {"rules": [], "points": []})
    elif change == "edited":
        session.select_indices("z", [5, 6])
        session.shift("z", 0.2)
    else:
        data = session._evaluation_data["train"]
        field = {"response": "y", "weights": "sample_weight", "offset": "offset"}[change]
        changed = np.array(getattr(data, field), copy=True)
        changed[0] += 0.2
        session._evaluation_data["train"] = replace(data, **{field: changed})
    said = {"pending": "waiting changes", "edited": "hand edits"}.get(change, "not the ones")
    with pytest.raises(EditorValueError, match=said):
        rule_cost_job(session, "x", 0)


def test_cost_needs_training_data_and_a_valid_applied_fit_rule():
    session = _session()
    for index in (-1, 2, True, 0.5):
        with pytest.raises(EditorValueError, match="Pick a rule"):
            rule_cost_job(session, "x", index)
    session.model._fit_X_ref = None
    session.model._fit_y_ref = None
    session._evaluation_data.pop("train")
    with pytest.raises(EditorValueError, match="training data"):
        rule_cost_job(session, "x", 0)


def test_saved_edits_and_postfit_repairs_are_not_fitted_rule_costs():
    session = _session()
    session.select_indices("z", [5, 6])
    session.shift("z", 0.2)
    saved = EditorSession.from_model(session.to_model(), train_data=_rows())
    assert not saved.edited_terms()
    with pytest.raises(EditorValueError, match="hand edits"):
        rule_cost_job(saved, "x", 0)
    X, y, w, offset = _rows()
    model = _glm(Constraint.postfit.increasing).fit(X, y, sample_weight=w, offset=offset)
    repaired = EditorSession.from_model(model, train_data=(X, y, w, offset))
    with pytest.raises(EditorValueError, match="after the fit"):
        rule_cost_job(repaired, "x", 0)


def test_zero_weight_rows_are_left_out_of_prediction_movement_and_exposure():
    session = _session()
    data = session._evaluation_data["validation"]
    # This remote row has no exposure, and must not set the maximum movement.
    X = pd.concat([data.X, pd.DataFrame({"x": [100.0], "z": [-100.0]})], ignore_index=True)
    session._evaluation_data["validation"] = replace(
        data,
        X=X,
        y=np.append(data.y, 0),
        sample_weight=np.append(data.sample_weight, 0),
        offset=np.append(data.offset, 0),
    )
    cost = rule_cost_job(session, "x", 0)()
    assert cost["validation"]["movement"] == cost["training"]["movement"]


def test_nonconverged_comparison_is_disclosed_and_does_not_replace_the_fit(monkeypatch):
    session = _session()
    model = session.model
    # Force the stop flag instead of relying on a BLAS-dependent iteration trajectory.
    monkeypatch.setattr(rule_cost, "_converged", lambda model: False)
    cost = rule_cost_job(session, "x", 0)()
    assert cost["available"]
    assert cost["converged"] == {"with_rule": False, "without_rule": False}
    assert "did not converge" in cost["note"]
    assert session.model is model and not session.history


@pytest.fixture
def ask():
    """``ask(session)`` gives a function that posts to its editor's ``/rule_cost``, and its widget."""
    widgets = []

    def opened(session):
        widgets.append(EditorWidget(session))
        app, token = create_editor_app(widgets[-1]), widgets[-1]._token
        headers = [
            (b"x-superglm-editor-token", token.encode()),
            (b"content-type", b"application/json"),
        ]

        def post(**payload):
            body = json.dumps({"term": "x", "index": 0} | payload).encode()
            status, _, body = asyncio.run(call_asgi(app, "POST", "/rule_cost", headers, body))
            return status, json.loads(body)

        return post, widgets[-1]

    yield opened
    for widget in widgets:
        widget.close()


@pytest.mark.parametrize("change", ["edited", "refit"])
def test_the_route_answers_for_the_model_asked_about_and_off_the_lock(monkeypatch, ask, change):
    session = _session()
    post, widget = ask(session)
    token = widget._state()["in_force"]
    status, stale = post(model_revision=-1, request_sequence=7)
    assert (status, stale["status"], stale["request_sequence"]) == (200, "superseded", 7)
    status, current = post(in_force=token, request_sequence=8)
    assert status == 200 and current["available"]
    assert (current["request_sequence"], current["in_force"]) == (8, token)
    assert post(index=5)[0] == 400

    def moved(*args):
        run = rule_cost_job(*args)

        def finish():
            assert not widget._lock._is_owned()
            result = run()
            if change == "edited":
                session.select_indices("z", [5, 6])
                session.shift("z", 0.2)
            else:
                X, y, w, offset = _rows()
                session.model.fit(X, y * 1.1, sample_weight=w, offset=offset)
            return result

        return finish

    monkeypatch.setattr(widget_module, "rule_cost_job", moved)
    assert post()[1]["status"] == "superseded"


def test_a_comparison_asked_for_again_while_it_runs_is_shared(monkeypatch, ask):
    """Closing the dialog and opening it again fits nothing more."""
    post, widget = ask(_session())
    running, release, runs = threading.Event(), threading.Event(), []
    submit, submitted = widget._rule_costs.submit, threading.Semaphore(0)

    def counted(*args):
        future = submit(*args)
        submitted.release()
        return future

    def held(*args):
        run = rule_cost_job(*args)

        def finish():
            runs.append(1)
            running.set()
            assert release.wait(60)
            return run()

        return finish

    monkeypatch.setattr(widget_module, "rule_cost_job", held)
    monkeypatch.setattr(widget._rule_costs, "submit", counted)
    replies = []
    first = threading.Thread(target=lambda: replies.append(post(request_sequence=1)))
    first.start()
    assert running.wait(60)
    second = threading.Thread(target=lambda: replies.append(post(request_sequence=2)))
    second.start()
    for _ in (first, second):  # both have asked before the run they share may end
        assert submitted.acquire(timeout=60)
    widget._state()  # the editor answers meanwhile
    release.set()
    for thread in (first, second):
        thread.join(60)
    assert len(runs) == 1
    assert sorted(reply["request_sequence"] for _, reply in replies) == [1, 2]
    assert all(reply["available"] for _, reply in replies)


def test_a_model_that_smooths_its_own_offset_is_compared_on_the_offset_given_beside_the_rows():
    """The fit read the offset as a column that ``train_data`` does not hold."""
    X, y, w, _ = _rows()
    offset = np.log(np.random.default_rng(1).uniform(0.2, 1.0, len(X)))

    def fit(rule):
        terms = [s("x", kind="cr", k=5, constraint=rule), offset_smooth(k=5)]
        model = SuperGLM(family="poisson", terms=terms, tol=1e-10)
        return model.fit_reml(X, y * np.exp(offset), sample_weight=w, offset=offset)

    model = fit(Constraint.fit.increasing)
    rows = (X, y * np.exp(offset), w, offset)
    session = EditorSession.from_model(model, train_data=rows)
    moved = rule_cost_job(session, "x", 0)()["training"]["movement"]["max_absolute"]
    apart = fit(None).predict(X, offset=offset) - model.predict(X, offset=offset)
    assert moved == pytest.approx(np.max(np.abs(apart)), rel=1e-6)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_lss_cost_replays_fit_and_reports_likelihood_deviance_and_total_edf(weighted, method):
    """Pins the editor's rule-cost replay for ``SuperLSS`` against two direct fits, one with the fit-time rule and one without."""
    X, y, w, offset = _rows()
    family = GammaLS()
    w, offsets = (w, {"mean": offset}) if weighted else (None, None)

    def declared(rule):
        return SuperLSS(
            family,
            family.mean(s("x", k=5, constraint=rule), offset=offset if weighted else None),
            family.scale(),
        )

    options = {"lambdas": {"mean:x#wiggle": 0.1}, "max_inner_iter": 100, "inner_tol": 1e-9}
    if method == "fit_reml":  # Replay starts from other smoothing strengths and refits the CV.
        options["reml_tol"] = 1e-10
    with_rule = getattr(declared(Constraint.fit.increasing), method)(
        X, y, sample_weight=w, **options
    )
    session = EditorSession.from_model(with_rule, train_data=(X, y, w, offsets))
    cost = rule_cost_job(session, "mean:x", 0)()
    without_rule = getattr(declared(None), method)(X, y, sample_weight=w, **options)
    expected = [
        2 * model.scores(X, y, which=("log",), sample_weight=w, offsets=offsets)["log"].sum()
        for model in (with_rule, without_rule)
    ]
    assert cost["deviance_label"] == "−2 log likelihood"
    assert cost["training"]["deviance"]["delta"] == pytest.approx(
        expected[1] - expected[0], rel=1e-6
    )
    if not weighted:
        for model, side in ((with_rule, "with_rule"), (without_rule, "without_rule")):
            fitted = model.predict_parameters(X)
            shape = 1.0 / fitted["scale"].to_numpy() ** 2  # the scale is the CV
            density = gamma.logpdf(y, shape, scale=fitted["mean"].to_numpy() / shape)
            assert cost["training"]["deviance"][side] == pytest.approx(-2 * density.sum(), rel=1e-6)
    assert cost["validation"] is None
    for model, side in ((with_rule, "with_rule"), (without_rule, "without_rule")):
        edf = model._require_fitted().inference.total_edf
        assert cost["effective_df"][side] == pytest.approx(edf, abs=1e-6)
