"""A jump or a kink in a term of any ``SuperLSS`` parameter.

A typed place is measured against the twin, the same model with the column written by hand, and
a found one against the same model with the place typed.
"""

import pickle

import matplotlib
import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional.model import refit_dense_distributional
from superglm.distributional.solver import change_points
from superglm.editor import EditorSession
from superglm.editor.payloads import session_payload
from tests.test_lss_rating_tables import consume

matplotlib.use("Agg")

C = sg.Constraint.fit
AGES = np.arange(18.0, 48.0)
NAMES = ["age[jump at 25]", "age[kink at 36]"]
FAMILY = sg.NegativeBinomialLS()


@pytest.fixture(scope="module")
def data():
    """Counts whose mean jumps at 25 and bends at 36, and whose theta jumps at 33."""
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"age": rng.choice(AGES, 3000), "other": rng.uniform(0, 1, 3000)})
    mean = np.exp(0.2 - 0.5 * (X.age >= 25) - 0.05 * np.maximum(X.age - 36, 0) + 0.4 * X.other)
    theta = np.exp(0.2 + 0.8 * (X.age >= 33))
    return X, rng.negative_binomial(theta, theta / (theta + mean)).astype(float)


def by_hand(X):
    age = X.age.clip(AGES[0], AGES[-1])  # past its ends a spline holds its boundary value
    return X.assign(
        jump=(X.age >= 25) * 1.0, kink=np.maximum(age - 36, 0), size=(X.age >= 33) * 1.0
    )


def age(**options):
    return sg.s("age", n_knots=6, **options)


def fit(X, y, mean, theta=("other",), method="fit_reml", weight=None, **options):
    model = sg.SuperLSS(FAMILY, FAMILY.mean(*mean), FAMILY.theta(*theta), **options)
    strengths = {"mean:age#wiggle": 50.0, "theta:age#wiggle": 50.0}
    fixed = {"lambdas": strengths} if method == "fit" else {}
    return getattr(model, method)(X, y, sample_weight=weight, **fixed)


def numbers(model):
    table = model.summary().sort_values(["parameter", "term"])
    return [
        *table[["edf", "lambda", "se"]].fillna(0.0).to_numpy().ravel(),
        model.result_.log_likelihood,
    ]


PATHS = pytest.mark.parametrize(
    "options", [{}, {"discrete": True, "n_bins": 8}], ids=["exact", "binned"]
)


@PATHS
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_point_predicts_as_its_column_written_by_hand(data, method, options):
    X, y = data
    pointed = age().jump(at=25).kink(at=36)
    fitted = fit(X, y, [pointed, "other"], [age().jump(at=33)], method, **options)
    twin = fit(by_hand(X), y, [age(), "other", "jump", "kink"], [age(), "size"], method, **options)
    # Both sides of each place, and past both ends.
    seen = [10.0, 18.0, 24.9, np.nextafter(25, 0), 25.0, 32.9, 33.0, 36.0, 37.0, 47.0, 60.0]
    probe = pd.DataFrame({"age": seen, "other": 0.5})
    np.testing.assert_allclose(
        fitted.predict_parameters(probe), twin.predict_parameters(by_hand(probe)), rtol=1e-7
    )
    np.testing.assert_allclose(fitted.result_.log_likelihood, twin.result_.log_likelihood)
    rows, hand = (m.summary().set_index(["parameter", "term"]) for m in (fitted, twin))
    shown = ["edf", "estimate", "se", "statistic", "p_value"]
    for (parameter, name), column in {
        ("mean", NAMES[0]): "jump",
        ("mean", NAMES[1]): "kink",
        ("theta", "age[jump at 33]"): "size",
    }.items():
        np.testing.assert_allclose(
            rows.loc[(parameter, name), shown].astype(float),
            hand.loc[(parameter, column), shown].astype(float),
            rtol=1e-5,
        )


@PATHS
def test_the_fit_is_the_one_with_the_place_typed(data, options):
    X, y = data
    step, turn = sg.change_point(), sg.change_point()

    def fitted(at, end):
        theta = age(constraint=C.flat.below(end) & C.increasing.above(end))
        return fit(X, y, [age().jump(at=at), "other"], [theta], **options)

    found = fitted(step, turn)
    report = found.change_point(step)
    assert (report.position, report.cutoff, report.rules) == (25.0, 7.35, "a jump")
    assert report.candidates == tuple(AGES[1:])
    typed = fitted(25.0, found.change_point(turn).position)
    np.testing.assert_allclose(found.predict_parameters(X), typed.predict_parameters(X), rtol=1e-8)
    np.testing.assert_allclose(numbers(found), numbers(typed), rtol=1e-6)


@pytest.mark.parametrize("rule", [None, C.cap(0.8, 1.25)])
def test_places_are_compared_by_the_log_likelihood_at_one_smoothing(data, rule):
    X, y = data
    rows = {"weight": np.where(X.age >= 30, 20, 1), "weight_semantics": "frequency"}
    point, term = sg.change_point(within=(22, 28)), age(constraint=rule)
    model = fit(X, y, [term.jump(at=point)], **rows)
    report = model.change_point(point)
    (strength,) = fit(X, y, [term], **rows).smoothing_parameters_.values()

    def score(at):
        typed = sg.SuperLSS(
            FAMILY,
            FAMILY.mean(term.jump(at=at)),
            FAMILY.theta("other"),
            weight_semantics="frequency",
        )
        typed.fit(X, y, sample_weight=rows["weight"], lambdas={"mean:age#wiggle": strength})
        return -2.0 * typed._require_fitted().result.penalized_log_likelihood

    scores = np.array([score(at) for at in report.candidates])
    np.testing.assert_allclose(report.criterion, scores - scores.min(), atol=1e-4)
    # A refit looks again, from where the fit ended.
    fitted = model._require_fitted()
    again = refit_dense_distributional(
        fitted, X.assign(age=X.age + 1), y, initial=np.array(fitted.coefficients)
    )
    assert again.fit_state.change_points.positions == {point: 26.0}


def test_where_no_place_fits_the_model_is_the_fit_without_the_point(data, monkeypatch):
    X, y = data
    point = sg.change_point()
    monkeypatch.setattr(change_points._Refits, "at", lambda *_: change_points.Refit("failed"))
    with pytest.warns(UserWarning, match="'mean:age' could be fitted, so this fit leaves out its"):
        model = fit(X, y, [age().jump(at=point)])
    assert model.change_point(point).position is None
    plain = fit(X, y, [age()])
    np.testing.assert_allclose(model.predict_parameters(X), plain.predict_parameters(X))


@pytest.mark.parametrize("at", [25, sg.change_point(within=(22, 30))], ids=["typed", "found"])
def test_a_cap_holds_on_the_curve_and_its_jump_together(data, at):
    X, y = data
    weight = np.random.default_rng(2).integers(1, 4, len(X))
    term = age(constraint=C.cap(0.8, 1.25)).jump(at=at)
    model = sg.SuperLSS(FAMILY, FAMILY.mean(term), FAMILY.theta(), weight_semantics="frequency")
    model.fit_reml(X, y, sample_weight=weight)
    log_mean = np.log(model.predict_parameters(X)["mean"])
    curve = np.exp(log_mean - np.average(log_mean, weights=weight))
    assert (curve.min(), curve.max()) == pytest.approx((0.8, 1.25), abs=0.02)
    assert curve.min() >= 0.8 - 1e-8 and curve.max() <= 1.25 + 1e-8


def test_a_rule_the_jump_breaks_is_refused_and_not_dropped(data):
    with pytest.raises(ValueError, match="convex cannot hold across the jump at 25"):
        fit(*data, [age(constraint=C.convex).jump(at=25)])


@pytest.fixture(scope="module")
def fitted(data):
    X, y = data
    return fit(
        X,
        y,
        [age().jump(at=sg.change_point(within=(22, 28))).kink(at=36), "other"],
        [age().jump(at=33)],
    )


def test_the_summary_says_the_size_of_each_point_and_tests_a_typed_one(fitted):
    table = fitted.summary().set_index(["parameter", "term"]).loc["mean"]
    found, typed = table.loc[NAMES[0]], table.loc[NAMES[1]]
    assert found.estimate < -0.3 and found.se > 0
    assert np.isnan([found.statistic, found["rank"], found.p_value]).all()
    assert not np.isnan([typed.statistic, typed.p_value]).any()
    assert (
        f"At 25, the relativity of the mean just above the jump is {np.exp(found.estimate):.3g} times that just below it"
        in found.note
    )
    assert "At 36, the slope of the log relativity of the mean falls by" in typed.note
    assert "25 is the position that fits best" in table.loc["age"].note


def test_the_curve_has_its_points(fitted, data):
    effect = fitted.term_inference("mean", "age")
    table = fitted.summary().set_index(["parameter", "term"]).loc["mean"]
    assert {np.nextafter(25, 0), 25.0, 36.0} <= set(effect.x)
    assert [(p.kind, p.at, p.size, p.se) for p in effect.points] == [
        (kind, at, table.loc[name].estimate, table.loc[name].se)
        for kind, at, name in zip(("kink", "jump"), (36.0, 25.0), NAMES[::-1])
    ]
    assert [point["found"] for point in effect.to_json()["points"]] == [None, "25"]
    below, on = (np.flatnonzero(effect.x == x)[0] for x in (np.nextafter(25, 0), 25.0))
    assert effect.effect[on] - effect.effect[below] == pytest.approx(effect.points[1].size)
    log_mean = np.log(
        fitted.predict_parameters(pd.DataFrame({"age": effect.x, "other": 0.5}))["mean"]
    )
    assert np.ptp(log_mean - effect.effect) < 1e-9
    # It averages zero over the rows, as a curve without points does.
    assert np.interp(data[0].age, effect.x, effect.effect).mean() == pytest.approx(0, abs=0.01)


@pytest.mark.parametrize("engine", ["matplotlib", "plotly"])
def test_nothing_is_drawn_across_a_jump(fitted, engine):
    figure = fitted.plot("mean", "age", engine=engine)
    if engine == "plotly":
        drawn = [trace.x for trace in figure.data if len(trace.x) > 100]
    else:
        drawn = [line.get_xdata() for line in figure.axes[0].lines if len(line.get_xdata()) > 100]
    assert len(drawn) >= 3
    for x in (np.asarray(x, dtype=float) for x in drawn):
        for stroke in np.split(x, np.flatnonzero(np.isnan(x))):
            above = stroke[~np.isnan(stroke)] >= 25
            assert above.all() or not above.any()
    if engine == "plotly":  # the band left of the jump goes along its top and back
        band = np.asarray(next(trace.x for trace in figure.data if trace.fill == "toself"))
        left = band[: np.flatnonzero(np.isnan(band))[0]]
        np.testing.assert_array_equal(left, left[::-1])


def test_a_saved_model_and_the_rating_tables_predict_alike(fitted, data):
    X, y = data
    loaded = pickle.loads(pickle.dumps(fitted))
    pd.testing.assert_frame_equal(loaded.predict_parameters(X), fitted.predict_parameters(X))
    tables = fitted.rating_table_payload(X)
    assert not tables.omitted
    for table in tables.parameters:
        product, _ = consume(table, X)
        np.testing.assert_allclose(product, fitted.predict_parameters(X)[table.parameter])


def test_the_editor_keeps_the_points(fitted, data):
    X, y = data
    session = EditorSession.from_model(fitted, train_data=(X, y, None))
    shown = session_payload(session)["mean:age"]["points"]
    assert [(point["kind"], point["at"]) for point in shown] == [("kink", 36.0), ("jump", 25.0)]

    def jump(model):
        below, on = np.log(
            model.predict_parameters(
                pd.DataFrame({"age": [np.nextafter(25, 0), 25.0], "other": 0.5})
            )["mean"]
        )
        return on - below

    handle = session.control_points("mean:age")["log_effect"][1]
    edited = session.move_control_point("mean:age", 1, handle + 0.2).to_model()
    assert jump(edited) == pytest.approx(jump(fitted), abs=1e-9)
    drawn = session.terms["mean:age"]
    assert np.isin(X["age"], drawn.x).all()
    with pytest.warns(UserWarning, match="changed by hand"):
        taken = edited.term_inference("mean", "age", simultaneous=False)
    # The spline takes the rest of the drawn curve, as near as its natural ends let it.
    assert np.ptp(np.interp(taken.x, drawn.x, drawn.edited_log_effect) - taken.effect) < 0.15
    drawn = session.smooth("mean:age", strength=0.7).terms["mean:age"]
    before, after = np.interp([np.nextafter(25, 0), 25.0], drawn.x, drawn.edited_log_effect)
    assert jump(session.to_model()) == pytest.approx(after - before, abs=0.1)
    session.stage_structural("basis", "mean:age", {"kind": "ps"})
    session.refit_pending()
    assert jump(session.model.lss) == pytest.approx(jump(fitted), rel=0.2)
