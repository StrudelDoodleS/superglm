"""What a user reads of a jump or a kink: the table, the summary, plots, rating tables, the editor."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import EditorSession
from superglm.editor.payloads import session_payload
from superglm.export._ppform import extract_ppform
from superglm.export.rating_tables import build_rating_table_payload
from superglm.export.summary import build_summary_export_payload
from superglm.features import points
from tests.test_points import JUMP, KINK, book, by_hand, model

matplotlib.use("Agg")

GRID = np.linspace(20, 78, 400)
NAMES = ["age[jump at 25.3]", "age[kink at 50.7]"]


@pytest.fixture(scope="module")
def data():
    X, y, rows = book(1500)
    return X, y, {"sample_weight": rows["sample_weight"]}


@pytest.fixture(scope="module")
def fitted(data):
    X, y, weight = data
    return model(sg.s("age").jump(at=JUMP).kink(at=KINK), sg.cat("area")).fit_reml(X, y, **weight)


def jump_of(predict):
    """How far the log prediction moves at the jump."""
    below, at = np.log(predict(pd.DataFrame({"age": [np.nextafter(JUMP, 0), JUMP], "area": "A"})))
    return at - below


def test_the_table_has_a_row_for_each_point(data):
    X, y, weight = data
    fitted = model(sg.s("age").jump(at=JUMP).kink(at=KINK)).fit_reml(X, y, **weight)
    twin = model(sg.s("age"), "jump", "kink").fit_reml(by_hand(X), y, **weight)
    rows, hand = ({r.name: r for r in m.summary()._coef_rows} for m in (fitted, twin))
    for name, column in zip(NAMES, ["jump", "kink"], strict=True):
        for field in ("coef", "se", "z", "p", "ci_low", "ci_high"):
            assert getattr(rows[name], field) == pytest.approx(
                getattr(hand[column], field), rel=1e-5
            )
    assert rows["age"].n_params == hand["age"].n_params
    reported = fitted.term_inference("age").points
    assert [(p.kind, p.at) for p in reported] == [("jump", JUMP), ("kink", KINK)]
    expected = [(rows[name].coef, rows[name].se) for name in NAMES]
    np.testing.assert_allclose([(p.size, p.se) for p in reported], expected)


@pytest.mark.parametrize(
    ("kind", "size", "log_link", "sentence"),
    [
        ("jump", np.log(0.695), True, "the relativity just above the jump is 0.695 times that"),
        ("jump", -0.364, False, "the linear predictor just above the jump is 0.364 lower than"),
        ("kink", 0.021, True, "the slope of the log relativity rises by 0.021 per unit."),
        ("kink", -0.021, False, "the slope of the linear predictor falls by 0.021 per unit."),
    ],
)
def test_a_point_in_words(kind, size, log_link, sentence):
    end = " just below it; 25 itself is above." if kind == "jump" else ""
    said = points.TermPoint(kind, 25.0, size, None).sentence(log_link)
    assert said == f"At 25, {sentence}{end}"


@pytest.mark.parametrize("family", ["poisson", "gaussian"])
def test_the_summary_says_the_size_of_each_point(data, family):
    X, y, weight = data
    age = sg.s("age").jump(at=JUMP).kink(at=KINK)
    fitted = sg.SuperGLM(family=family, selection_penalty=0.0, terms=[age]).fit(X, y, **weight)
    reported = fitted.term_inference("age").points
    for summary in (fitted.summary(), fitted.metrics(X, y, **weight).summary()):
        text = " ".join(str(summary).split())
        assert [entry["term"] for entry in summary.to_dict()["points"]] == ["age", "age"]
        for point in reported:
            assert f"age: {point.sentence(log_link=family == 'poisson')}" in text


def test_the_tables_say_a_jump_stays_where_the_curve_is_dropped(data):
    X, y, weight = data
    age = sg.s("age").jump(at=JUMP).kink(at=KINK)
    fitted = sg.SuperGLM(family="poisson", selection_penalty=1e5, terms=[age]).fit(X, y, **weight)
    active = {row.term: row.active for row in build_summary_export_payload(fitted).terms}
    assert active == {"Intercept": True, "age": False, **dict.fromkeys(NAMES, True)}


def test_nothing_is_drawn_across_a_jump(data, fitted):
    X, _, weight = data
    figure = fitted.plot("age", X=X, **weight)
    axes = getattr(figure, "figure", figure).axes[0]
    drawn = [line.get_xdata() for line in axes.lines if len(line.get_xdata()) > 2]
    drawn += [p.vertices[:, 0] for area in axes.collections for p in area.get_paths()]
    traces = fitted.plot(engine="plotly", X=X, **weight).data
    drawn += [trace.x for trace in traces if trace.legendgroup in ("age:line", "age:pw")]
    assert len(drawn) == 9
    for x in drawn:
        x = np.asarray(x, dtype=float)
        for stroke in np.split(x, np.flatnonzero(np.isnan(x))):
            above = stroke[~np.isnan(stroke)] >= JUMP
            assert above.all() or not above.any()
    # The band left of the jump is closed: out along its top and back along its bottom.
    band = np.asarray(next(trace.x for trace in traces if trace.fill == "toself"), dtype=float)
    left = band[: np.flatnonzero(np.isnan(band))[0]]
    np.testing.assert_array_equal(left, left[::-1])
    assert [p["at"] for p in fitted.plot_data("age")["terms"][0]["points"]] == [JUMP, KINK]


@pytest.mark.parametrize("strategy", ["exposure_quantile", "exact"])
def test_a_band_starts_at_every_point(data, strategy):
    X, y, weight = data
    age, area = sg.s("age").jump(at=JUMP).kink(at=KINK), sg.cat("area")
    fitted = model(age, area, sg.interaction(age, area)).fit_reml(X, y, **weight)
    tables = build_rating_table_payload(fitted, X, y, n_bins=30, bin_strategy=strategy, **weight)
    for block in (tables.main_effects[0], tables.interactions[0]):
        starts = block.table.iloc[:, 0].str.split(",").str[0]
        assert {f"[{JUMP}", f"[{KINK}"} <= set(starts)


def test_the_exact_form_has_the_points(fitted):
    x = np.union1d(np.linspace(19, 79, 301), [np.nextafter(JUMP, 0), JUMP, KINK])
    log_prediction = np.log(fitted.predict(pd.DataFrame({"age": x, "area": "B"})))
    exact = extract_ppform(fitted, "age").evaluate(x)
    np.testing.assert_allclose(exact, log_prediction - fitted.result.intercept, atol=1e-9)


def test_the_editor_draws_the_same_exposure_beside_a_point(data, fitted):
    X, y, weight = data
    plain = model(sg.s("age"), sg.cat("area")).fit_reml(X, y, **weight)
    drawn = []
    for each in (fitted, plain):
        session = EditorSession.from_model(each, train_data=(X, y, weight["sample_weight"]))
        exposure = session_payload(session)["age"]["exposure"]
        drawn.append(np.interp(GRID, exposure["x"], exposure["y"]))
    np.testing.assert_allclose(*drawn, rtol=0.05)


def test_an_edit_keeps_the_points(data, fitted):
    X, y, weight = data
    session = EditorSession.from_model(fitted, train_data=(X, y, weight["sample_weight"]))
    shown = session_payload(session)["age"]["points"]
    assert [point["title"] for point in shown] == [f"jump at {JUMP}", f"kink at {KINK}"]
    handle = session.control_points("age")["log_effect"][1]
    edited = session.move_control_point("age", 1, handle + 0.2).to_model()
    assert jump_of(edited.predict) == pytest.approx(jump_of(fitted.predict), abs=1e-9)
    assert set(NAMES) <= {row.name for row in edited.summary()._coef_rows}


@pytest.mark.parametrize(
    ("change", "setting"),
    [("basis", {"kind": "ps"}), ("shape", {"lo": 55.0, "hi": 70.0, "degree": 1})],
)
def test_a_rebuilt_spline_keeps_the_points(data, fitted, change, setting):
    X, y, weight = data
    session = EditorSession.from_model(fitted, train_data=(X, y, weight["sample_weight"]))
    session.stage_structural(change, "age", setting)
    session.refit_pending()
    assert jump_of(session.model.predict) == pytest.approx(jump_of(fitted.predict), rel=0.1)
