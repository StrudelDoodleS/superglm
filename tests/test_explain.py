"""``explain()`` and ``reference_row()`` on both model classes: the steps give ``predict`` back."""

import functools
import io
import json
import logging
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy import special

import superglm as sg
from superglm.distributional.families.gaussian import LowerBoundedLogLink
from superglm.editor import EditorSession
from superglm.inference.explanation import axis_marks
from tests._lss_editor_fixtures import EXAMPLE_FAMILIES, scalar_family_case

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
U = 2.0**-53
RNG = np.random.default_rng(11)
N = 400
X = pd.DataFrame(
    {
        "a": RNG.uniform(0.0, 10.0, N),
        "b": RNG.uniform(-1.0, 1.0, N),
        "g": RNG.choice(["u", "v", "w"], N, p=[0.5, 0.3, 0.2]),
        "h": RNG.choice(["p", "q"], N),
        "site": RNG.choice([f"s{i}" for i in range(8)], N),
        "one": "only",
        "code": RNG.choice([1, 2, 7], N, p=[0.2, 0.5, 0.3]),
        "off": RNG.uniform(-0.5, 0.5, N),
        "off2": RNG.uniform(-0.2, 0.2, N),
    }
)
ETA = 0.8 + 0.3 * np.sin(X.a) + 0.4 * X.b * (X.g == "v") + 0.5 * (X.h == "q") * (X.g == "u")
COUNT = RNG.poisson(np.exp(ETA + X.off)).astype(float)
AMOUNT = np.exp(ETA).to_numpy() * RNG.gamma(4.0, 0.25, N)
NOISE = RNG.normal(0.0, 0.3, N)
CHANCE = RNG.uniform(size=N)
OFF = X.off.to_numpy()
BLANK = X.assign(
    a=X.a.where(np.arange(N) % 11 != 0), g=X.g.where(np.arange(N) % 13 != 0).astype(object)
)

a, b, g, h = sg.s("a", k=6), sg.s("b", k=5), sg.cat("g"), sg.cat("h")
number = sg.term("b", sg.Numeric())
blank_a, blank_g = sg.s("a", k=6, missing="level"), sg.cat("g", missing="average")
TERMS = {
    "curve by level": [a, g, sg.interaction(a, g)],
    "two pairs share a factor": [a, g, h, sg.interaction(a, g), sg.interaction(g, h)],
    "slope by level": [number, g, sg.interaction(number, g)],
    "surface": [a, b, sg.ti("a", "b")],
    "factor smooth": [b, sg.interaction(sg.FactorSmooth("a", group="g", basis="fs", k=5))],
    "random effects": [a, sg.re("site"), sg.re("one")],
    "capped and held": [
        sg.s("a", k=6, constraint=sg.Constraint.fit.flat.within(4.0, 6.0)),
        sg.s("b", k=6, constraint=sg.Constraint.fit.cap(0.9, 1.1)),
    ],
    "numbers read as levels": [a, sg.cat("code")],
}


@functools.cache
def glm(terms="curve by level", family="poisson", link=None, offset=False, smooth_offset=False):
    extra = [sg.offset_smooth(k=5)] if smooth_offset else []
    model = sg.SuperGLM(
        family=family, link=link, terms=[*TERMS[terms], *extra], selection_penalty=0.0
    )
    y = {"poisson": COUNT, "gamma": AMOUNT, "gaussian": ETA + NOISE, "binomial": CHANCE < 0.4}
    return model.fit_reml(X, np.asarray(y[family], float), offset=OFF if offset else None)


@functools.cache
def lss(terms="curve by level", offset=None):
    extra = [] if offset is None else [sg.offset(list(offset) if offset != "array" else OFF)]
    extra += [sg.offset_smooth(k=5)] if offset == ("off",) else []
    model = sg.SuperLSS(sg.GammaLS(), mean=[*TERMS[terms], *extra], scale=[b, g])
    return model.fit_reml(X, AMOUNT)


@functools.cache
def blanks(cls):
    terms = [blank_a, blank_g, sg.interaction(blank_a, blank_g)]
    if cls == "glm":
        return sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0.0).fit_reml(
            BLANK, COUNT
        )
    return sg.SuperLSS(sg.GammaLS(), mean=terms, scale=[b]).fit_reml(BLANK, AMOUNT)


def reloaded(model):
    file = io.BytesIO()
    joblib.dump(model, file)
    file.seek(0)
    return joblib.load(file)


def framed(values, model):
    return values if isinstance(values, pd.DataFrame) else pd.DataFrame({"mean": values})


def assert_adds_up(model, rows, own=None, its=None, reference=None):
    """Each parameter's steps add up to the link-scale difference, and land on the prediction."""
    own, its = own or {}, its or {}
    reference = model.reference_row(rows) if reference is None else reference
    found = model.explain(rows, reference=reference, **own, **its)
    link = framed(model.predict_link(rows, **own), model)
    change = framed(model.predict_link(rows, reference=reference, **own, **its), model)
    predict = model.predict_parameters if isinstance(model, sg.SuperLSS) else model.predict
    values = framed(predict(rows, **own), model)
    assert [part.name for part in found.parameters] == list(link)
    for part in found.parameters:
        total = sum(part.moves.values(), np.zeros(len(rows)))
        size = 1.0 + np.abs(link[part.name]).max()
        np.testing.assert_allclose(total, change[part.name], rtol=0.0, atol=1e3 * U * size)
        landed = part.natural(part.start + total)
        np.testing.assert_allclose(landed, values[part.name], rtol=1e-9)
    return found


@pytest.mark.parametrize("terms", TERMS)
@pytest.mark.parametrize("make", [glm, lss])
def test_the_steps_add_up_for_every_kind_of_term(make, terms):
    found = assert_adds_up(make(terms), X, reference=X.iloc[3])
    # A pair's extra needs both inputs to change.
    for (first, second), move in ((k, m) for k, m in found.parameters[0].moves.items() if k[1:]):
        same = (found.rows[first] == found.reference[first][0]) | (
            found.rows[second] == found.reference[second][0]
        )
        assert same.any() and not move[same].any() and move[~same].any()


GLM_LINKS = [
    ("gaussian", "identity"),
    ("gaussian", "log"),
    ("poisson", "sqrt"),
    ("gamma", "inverse"),
    ("binomial", "logit"),
    ("binomial", "probit"),
    ("binomial", "cloglog"),
]


@pytest.mark.parametrize("family, link", GLM_LINKS)
def test_the_steps_give_predict_back_on_every_link(family, link):
    assert_adds_up(glm(family=family, link=link), X)


@pytest.mark.parametrize("name", EXAMPLE_FAMILIES)
def test_the_steps_give_every_parameter_back_for_every_family(name):
    case = scalar_family_case(name, compact=True)
    assert_adds_up(case.model, case.X)


def test_the_steps_give_every_class_back():
    y = np.where(CHANCE < 0.3, "car", np.where(CHANCE < 0.7, "bus", "walk"))
    model = sg.SuperLSS(sg.MultinomialLSS(("walk", "bus", "car"), reference="walk"), bus=[a, g])
    found = assert_adds_up(model.fit_reml(X, y), X)
    assert [part.name for part in found.parameters] == ["bus", "car"]


def test_blanks_unseen_levels_and_a_reloaded_model_add_up():
    new = X.assign(site=X.site.where(X.index > 20, "never seen"))
    for make in (glm, lss):
        with pytest.warns(UserWarning, match="never seen"):
            assert_adds_up(make("random effects"), new)
    for cls in ("glm", "lss"):
        assert_adds_up(blanks(cls), BLANK)
        assert_adds_up(blanks(cls), BLANK, reference=BLANK.iloc[[0]])  # A blank to start from.
    for model in (glm(), lss()):
        again = reloaded(model).explain(X, reference=X.iloc[3]).parameters[0].moves
        for key, move in model.explain(X, reference=X.iloc[3]).parameters[0].moves.items():
            np.testing.assert_array_equal(again[key], move)


def test_an_offset_moves_only_from_a_reference_offset():
    """Without one the reference takes the row's, as in ``term_contributions``."""
    model, offset = glm(offset=True), ("(offset)",)
    plain = assert_adds_up(model, X, {"offset": OFF})
    assert offset not in plain.parameters[0].moves
    given = assert_adds_up(model, X, {"offset": OFF}, {"reference_offset": 0.1})
    np.testing.assert_allclose(given.parameters[0].moves[offset], OFF - 0.1, atol=1e-15)
    assert "Offset" in list(given.table().input)
    # A smooth of the offset moves with it: one input, one step.
    model = glm(offset=True, smooth_offset=True)
    own, its = {"offset": OFF}, {"reference_offset": 0.1}
    step = assert_adds_up(model, X, own, its).parameters[0].moves[offset]
    parts = model.term_contributions(X, OFF, reference=model.reference_row(X), **its)
    np.testing.assert_allclose(step, parts["(offset)"] + parts["Offset"], atol=1e-12)


def test_offset_columns_and_arrays_of_a_superlss():
    model, offset = lss(offset=("off", "off2")), ("(offset)",)
    reference = model.reference_row(X)
    found = assert_adds_up(model, X)
    moved = X.off + X.off2 - reference.off[0] - reference.off2[0]
    np.testing.assert_allclose(found.parameters[0].moves[offset], moved, atol=1e-15)
    assert offset not in found.parameters[1].moves
    without = assert_adds_up(model, X, reference=reference.drop(columns=["off", "off2"]))
    assert offset not in without.parameters[0].moves
    array = {"offsets": {"mean": OFF}}
    found = assert_adds_up(lss(offset="array"), X, array, {"reference_offsets": {"mean": 0.1}})
    np.testing.assert_allclose(found.parameters[0].moves[offset], OFF - 0.1, atol=1e-15)
    smooth = assert_adds_up(lss(offset=("off",)), X)  # Its column moves the offset and the curve.
    assert offset not in smooth.parameters[0].moves
    assert ("off",) in smooth.parameters[0].moves


def test_a_pair_gets_what_its_two_inputs_add_only_together():
    """Against the model's own two-way table of predictions, worked out by hand."""
    model = glm("two pairs share a factor")
    levels, others = ["u", "v", "w"], ["p", "q"]
    cells = pd.MultiIndex.from_product([levels, others], names=["g", "h"]).to_frame(index=False)
    table = np.log(model.predict(cells.assign(a=5.0))).reshape(3, 2)
    table = pd.DataFrame(table, index=levels, columns=others)
    row = pd.DataFrame({"a": [5.0], "g": ["u"], "h": ["q"]})
    steps = model.explain(row, reference={"a": 5.0, "g": "v", "h": "p"}).table()
    steps = steps.set_index("input").move
    one, two = table.loc["u", "p"] - table.loc["v", "p"], table.loc["v", "q"] - table.loc["v", "p"]
    extra = table.loc["u", "q"] - table.loc["v", "p"] - one - two
    assert abs(extra) > 0.05
    np.testing.assert_allclose(steps[["g", "h", "g × h"]], [one, two, extra], atol=1e-12)
    assert steps["a"] == steps["a × g"] == 0.0


def test_the_base_level_and_the_order_of_levels_move_no_step():
    def steps(rows, base):
        g, h = sg.cat("g", base=base), sg.cat("h")
        model = sg.SuperGLM(
            family="gaussian", terms=[g, h, sg.interaction(g, h)], selection_penalty=0.0
        )
        found = model.fit(rows, AMOUNT).explain(rows, reference={"g": "v", "h": "p"})
        return found.parameters[0].moves

    first = steps(X, "u")
    turned = X.assign(g=pd.Categorical(X.g, categories=["w", "v", "u"]))
    for other in (steps(X, "w"), steps(turned, "first")):
        assert list(other) == list(first)
        for key, move in first.items():
            np.testing.assert_allclose(other[key], move, atol=1e-9)


@pytest.mark.parametrize("make", [glm, lss])
def test_one_row_gets_the_steps_it_gets_among_many(make):
    model = make("two pairs share a factor")
    reference = model.reference_row(X)
    many = model.explain(X, reference=reference)
    for row in (0, 7):
        one = model.explain(X.iloc[[row]], reference=reference)
        for part in one.parameters:
            pd.testing.assert_frame_equal(
                one.table(0, part.name), many.table(row, part.name), check_exact=False, atol=1e-13
            )


def test_steps_are_listed_largest_first_with_a_pair_after_its_later_input():
    found = glm("two pairs share a factor").explain(X, reference=X.iloc[3])
    for row in range(20):
        steps = found.table(row)
        single = ~steps.input.str.contains("×")
        assert steps.move[single].abs().is_monotonic_decreasing
        places = {name: at for at, name in steps.input.items()}
        for name in steps.input[~single]:
            between = steps.input[max(places[c] for c in name.split(" × ")) + 1 : places[name]]
            assert between.str.contains("×").all()
        np.testing.assert_allclose(steps.before[1:], steps.after[:-1], rtol=1e-12)


def test_the_reference_row():
    days = pd.date_range("2026-01-01", periods=7).repeat([1, 3, 1, 1, 1, 1, 1])
    rows = pd.DataFrame(
        {
            "a": [1.0, 2.0, np.nan, 4.0, 9.0, 3.0, 3.5, 5.0, 6.0],
            "code": [7, 7, 7, 2, 2, 2, 1, 1, 9],  # 2 ties with 7; 9 was never fitted.
            "g": ["w", "w", None, "u", "w", "v", "new", "new", "new"],
        }
    )
    terms = [sg.s("a", k=6, missing="average"), sg.cat("code"), sg.cat("g")]
    fitted = sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0.0).fit_reml(X, COUNT)
    row = fitted.reference_row(rows)
    assert row.to_dict("list") == {"a": [3.75], "code": [2], "g": ["w"]}
    dated = X.assign(day=pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(N) % 50, unit="D"))
    dated = sg.SuperGLM(family="poisson", terms=[sg.s("day", k=5)], selection_penalty=0.0).fit_reml(
        dated, COUNT
    )
    assert dated.reference_row(pd.DataFrame({"day": days})).day[0] == days[4]
    with pytest.raises(ValueError, match="missing required columns"):
        fitted.reference_row(rows.drop(columns="g"))


@pytest.mark.parametrize("missing", ["level", "average"])
@pytest.mark.parametrize("kind", ["number", "date", "label"])
def test_the_reference_of_an_all_blank_column_is_a_blank_where_its_term_reads_blanks(kind, missing):
    day = pd.Timestamp("2026-01-01") + pd.to_timedelta(np.arange(N) % 50, unit="D")
    values = {"number": X.a, "date": pd.Series(day), "label": X.g.astype(object)}[kind]
    rows = pd.DataFrame({"v": values.where(np.arange(N) % 11 != 0), "h": X.h})
    term = functools.partial(sg.cat, "v") if kind == "label" else functools.partial(sg.s, "v", k=5)
    model = sg.SuperGLM(
        family="poisson", terms=[term(missing=missing), sg.cat("h")], selection_penalty=0.0
    ).fit_reml(rows, COUNT)
    blank = rows.assign(v=rows.v[:0].reindex(rows.index))
    row = model.reference_row(blank)
    assert row.v.isna().all()
    assert model.predict(row)[0] == model.predict(blank[blank.h == row.h[0]])[0]


@pytest.mark.pins_behaviour
def test_the_reference_row_refuses_a_blank_column_its_term_cannot_read():
    """Pins that a column of blanks is still refused where a term on it does not accept blanks."""
    model = sg.SuperGLM(family="poisson", terms=[a], selection_penalty=0.0).fit(X, COUNT)
    with pytest.raises(ValueError, match="no non-missing values"):
        model.reference_row(X.assign(a=np.nan))


def test_the_reference_row_of_a_duration():
    rows = pd.DataFrame({"wait": pd.to_timedelta(np.arange(N) % 51, unit="D")})
    model = sg.SuperGLM(family="poisson", terms=[sg.s("wait", k=5)], selection_penalty=0.0)
    reference = model.fit_reml(rows, COUNT).reference_row(rows)
    lower = rows.wait.sort_values(ignore_index=True)[(N - 1) // 2]
    assert reference.wait[0] == lower  # Never between the two middle ones, which can overflow.
    assert_adds_up(model, rows, reference=reference)


def test_an_undetermined_step_is_drawn_even_when_it_moves_nothing():
    """The step is a level read at the base; whether its move is 0 is no reason to hide it."""
    model = sg.SuperGLM(
        family="gaussian", terms=[sg.cat("g", base="u", unseen="base"), h], selection_penalty=0.0
    ).fit(X, AMOUNT)
    with pytest.warns(UserWarning):
        found = model.explain(
            pd.DataFrame({"g": ["new"], "h": ["p"]}), reference={"g": "u", "h": "p"}
        )
    assert found.table().move.tolist() == [0.0, 0.0]
    assert found.table().set_index("input").settled.to_dict() == {"g": False, "h": True}
    said = texts(found.plot())
    assert "not settled by the training rows" in said and "so no bar: h." in said
    with pytest.warns(UserWarning):
        many = model.explain(
            X[["g", "h"]].assign(g=["new"] * 3 + ["u"] * (N - 3)), reference=X.iloc[0]
        )
    assert "Not settled by the training rows, left out of the middle 90%: g (3 rows)." in texts(
        many.plot()
    )


def test_an_unsettled_step_is_left_out_of_the_middle_90_percent():
    """Every third row has a level never seen, read at a base far above the other levels."""
    levels = {"u": 3.0, "v": 1.0, "w": 1.5}
    model = sg.SuperGLM(
        family="gaussian", terms=[sg.cat("g", base="u", unseen="base")], selection_penalty=0.0
    ).fit(X, X.g.map(levels) + NOISE)
    rows = pd.DataFrame({"g": ["new", "v", "w"] * 50})
    with pytest.warns(UserWarning):
        figure = model.explain(rows, reference={"g": "v"}).plot()
    (side,) = (t.get_text() for t in figure.axes[0].texts if " to " in t.get_text())
    low, high = map(read, side.split(" to "))
    assert low == 0.0 and high == pytest.approx(0.5, abs=0.15)
    assert "left out of the middle 90%: g (50 rows)." in texts(figure)


def test_a_pair_is_settled_where_one_input_is_the_reference_s():
    kept = ~((X.g == "u") & (X.h == "q"))
    model = sg.SuperGLM(
        family="gaussian", terms=[g, h, sg.interaction(g, h)], selection_penalty=0.0
    ).fit(X[kept], AMOUNT[kept])
    with pytest.warns(UserWarning):
        steps = model.explain(
            pd.DataFrame({"g": ["u"], "h": ["q"]}), reference={"g": "v", "h": "q"}
        ).table()
    steps = steps.set_index("input")
    assert steps.settled.to_dict() == {"g": False, "h": True, "g × h": True}
    assert steps.move["g × h"] == 0.0


def test_an_undetermined_step_is_marked_in_its_own_parameter_only():
    kept = ~((X.g == "u") & (X.h == "q"))
    terms = [g, h, sg.interaction(g, h)]
    model = sg.SuperLSS(sg.GammaLS(), mean=terms, scale=[g, h]).fit(X[kept], AMOUNT[kept])
    row = pd.DataFrame({"g": ["u"], "h": ["q"]})
    with pytest.warns(sg.NonEstimablePredictionWarning):
        found = model.explain(row, reference={"g": "v", "h": "p"})
    assert found.table().set_index("input").settled.to_dict() == {
        "g": True,
        "h": True,
        "g × h": False,
    }
    assert found.table(parameter="scale").settled.all()
    # From ("v", "q"), moving g alone enters the empty cell in the mean and not in the scale.
    with pytest.warns(sg.NonEstimablePredictionWarning):
        across = model.explain(row, reference={"g": "v", "h": "q"})
    settled = [across.table(parameter=p).set_index("input").settled["g"] for p in ("mean", "scale")]
    assert settled == [False, True]
    assert "not settled by the training rows" in texts(found.plot())


def test_a_splice_is_refused_by_name():
    splice = sg.Splice(sg.LogNormalLS(), threshold=3.0, terms=["a"])
    with pytest.raises(NotImplementedError, match="Splice.*splice.body_"):
        splice.explain(X, reference=X.iloc[0])


@pytest.mark.parametrize("make", [glm, lss])
def test_the_json_reads_back(make):
    found = make().explain(X.iloc[:5], reference=X.iloc[7])
    read = json.loads(json.dumps(found.to_json(), allow_nan=False))
    assert [row["g"] for row in read["rows"]] == list(X.g[:5])
    assert read["edited"] == []
    for part, kept in zip(read["parameters"], found.parameters, strict=True):
        steps = [step for step in read["moves"] if step["parameter"] == part["name"]]
        total = np.sum([step["move"] for step in steps], axis=0) + part["start"]
        link = framed(make().predict_link(X.iloc[:5]), None)[part["name"]]
        np.testing.assert_allclose(total, link, atol=1e-12)
        assert [tuple(step["inputs"]) for step in steps] == list(kept.moves)
        assert all(step["settled"] == [True] * 5 for step in steps)


def test_the_json_says_which_rows_are_settled():
    model = sg.SuperGLM(
        family="gaussian", terms=[sg.cat("g", base="u", unseen="base"), h], selection_penalty=0.0
    ).fit(X, AMOUNT)
    rows = pd.DataFrame({"g": ["new", "v", "u"], "h": "p"})
    with pytest.warns(UserWarning):
        found = model.explain(rows, reference={"g": "u", "h": "p"})
    settled = {tuple(step["inputs"]): step["settled"] for step in found.to_json()["moves"]}
    assert settled == {("g",): [False, True, True], ("h",): [True, True, True]}


@pytest.mark.parametrize("cls", ["glm", "lss"])
def test_a_model_without_inputs_keeps_one_entry_a_row(cls):
    model = (
        sg.SuperGLM(family="gaussian", terms=[], selection_penalty=0.0)
        if cls == "glm"
        else sg.SuperLSS(sg.GaussianLS(), location=[], scale=[])
    ).fit(X, AMOUNT)
    read = model.explain(X[:2], reference=X.iloc[3]).to_json()
    assert read["rows"] == [{}, {}] and read["reference"] == [{}]
    with pytest.raises(ValueError, match="no rows"):
        model.explain(X[:0], reference=X.iloc[3]).plot()


def texts(figure):
    figure.canvas.draw()
    found = [text.get_text() for ax in figure.axes for text in ax.texts]
    plt.close(figure)
    found = [*found, *(text.get_text() for text in figure.texts)]
    return " | ".join(" ".join(text.split()) for text in found)


@pytest.fixture
def no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


def read(text):
    """The number a picture shows, without its sign for a factor."""
    return float(text.lstrip("×").replace("−", "-").replace(",", ""))


def assert_drawn(ax, part, table):
    """The bars read off the axis are the steps, and its marks are the amounts at their places."""
    way = 1.0 if part.shown.increasing else -1.0
    table = table[table.move != 0.0]
    bars = [bar for bar in ax.patches if bar.get_width() != 0.0]
    np.testing.assert_allclose([way * bar.get_width() for bar in bars], table.move, atol=1e-12)
    ends = [way * (bar.get_x() + bar.get_width()) for bar in bars]
    np.testing.assert_allclose(part.amount(np.array(ends)), table.after, rtol=1e-9)
    marks = [read(t.get_text()) for t in ax.get_xticklabels()]
    assert len(marks) >= 3
    np.testing.assert_allclose(part.amount(way * ax.get_xticks()), marks, rtol=6e-3)
    # The text beside each bar, and the two amounts at the ends.
    rows = [round(bar.get_y() + bar.get_height() / 2) for bar in bars]
    said = {t.xy[1]: t.get_text() for t in ax.texts if "range" not in t.get_text()}
    adds = part.shown.link not in ("log", "logit")
    shown = table.move if adds else np.exp(way * table.move)
    assert all(said[row].startswith(("+", "−") if adds else "×") for row in rows)
    np.testing.assert_allclose([read(said[row]) for row in rows], shown, rtol=6e-3, atol=6e-4)
    ends = [read(said[row].split()[0]) for row in (min(said), max(said))]
    np.testing.assert_allclose(ends, [table.before.iloc[0], table.after.iloc[-1]], rtol=6e-3)


@pytest.mark.parametrize("family, link", [*GLM_LINKS, ("poisson", "log")])
def test_the_waterfall_draws_the_steps_on_every_link(family, link, no_warning):
    model = glm(family=family, link=link)
    found = model.explain(X.iloc[[5]], reference=X.iloc[9])
    figure = found.plot(unit="rides", start="Row 9", end="Row 5")
    assert_drawn(figure.axes[0], found.parameters[0], found.table())
    said = texts(figure)
    assert said.count(" rides") == 2
    _, _, ends = said.partition("95% range: ")
    ends = [read(end) for end in ends.split(" | ")[0].split(" to ")]
    np.testing.assert_allclose(ends, model.mean_interval(X.iloc[[5]]).iloc[0, 1:], rtol=6e-3)


def test_every_parameter_has_its_panel_and_overdispersion_rises(no_warning):
    case = scalar_family_case("NegativeBinomialLS", compact=True)
    found = case.model.explain(case.X.iloc[[5]], reference=case.X.iloc[9])
    figure = found.plot()
    assert len(figure.axes) == 2
    for ax, part in zip(figure.axes, found.parameters, strict=True):
        assert_drawn(ax, part, found.table(parameter=part.name))
    theta = case.model.predict_parameters(case.X.iloc[[9, 5]]).theta.to_numpy()
    steps = found.table(parameter="theta")
    np.testing.assert_allclose([steps.before.iloc[0], steps.after.iloc[-1]], 1.0 / theta)
    plt.close(figure)
    found = lss("two pairs share a factor").explain(X.iloc[[5]], reference=X.iloc[9])
    assert "not used here" in texts(found.plot())


def test_axis_marks_differ_however_narrow_the_axis(no_warning):
    model = sg.SuperGLM(family="gaussian", terms=["b"]).fit(X, 1000.0 + 0.1 * X.b + 0.01 * NOISE)
    found = model.explain(X.iloc[[5]], reference=X.iloc[9])
    figure = found.plot()
    marks = [mark.get_text() for mark in figure.axes[0].get_xticklabels()]
    assert len(set(marks)) == len(marks) >= 3
    assert_drawn(figure.axes[0], found.parameters[0], found.table())
    plt.close(figure)


@pytest.mark.parametrize(
    ("amount", "low", "high", "said"),
    [
        (np.exp, 4.0, 4.9, ["60", "70", "90", "100", "120"]),
        (np.exp, 0.0, 9.0, ["2", "10", "100", "1,000", "3,000"]),
        (lambda at: at, -20.3, 31.0, ["−20", "0", "10", "20", "30"]),
        (lambda at: 1.0 / at, 0.005, 0.03, ["40", "44", "60", "100", "130"]),
    ],
    ids=["log", "log, wide", "identity through zero", "inverse"],
)
def test_each_axis_mark_has_the_fewest_figures_that_tell_it_from_its_neighbours(
    amount, low, high, said
):
    marks = axis_marks(amount, low, high)
    assert [text for _, text in marks] == said
    places = np.array([at for at, _ in marks])
    np.testing.assert_allclose(amount(places), [read(text) for text in said], rtol=1e-4, atol=1e-9)


def test_a_chance_too_near_one_to_round_leaves_the_other_marks():
    marks = axis_marks(special.ndtr, 0.0, 9.0)
    assert len(marks) >= 2 and all(0.5 < read(text) <= 1.0 for _, text in marks)


def test_axis_marks_keep_to_where_the_amount_exists_and_moves_one_way():
    def axis(family, link, y, row, reference):
        model = sg.SuperGLM(family=family, link=link, terms=["b"]).fit(X, y)
        figure = model.explain(pd.DataFrame({"b": [row]}), reference={"b": reference}).plot()
        figure.canvas.draw()
        plt.close(figure)
        return figure.axes[0]

    # The mean of a square-root link turns round where the predictor crosses 0.
    ax = axis("poisson", "sqrt", RNG.poisson((2.0 + X.b) ** 2), -10.0, 0.0)
    at, marks = ax.get_xticks(), [float(t.get_text()) for t in ax.get_xticklabels()]
    assert len(marks) >= 3 and ax.get_xlim()[0] < 0.0 < ax.get_xlim()[1]
    np.testing.assert_allclose(np.square(at), marks, rtol=6e-3)
    # An inverse link has no mean anywhere on this axis.
    y = RNG.gamma(50.0, 1.0 / (50.0 * (2.0 + X.b)))
    with pytest.warns(UserWarning, match="no predicted mean"):
        ax = axis("gamma", "inverse", y, -100.0, -80.0)
    at, marks = ax.get_xticks(), [read(t.get_text()) for t in ax.get_xticklabels()]
    assert len(marks) >= 3  # So its marks stay on the link's scale.
    np.testing.assert_allclose(at, marks, rtol=1e-9)


def test_an_axis_too_narrow_for_its_marks_stays_on_the_link_s_scale():
    model = sg.SuperGLM(family="gaussian", terms=[number], selection_penalty=0.0)
    model.fit(X, 1e10 + 0.5 + 0.1 * X.b)
    figure = model.explain(X.iloc[[5]], reference=X.iloc[9]).plot()
    figure.canvas.draw()
    assert len(figure.axes[0].get_xticks()) >= 3
    plt.close(figure)


def test_a_blank_average_is_not_written():
    zero = sg.cat("g", unseen="base")
    model = sg.SuperLSS(sg.Hurdle(sg.PoissonLS()), mean=[number], zero=[zero]).fit(X, COUNT)
    row = X.iloc[[5]]
    assert "Predicted average: " in texts(model.explain(row, reference=X.iloc[9]).plot())
    with pytest.warns(UserWarning):
        found = model.explain(row.assign(g="new"), reference=X.iloc[9])
    assert found.interval is None and "average" not in texts(found.plot())


def test_no_rows_give_no_picture():
    with pytest.raises(ValueError, match="no rows"):
        glm().explain(X[:0], reference=X.iloc[9]).plot()


def test_a_parameter_without_inputs_is_described_as_it_is(no_warning):
    """An offset moves it from row to row, so no one amount describes it."""
    model = sg.SuperLSS(sg.GaussianLS(), location=[], scale=[b]).fit_reml(X, ETA + NOISE)
    offsets = {"location": np.arange(3.0)}
    low, _, high = model.predict_parameters(X[:3], offsets=offsets).location
    said = texts(model.explain(X[:3], reference=X.iloc[9], offsets=offsets).plot())
    assert f"Location {low:.3g} to {high:.3g}." in said
    one = {"location": np.zeros(1)}
    said = texts(model.explain(X[:1], reference=X.iloc[9], offsets=one).plot())
    assert f"Location {low:.3g}." in said


def test_inputs_without_a_step_are_named_once(no_warning):
    row = X.iloc[[5]]
    said = texts(glm("two pairs share a factor").explain(row, reference=row.assign(a=1.0)).plot())
    assert "so no bar: g, h." in said or "so no bar: h, g." in said


def assert_strips(ax, part, keys):
    """Each strip's bars hold the rows whose move is there, and its marks name those moves."""
    way = 1.0 if part.shown.increasing else -1.0
    edges = np.array([bar.get_x() for bar in ax.patches[:180]] + [ax.get_xlim()[1]])
    for i, key in enumerate(keys):
        bars = ax.patches[180 * i : 180 * (i + 1)]
        heights = np.array([bar.get_height() for bar in bars])
        count = np.histogram(way * part.moves[key], edges)[0]
        np.testing.assert_allclose(heights, 0.84 * np.sqrt(count / count.max()), atol=1e-12)
        np.testing.assert_allclose([bar.get_y() for bar in bars], i - heights / 2, atol=1e-12)
    marks = [read(t.get_text()) for t in ax.get_xticklabels()]
    assert len(marks) >= 3
    np.testing.assert_allclose(np.exp(ax.get_xticks()), marks, rtol=6e-3)


def test_many_rows_are_drawn_as_strips(no_warning):
    found = glm().explain(X, reference=X.iloc[9])
    figure = found.plot()
    figure.canvas.draw()
    order = [t.get_text() for t in figure.axes[0].get_yticklabels()]
    named = {"a": ("a",), "g": ("g",), "Extra from a and g together": ("a", "g")}
    assert_strips(figure.axes[0], found.parameters[0], [named[name] for name in order])
    low, high = np.exp(np.percentile(found.parameters[0].moves[("a",)], [5, 95]))
    assert f"×{low:.2f} to ×{high:.2f}" in texts(figure)
    case = scalar_family_case("NegativeBinomialLS", compact=True)
    found = case.model.explain(case.X, reference=case.X.iloc[9])
    figure = found.plot()
    figure.canvas.draw()
    keys = [(t.get_text(),) for t in figure.axes[1].get_yticklabels()]
    assert_strips(figure.axes[1], found.parameters[1], [k for k in keys if len(k) == 1])
    low, high = np.sort(np.exp(-np.percentile(found.parameters[1].moves[("age",)], [5, 95])))
    assert f"×{low:.2f} to ×{high:.2f}" in texts(figure)


def test_a_hand_edited_model_is_explained_as_it_stands():
    session = EditorSession.from_model(glm(), train_data=(X, COUNT))
    session.select_levels("g", ["v"])
    session.shift("g", 0.5)
    edited = session.to_model()
    with pytest.warns(UserWarning):
        found = assert_adds_up(edited, X.iloc[[5]], reference=X[X.g != X.g[5]].iloc[0])
    assert found.edited == ("g",) and found.to_json()["edited"] == ["g"]
    figure = found.plot()
    figure.canvas.draw()
    (name,) = (t.get_text() for t in figure.axes[0].get_yticklabels() if "g: " in t.get_text())
    assert name.endswith(" (held)")
    said = texts(figure)
    assert "edited by hand: g." in said and "Held: set as an offset" in said
    assert found.table().set_index("input").held.to_dict() == {
        "a": "",
        "g": "edited by hand",
        "a × g": "",
    }


def warned(call, *args, **kwargs):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        found = call(*args, **kwargs)
    return found, [str(w.message) for w in said]


@pytest.mark.parametrize("rows", [1, 2])
@pytest.mark.parametrize("cls", ["glm", "lss"])
def test_a_call_warns_once_in_the_words_of_predict_link(cls, rows):
    """An unseen level and a blank without a level of its own, over one row and several."""
    seen = [sg.cat("g", base="u", unseen="base"), sg.s("a", k=5, missing="average")]
    model = (
        sg.SuperGLM(family="gamma", terms=seen, selection_penalty=0.0)
        if cls == "glm"
        else sg.SuperLSS(sg.GammaLS(), mean=seen, scale=[])
    ).fit_reml(X, AMOUNT)
    new = pd.DataFrame({"g": ["new", "v"], "a": [5.0, 5.0]})[:rows]
    asked = {"reference": {"g": "u", "a": 5.0}}
    _, said = warned(model.explain, new, **asked)
    assert said == warned(model.predict_link, new, **asked)[1] and len(said) == 1
    blank = pd.DataFrame({"g": ["v", "v"], "a": [np.nan, 5.0]})[:rows]
    _, said = warned(model.explain, blank, **asked)
    assert said == warned(model.predict_link, blank, **asked)[1] and len(said) <= 1


def test_a_step_settled_by_one_cluster_is_not_called_undetermined():
    rows = X.assign(block=np.arange(N) % 15)
    rows["g"] = rows.g.where(rows.block != 0, "solo")
    model = sg.SuperLSS(sg.GammaLS(), mean=[a, g], scale=[], cluster="block").fit_reml(rows, AMOUNT)
    found, said = warned(
        model.explain, rows[rows.g == "solo"][:2], reference=model.reference_row(rows)
    )
    assert found.table().settled.all() and not any("not determined" in text for text in said)


@pytest.mark.parametrize("cls", ["glm", "lss"])
def test_one_absurd_value_does_not_move_the_start(cls):
    model = (
        sg.SuperGLM(family="gaussian", terms=[number, g], selection_penalty=0.0)
        if cls == "glm"
        else sg.SuperLSS(sg.GaussianLS(), location=[number, g], scale=[])
    ).fit(X, AMOUNT)
    rows = X[["b", "g"]].iloc[:2].assign(b=[1e17, 0.1])
    start = model.explain(rows, reference=X.iloc[3]).parameters[0].start
    np.testing.assert_allclose(start, framed(model.predict(X.iloc[[3]]), None).iloc[0, 0])


def test_an_absurd_amount_is_written_shortly(no_warning):
    model = sg.SuperGLM(family="poisson", terms=[number], selection_penalty=0.0).fit(X, COUNT)
    row = pd.DataFrame({"b": [1e4 * np.sign(model.result.beta[0])]})
    found = model.explain(row, reference=X.iloc[3])
    assert np.isinf(found.table().effect[0])
    assert max(map(len, texts(found.plot()).split())) < 15


@pytest.mark.parametrize("kind", ["object", "mixed", "text"])
@pytest.mark.parametrize("cls", ["glm", "lss"])
def test_numbers_stored_as_text_are_read_as_the_model_reads_them(cls, kind):
    rows = X[["a", "b"]].round(3)
    model = (
        sg.SuperGLM(family="gaussian", terms=[a, number], selection_penalty=0.0)
        if cls == "glm"
        else sg.SuperLSS(sg.GaussianLS(), location=[a, number], scale=[])
    ).fit_reml(rows, AMOUNT)
    stored = rows.astype(str if kind == "text" else object)
    if kind == "mixed":
        stored.iloc[::2] = stored.iloc[::2].astype(str)
    reference = model.reference_row(stored)
    assert reference.iloc[0].to_dict() == pytest.approx(rows.median().to_dict())
    plain = model.explain(rows, reference=reference).plot()
    figure = model.explain(stored, reference=reference).plot()
    colours = [[bar.get_facecolor() for bar in f.axes[0].patches] for f in (plain, figure)]
    assert colours[0] == colours[1]
    assert texts(plain) == texts(figure)
    if cls == "lss":
        session = EditorSession.from_model(model, train_data=(stored, AMOUNT))
        assert session.model.reference_row().iloc[0].to_dict() == pytest.approx(
            rows.median().to_dict()
        )


def test_a_row_without_a_distribution_has_no_amount():
    """A count hurdle's mean must exceed its chance of a count; a short offset breaks that."""
    rng = np.random.default_rng(42)
    rows = pd.DataFrame({"x": rng.uniform(-1.0, 1.0, 600)})
    y = np.where(rng.random(600) < 0.5, 0.0, 1 + rng.poisson(1.7 * np.exp(rows.x)))
    model = sg.SuperLSS(sg.Hurdle(sg.PoissonLS(), "mean"), mean=["x"], zero=[]).fit(rows, y)
    new, offsets = pd.DataFrame({"x": [0.1, 0.1]}), {"mean": np.log([1.0 / 12.0, 1.0])}
    with pytest.warns(UserWarning, match="no predicted distribution"):
        mean = model.predict_parameters(new, offsets=offsets)["mean"]
    assert np.isnan(mean[0]) and np.isfinite(mean[1])
    asked = {"reference": {"x": 0.0}, "reference_offsets": {"mean": 0.0}}
    found = model.explain(new, offsets=offsets, **asked)
    ends = [found.table(row).after.iloc[-1] for row in (0, 1)]
    np.testing.assert_allclose(ends, mean)
    assert np.isfinite(found.table(0).before[0])
    with pytest.warns(UserWarning, match="no predicted distribution"):
        one = model.explain(new[:1], offsets={"mean": offsets["mean"][:1]}, **asked)
    assert "not defined" in texts(one.plot())


def test_amounts_end_where_the_model_does_when_only_the_chance_of_zero_moves():
    """Level a's mean, set at 0.5, needs its high chance of zero; level b's low one undoes it."""
    rng = np.random.default_rng(411)
    rows = pd.DataFrame({"z": np.repeat(["a", "b"], 300)})
    zero = rng.random(600) < np.repeat([0.7, 0.2], 300)
    y = np.where(zero, 0.0, 1.0 + rng.poisson(np.repeat([4.0, 1.0], 300)))
    model = sg.SuperLSS(sg.Hurdle(sg.PoissonLS(), "mean"), mean=[], zero=[sg.cat("z")]).fit(rows, y)
    a, b = rows.iloc[[0]], rows.iloc[[-1]]
    offsets = {"mean": np.log(0.5 / model.predict_parameters(a)["mean"].to_numpy())}
    asked = {"offsets": offsets, "reference_offsets": {"mean": 0.0}}
    assert model.explain(a, reference=b, **asked).table().after.iloc[-1] == pytest.approx(0.5)
    with pytest.warns(UserWarning, match="no predicted distribution"):
        found = model.explain(b, reference=a, **asked)
        alone = model.explain(b, reference=a, offsets=offsets)
    assert np.isnan(found.table().after.iloc[-1])
    assert "Mean not defined" in texts(alone.plot())


@pytest.mark.parametrize("stored", ["numbers", "text"])
def test_the_reference_offset_is_its_median(stored):
    values = np.r_[np.full(40, 0.01), np.linspace(0.02, 1.0, 110)]
    rows = X[:150].assign(off=values)
    model = sg.SuperLSS(sg.PoissonLS(), mean=["b", sg.offset("off")]).fit(rows, COUNT[:150])
    asked = rows if stored == "numbers" else rows.assign(off=rows.off.astype(str).astype(object))
    assert float(model.reference_row(asked).off.iloc[0]) == pytest.approx(np.median(values))


def test_an_offset_given_by_hand_keeps_its_own_step():
    """The column did not change, so its smooth moves nothing; the offset given does."""
    model, row = lss(offset=("off",)), X.iloc[[5]]
    asked = {"reference": row, "reference_offsets": {"mean": 0.25}}
    steps = model.explain(row, **asked).table().set_index("input")
    parts = model.term_contributions(row, **asked)["mean"]
    assert steps.move["off"] == 0.0 == parts["off"].iloc[0]
    assert steps.move["Offset"] == pytest.approx(row.off.iloc[0] - 0.25)
    assert steps.held["Offset"] == "offset" and steps.held["off"] == ""


def test_an_average_without_a_panel_keeps_its_unit_and_range(no_warning):
    model = sg.SuperLSS(sg.GaussianLS(), location=[], scale=[b]).fit_reml(X, AMOUNT)
    said = texts(model.explain(X.iloc[[5]], reference=X.iloc[9]).plot(unit="rides"))
    _, _, note = said.partition("Predicted average: ")
    mean, low, high = model.mean_interval(X.iloc[[5]]).iloc[0]
    words = note.split(".  ")[0].replace(",", "").split()
    assert words[1] == "rides"
    shown = [float(words[0]), float(words[4]), float(words[6].rstrip("."))]
    np.testing.assert_allclose(shown, [mean, low, high], rtol=6e-3)


@pytest.mark.parametrize("make", [glm, lss])
def test_a_reference_is_asked_for(make):
    with pytest.raises(ValueError, match="reference: a dictionary or Series"):
        make().explain(X, reference=None)


def test_theta_shown_as_itself_is_called_theta():
    """On a floored log link the picture shows theta, which falls as the overdispersion rises."""
    family = sg.NegativeBinomialLS()
    floored = family.theta(g, link=LowerBoundedLogLink(0.5))
    model = sg.SuperLSS(family, family.mean(b), floored).fit_reml(X, COUNT)
    found = model.explain(X.iloc[[5]], reference=X.iloc[9])
    theta = model.predict_parameters(X.iloc[[5]]).theta.iloc[0]
    assert found.parameters[1].label == "theta"
    assert found.table(parameter="theta").after.iloc[-1] == pytest.approx(theta)


def test_strips_of_one_huge_move_are_drawn(no_warning):
    model = sg.SuperGLM(family="gaussian", terms=[number], selection_penalty=0.0).fit(X, AMOUNT)
    figure = model.explain(pd.DataFrame({"b": [1e20] * 3}), reference={"b": 0.0}).plot()
    assert len(figure.axes[0].patches) == 180
    plt.close(figure)


def test_whole_numbers_and_zero_moves_are_written_plainly():
    model = sg.SuperGLM(family="gaussian", terms=[number], selection_penalty=0.0).fit(X, AMOUNT)
    row = pd.DataFrame({"b": np.array([14.0], dtype=np.float32)})
    figure = model.explain(row, reference={"b": 2.0}).plot()
    assert "b: 2 → 14" in [t.get_text() for t in figure.axes[0].get_yticklabels()]
    plt.close(figure)
    falls = np.sign(model.result.beta[0]) * np.array([-1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    found = model.explain(pd.DataFrame({"b": np.r_[falls, np.zeros(30)]}), reference={"b": 0.0})
    found.parameters[0].moves[("b",)][1:] = -0.0
    assert "+0 to +0" in texts(found.plot())


def test_the_words_for_an_unsettled_step_fit_beside_its_bar():
    with pytest.warns(UserWarning):
        model = sg.SuperLSS(
            sg.GammaLS(), mean=[sg.cat("g", base="u", unseen="base")], scale=[sg.cat("h")]
        ).fit(X, AMOUNT)
        found = model.explain(
            pd.DataFrame({"g": ["new"], "h": ["q"]}), reference={"g": "w", "h": "p"}
        )
    figure = found.plot()
    figure.canvas.draw()
    (words,) = (t for t in figure.axes[0].texts if "settled" in t.get_text())
    assert words.get_window_extent().x1 <= figure.axes[0].get_window_extent().x1
    plt.close(figure)


def test_what_the_user_set_is_marked_as_held():
    """An offset, a shape rule and a hand edit are choices; a smooth of the offset is estimated."""
    asked = {"offset": OFF, "reference_offset": 0.1, "reference": X.iloc[3]}
    steps = glm(offset=True).explain(X, **asked).table().set_index("input")
    assert steps.held.to_dict() == {"a": "", "g": "", "a × g": "", "Offset": "offset"}
    smooth = glm(offset=True, smooth_offset=True).explain(X, **asked)
    assert set(smooth.table().held) == {""}
    for make in (glm, lss):
        found = make("capped and held").explain(X.iloc[[5]], reference=X.iloc[9])
        assert found.table().set_index("input").held.to_dict() == dict.fromkeys("ab", "shape rule")
        held = {step["inputs"][0]: step["held"] for step in found.to_json()["moves"][:2]}
        assert held == dict.fromkeys("ab", "shape rule")
    figure = found.plot()
    figure.canvas.draw()
    names = [t.get_text() for t in figure.axes[0].get_yticklabels()][1:-1]
    assert names and all(name.endswith(" (held in Mean)") for name in names if name[0] in "ab")
    assert "Held: set as an offset" in texts(figure)
    session = EditorSession.from_model(lss(), train_data=(X, AMOUNT))
    session.select_levels("mean:g", ["v"])
    session.shift("mean:g", 0.5)
    with pytest.warns(UserWarning):
        found = session.to_model().explain(X.iloc[[5]], reference=X.iloc[9])
    assert found.table().set_index("input").held["g"] == "edited by hand"
    assert set(found.table(parameter="scale").held) == {""}


def test_counts_with_an_offset_and_rates_with_weights_give_the_same_steps():
    """One Poisson likelihood written two ways: y with log(e) as offset, y / e weighted by e."""
    length = np.exp(OFF)
    shape = {"family": "poisson", "terms": TERMS["curve by level"], "selection_penalty": 0.0}
    counts = sg.SuperGLM(**shape).fit_reml(X, COUNT, offset=OFF)
    rates = sg.SuperGLM(**shape).fit_reml(X, COUNT / length, sample_weight=length)
    asked = {"reference": X.iloc[9]}
    first = counts.explain(X, offset=np.zeros(N), **asked).parameters[0]
    second = rates.explain(X, **asked).parameters[0]
    assert list(first.moves) == list(second.moves)
    np.testing.assert_allclose(second.start, first.start, atol=1e-5)
    for key, move in first.moves.items():
        np.testing.assert_allclose(second.moves[key], move, atol=1e-5)
