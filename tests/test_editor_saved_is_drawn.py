"""Verify that the editor saves the curve drawn on its chart across curve types, tools and engines.

Edits that a term's basis cannot hold are carried beside the fitted coefficients
(``features/hand_drawn.py``). Fits share one synthetic 4,000-row dataset and are never mutated.
"""

from __future__ import annotations

import functools
import io
from contextlib import closing

import joblib
import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import (
    GammaLS,
    NegativeBinomialLS,
    OrderedCategorical,
    Piecewise,
    Polynomial,
    Spline,
    SuperGLM,
    SuperLSS,
    cat,
    s,
)
from superglm.editor.carry import model_with_edited_curves
from superglm.editor.session import EditorSession

from ._splice_editor_cases import compact_case
from .test_lss_rating_tables import consume
from .test_rating_table_prediction_equivalence import _payload, _predict_from_payload

pytestmark = pytest.mark.usefixtures("pooled_editor_server")

UP = np.log(1.10)
#: Link-scale tolerance (1e-6, about 0.0001% under a log link): ten times the basis-match cutoff.
AS_DRAWN = 1e-6
BANDS = ["18-20", "21-24", "25-29", "30-39", "40-49", "50-59", "60-69", "70+"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
TWENTIES = sg.collapse_levels(BANDS, groups={"20s": ["21-24", "25-29"]})


@functools.cache
def book():
    """Return synthetic Poisson claim counts by age, month, region and age band."""
    rng = np.random.default_rng(11)
    n = 1000
    age = np.clip(np.round(18 + rng.gamma(3.2, 9.5, n)), 18, 90)
    month = rng.integers(1, 13, n)
    region = rng.choice(["a", "b", "c"], n, p=[0.6, 0.3, 0.1])
    band = pd.cut(age, [17, 20, 24, 29, 39, 49, 59, 69, 90], labels=BANDS).astype(str)
    X = pd.DataFrame({"age": age, "month": month.astype(float), "region": region, "band": band})
    X["bandgap"] = np.where(rng.random(n) < 0.06, "none", band)
    eta = -1 + 0.7 * np.exp(-(age - 18) / 8) + 0.01 * np.maximum(age - 65, 0)
    eta = eta + 0.15 * np.sin(2 * np.pi * month / 12) + 0.2 * (region == "b")
    return X, rng.poisson(np.exp(eta)).astype(float)


REGION = cat("region")


def ordered(basis, column="band", **options):
    return sg.term(column, OrderedCategorical(order=BANDS, basis=basis, **options))


def by_region():
    age = s("age", k=10)
    return [age, sg.interaction(age, REGION)]


#: Curve term fixtures keyed by curve kind, including any paired interaction.
CURVES = {
    "default": lambda: [s("age")],
    "cubic": lambda: [s("age", k=10)],
    "p-spline": lambda: [s("age", k=12, kind="ps")],
    "straight pieces": lambda: [s("age", k=10, kind="bs", degree=1, m=1)],
    "refuses beyond": lambda: [s("age", k=10, extrapolation="error")],
    "polynomial": lambda: [sg.term("age", Polynomial(6))],
    "broken line": lambda: [sg.term("age", Piecewise([25, 40, 65]))],
    "jump": lambda: [s("age", k=10).jump(at=25)],
    "kink": lambda: [s("age", k=10).kink(at=65)],
    "closed": lambda: [s("month", period=12)],
    "ordered": lambda: [ordered(Spline(k=6))],
    "ordered lines": lambda: [ordered(Piecewise(["30-39"]))],
    "ordered polynomial": lambda: [ordered(Polynomial(2))],
    "ordered groups": lambda: [ordered(Spline(k=5), grouping=TWENTIES)],
    "ordered special": lambda: [ordered(Spline(k=6), "bandgap", specials=["none"])],
    "factor groups": lambda: [sg.term("band", sg.Categorical(grouping=TWENTIES))],
    "by region": by_region,
}


@functools.cache
def glm(name="cubic"):
    X, y = book()
    return SuperGLM(family="poisson", spline_penalty=1.0, terms=[*CURVES[name](), REGION]).fit(X, y)


@functools.cache
def amounts():
    """Return synthetic positive claim amounts aligned with :func:`book`."""
    return np.random.default_rng(8).gamma(3.0, (book()[1] + 1.0) / 3.0)


def gamma(*terms, seen=None, scale=(), rows=slice(None)):
    family = GammaLS()
    model = SuperLSS(family, family.mean(*terms, REGION), family.scale(*scale))
    return model.fit(book()[0][rows], (amounts() if seen is None else seen)[rows], lambdas=1.0)


@functools.cache
def lss(name="cubic"):
    return gamma(*CURVES[name](), scale=[s("age", k=6)])


def opened(model, **options):
    X, y = book()
    seen = amounts() if isinstance(model, SuperLSS) else y
    options = {"with_se": False, "n_points": 73, **options}
    return EditorSession.from_model(model, train_data=(X, seen), **options)


def log_price(model, key, places):
    """Return log predictions (or log parameter predictions for ``key``) across ``places`` on one row."""
    X, _ = book()
    parameter, _, column = key.rpartition(":")
    rows = pd.concat([X.iloc[[0]]] * len(places), ignore_index=True)
    rows[column] = places
    price = model.predict_parameters(rows)[parameter] if parameter else model.predict(rows)
    return np.log(np.asarray(price))


def drawn_change(session, fitted, key, x):
    """Return the link-scale shift implied by the chart at ``x``: linear between points or flat on level stretches."""
    term = session.terms[key]
    height = term.edited_log_effect
    change = height - term.original_log_effect
    if term.levels is not None:
        return change[[term.levels.index(level) for level in x]]
    x = np.asarray(x)
    gap = np.clip(np.searchsorted(term.x, x, side="right") - 1, 0, term.size - 2)
    level = np.isclose(height[gap], height[gap + 1], rtol=0, atol=1e-12)
    level &= ~np.isclose(change[gap], change[gap + 1], rtol=0, atol=1e-12)
    fit = log_price(fitted, key, x) - log_price(fitted, key, term.x)[gap]
    return np.where(level, change[gap] - fit, np.interp(x, term.x, change))


def assert_saved_is_drawn(session, fitted, key, *, rounding=0.0):
    """Verify charted points and midpoints match the drawing, untouched values stay unchanged, and reopening restores the curve."""
    term, saved = session.terms[key], session.to_model()
    if term.levels is None:
        places = np.sort(np.concatenate([term.x, (term.x[1:] + term.x[:-1]) / 2]))
    else:
        places = np.array(term.levels, dtype=object)
    asked = drawn_change(session, fitted, key, places)
    before, after = log_price(fitted, key, places), log_price(saved, key, places)
    np.testing.assert_allclose(after - before, asked, rtol=0, atol=AS_DRAWN)
    still = asked == 0.0
    np.testing.assert_allclose(after[still], before[still], rtol=0, atol=rounding)
    again = opened(saved).terms[key].edited_log_effect
    np.testing.assert_allclose(
        again - again[0], term.edited_log_effect - term.edited_log_effect[0], rtol=0, atol=AS_DRAWN
    )
    return saved


def edit_three_ways(model, key):
    """Yield sessions for three edits: raising a low stretch 10%, levelling the top, and raising one point."""
    low, top = (18, 24.99), (60, 90)
    if key.endswith("month"):
        low, top = (1, 3), (10, 12)
    session = opened(model)
    levels = session.terms[key].levels is not None

    def select(low_or_top):
        if levels:
            return session.select_indices(key, [0, 1] if low_or_top is low else [5, 6, 7])
        return session.select_x(key, *low_or_top)

    yield select(low).shift(key, UP)
    session.reset(key)
    yield select(top).level_left(key)
    session.reset(key)
    yield session.select_indices(key, [3]).shift(key, UP)


def test_a_term_carries_what_was_drawn_beside_its_coefficients():
    """If this fails, hand edits beside a term's coefficients distort level stretches, polynomial runs, jumps, untouched values or refits."""
    from superglm.features.hand_drawn import carrying, drawn_on, hand_drawn

    ages = np.arange(18.0, 91.0)
    spec = s("age", k=10).jump(at=25)._spec
    spec.build(np.repeat(ages, 3))
    beta = np.random.default_rng(0).normal(0.0, 0.1, spec.transform(ages[:1]).shape[1])
    at = np.unique([*ages, np.nextafter(25.0, 0.0)])
    fit = spec.score(at, beta)
    change = np.where(at < 25, fit[0] - fit, 0.0)
    bend = at >= 84  # Beyond the spline's last interior knot.
    change[bend] = 0.01 + 0.02 * ((at[bend] - 84) / 6) ** 3

    moved = carrying(spec, hand_drawn(spec, beta, at, change))

    def added(x):
        return moved.score(np.asarray(x), beta) - spec.score(np.asarray(x), beta)

    np.testing.assert_allclose(moved.score(at, beta), fit + change, rtol=0, atol=1e-12)
    level = moved.score(np.array([10.0, 18.5, 22.2, 24.999]), beta)
    np.testing.assert_allclose(level, fit[0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(added([83.5]), 0.005, rtol=0, atol=1e-12)
    np.testing.assert_allclose(added([85.5]), 0.01 + 0.02 / 64, rtol=0, atol=1e-12)
    np.testing.assert_allclose(added([95.0, 120.0]), 0.03, rtol=0, atol=1e-12)
    still = np.linspace(25.0, 82.9, 200)
    np.testing.assert_array_equal(moved.score(still, beta), spec.score(still, beta))
    # A second edit composes onto the curve as currently drawn.
    again = carrying(moved, hand_drawn(moved, beta, at, np.full(at.size, 0.2)))
    np.testing.assert_allclose(again.score(at, beta), fit + change + 0.2, rtol=0, atol=1e-12)
    # Polynomial runs stop at a jump, keeping a small local move beside it isolated.
    small = np.where(at == 26, 5e-4, 0.0)
    beside = carrying(spec, hand_drawn(spec, beta, at, small))
    np.testing.assert_allclose(beside.score(at, beta), fit + small, rtol=0, atol=1e-12)
    assert drawn_on(spec) is None
    np.testing.assert_array_equal(spec.score(at, beta), fit)
    moved.build(np.repeat(ages, 3))
    assert drawn_on(moved) is None


@pytest.mark.parametrize("name", [n for n in CURVES if n not in ("broken line", "factor groups")])
def test_every_curve_of_a_superglm(name):
    """If this fails, saving a ``SuperGLM`` after raising a stretch, levelling the top or moving one point gives predictions that differ from the chart."""
    fitted = glm(name)
    key = CURVES[name]()[0].column
    for session in edit_three_ways(fitted, key):
        assert_saved_is_drawn(session, fitted, key)


LSS_CURVES = ["cubic", "p-spline", "polynomial", "broken line", "jump", "kink", "closed"]
LSS_CURVES += ["ordered", "ordered lines", "ordered groups", "by region"]


@pytest.mark.parametrize("name", LSS_CURVES)
def test_every_curve_of_a_superlss(name):
    """If this fails, saving a ``SuperLSS`` after partial edits to a mean curve gives predictions that differ from the chart."""
    fitted = lss(name)
    key = f"mean:{CURVES[name]()[0].column}"
    for session in edit_three_ways(fitted, key):
        assert_saved_is_drawn(session, fitted, key)


@pytest.mark.parametrize("name", ["ordered", "ordered lines"])
def test_own_chart_of_an_ordered_term(name):
    """If this fails, the smooth curve reported by ``term_inference()`` for an edited ordered term misses the drawn levels."""
    session = opened(glm(name)).select_indices("band", [1]).shift("band", UP)
    curve, drawn = session.to_model().term_inference("band").smooth_curve, session.terms["band"]
    shown = np.interp(curve.level_x, curve.x, curve.log_relativity)
    asked = drawn.edited_log_effect - drawn.edited_log_effect[0]
    np.testing.assert_allclose(shown - shown[0], asked, rtol=0, atol=0.005)


def test_two_parameters_at_once():
    """If this fails, editing both the mean and scale curves of a ``SuperLSS`` in one session drops or distorts one of them on export."""
    session = opened(lss()).select_x("mean:age", 18, 24.99).shift("mean:age", UP)
    session.select_x("scale:age", 60, 90).level_left("scale:age")
    for key in ("mean:age", "scale:age"):
        assert_saved_is_drawn(session, lss(), key)


@pytest.mark.parametrize("method", ["split", "layer"])
def test_every_curve_of_a_splice(method):
    """If this fails, saving a ``Splice`` after raising ages 18 to 24 by 10% across its pieces gives predictions that differ from the chart."""
    from superglm.editor.splice.view import piece_key

    case = compact_case(method)
    session = EditorSession.from_model(
        case.splice, train_data=case.train_data, with_se=False, n_points=73
    )
    keys = [key for key in session.terms if key.endswith(":age")]
    assert {piece_key(key)[0] for key in keys} >= {"body", "tail"}
    for key in keys:
        session.select_x(key, 18, 24.99).shift(key, UP)
    saved = session.to_model()

    def curve(splice, key):
        piece, local = piece_key(key)
        ages = session.terms[key].x
        rows = pd.concat([case.X.iloc[[0]]] * len(ages), ignore_index=True).assign(age=ages)
        found = getattr(splice, f"{piece}_").predict_link(rows)
        return np.asarray(found if piece == "exceedance" else found[local.partition(":")[0]])

    for key in keys:
        term = session.terms[key]
        moved, asked = curve(saved, key) - curve(case.splice, key), np.where(term.x < 25, UP, 0.0)
        np.testing.assert_allclose(moved, asked, rtol=0, atol=AS_DRAWN)


TOOLS = {
    "shift": lambda q, t: q.shift(t, UP),
    "set value": lambda q, t: q.set_value(t, 0.25),
    "smooth": lambda q, t: q.smooth(t, 1.0),
    "straighten": lambda q, t: q.linear_interpolate(t, strength=0.5),
    "increasing": lambda q, t: q.isotonic(t, "increasing"),
    "decreasing": lambda q, t: q.isotonic(t, "decreasing"),
    "level left": lambda q, t: q.level_left(t),
    "level right": lambda q, t: q.level_right(t),
    "highest": lambda q, t: q.snap_highest(t),
    "lowest": lambda q, t: q.snap_lowest(t),
}


def assert_charted_points_are_saved(session, fitted, key):
    term = session.terms[key]
    places = term.x if term.levels is None else np.array(term.levels, dtype=object)
    moved = log_price(session.to_model(), key, places) - log_price(fitted, key, places)
    asked = term.edited_log_effect - term.original_log_effect
    np.testing.assert_allclose(moved, asked, rtol=0, atol=AS_DRAWN)


@pytest.mark.parametrize("tool", TOOLS)
def test_every_tool(tool):
    """If this fails, applying an editor palette tool to a low, middle or upper stretch saves a different curve from the one shown on screen."""
    fitted, session = glm("default"), opened(glm("default"))
    for low, high in ((18, 24.99), (40, 50), (75, 90)):
        TOOLS[tool](session.select_x("age", low, high), "age")
        assert_charted_points_are_saved(session, fitted, "age")
        session.clear_selection("age").reset("age")


@pytest.mark.parametrize("name", ["ordered groups", "factor groups"])
@pytest.mark.parametrize("tool", ["smooth", "straighten"])
def test_every_tool_keeps_a_group_together(name, tool):
    """If this fails, Smooth or Straighten splits collapsed levels of one group into separate values on the chart or in the saved model."""
    session = opened(glm(name)).select_indices("band", np.arange(5))
    TOOLS[tool](session, "band")
    drawn = session.terms["band"].edited_log_effect
    assert drawn[1] == drawn[2] != session.terms["band"].original_log_effect[1]
    assert_charted_points_are_saved(session, glm(name), "band")


def test_group_drawn_apart():
    """If this fails, saving a session whose collapsed group holds differing member values fails to assign their weight-averaged value to both."""
    fitted, session = glm("ordered groups"), opened(glm("ordered groups"))
    term = session.terms["band"]
    term.edited_log_effect[1] += UP
    moved = log_price(session.to_model(), "band", BANDS) - log_price(fitted, "band", BANDS)
    share = term.weights[1] / np.sum(term.weights[1:3])
    asked = np.where(np.isin(np.arange(len(BANDS)), [1, 2]), UP * share, 0.0)
    np.testing.assert_allclose(moved, asked, rtol=0, atol=AS_DRAWN)


def test_every_handle():
    """If this fails, dragging a control handle fails to save as drawn, or overwrites an earlier level stretch outside the handle's support."""
    fitted, session = glm("default"), opened(glm("default"))
    for handle, height in enumerate(session.control_points("age")["log_effect"]):
        session.move_control_point("age", handle, height + UP)
        assert_charted_points_are_saved(session, fitted, "age")
        session.clear_selection("age").reset("age")
    session.select_x("age", 18, 24.99).level_left("age")
    before, points = session.terms["age"].edited_log_effect.copy(), session.control_points("age")
    handle = int(np.argmin(np.abs(points["x"] - 60)))
    session.move_control_point("age", handle, points["log_effect"][handle] + UP)
    after = session.terms["age"].edited_log_effect
    np.testing.assert_allclose(after, before + points["basis"][handle] * UP, rtol=0, atol=1e-12)
    assert_charted_points_are_saved(session, fitted, "age")


def raised():
    """Return the cubic ``SuperGLM``, a session raising ages 18 to 24 by 10%, and its saved copy."""
    session = opened(glm()).select_x("age", 18, 24.99).shift("age", UP)
    return glm(), session, session.to_model()


def raise_low_half(session, key):
    """Raise the lower half of ``key``'s chart by 10%, including the base level of an ordered term."""
    session.select_indices(key, np.arange(session.terms[key].size // 2 + 1)).shift(key, UP)


@pytest.mark.parametrize(
    "name, kind", [("cubic", "binned"), ("cubic", "ppform"), ("ordered", "binned")]
)
def test_table_alone_of_a_superglm(name, kind):
    """If this fails, exported ``SuperGLM`` rating tables (binned, ``ppform`` or ordered levels) predict differently from the drawn curve."""
    from tests.test_rating_table_prediction_equivalence import _payload, _predict_from_payload

    X, y = book()
    fitted, session, key = glm(name), opened(glm(name)), CURVES[name]()[0].column
    raise_low_half(session, key)
    drawn = fitted.predict(X) * np.exp(drawn_change(session, fitted, key, X[key]))
    payload = _payload(session.to_model(), X, y, None, "native", kind)
    np.testing.assert_allclose(_predict_from_payload(payload, X), drawn, rtol=AS_DRAWN)


def test_table_of_one_over_a_parameter():
    """If this fails, an exported negative-binomial overdispersion table fails to invert a hand edit drawn on ``theta``."""
    from tests.test_lss_rating_tables import consume

    X, _ = book()
    claims = np.random.default_rng(3).negative_binomial(1.0, 0.5, len(X)).astype(float)
    family = NegativeBinomialLS()
    fitted = SuperLSS(family, family.mean(REGION), family.theta(s("age", k=6)))
    session = EditorSession.from_model(
        fitted.fit(X, claims, lambdas=1.0), train_data=(X, claims), with_se=False
    )
    raise_low_half(session, "theta:age")
    change = drawn_change(session, fitted, "theta:age", X["age"])
    asked = fitted.predict_parameters(X)["theta"] * np.exp(change)
    table = session.to_model().rating_table_payload(X).parameters[1]
    assert table.rule == "reciprocal"
    np.testing.assert_allclose(consume(table, X)[0], asked, rtol=AS_DRAWN)


def test_table_alone_of_a_superlss():
    """If this fails, exported ``SuperLSS`` rating tables fail to reproduce hand edits on each parameter."""
    from tests.test_lss_rating_tables import consume

    X, _ = book()
    fitted, session = lss("ordered"), opened(lss("ordered"))
    for key in ("mean:band", "scale:age"):
        raise_low_half(session, key)
    drawn, tables = fitted.predict_parameters(X), session.to_model().rating_table_payload(X)
    for table, column in zip(tables.parameters, ("band", "age"), strict=True):
        change = drawn_change(session, fitted, f"{table.parameter}:{column}", X[column])
        asked = drawn[table.parameter] * np.exp(change)
        np.testing.assert_allclose(consume(table, X)[0], asked, rtol=AS_DRAWN)


def printed(saved, key, names):
    """Return log predictions for ``names`` on the first row, summed from ``saved.summary()``."""
    if key.startswith("mean:"):
        lines = saved.summary()._report.parameters[0].lines
        said = {line.name: line.coef for line in lines if line.kind == "value"}
    else:
        rows = saved.summary()._coef_rows
        said = {row.name.partition("[")[2].rstrip("]") or row.name: row.coef for row in rows}
    both = said["Intercept"] + said.get(book()[0]["region"].iloc[0], 0.0)
    return both + np.array([said[name] for name in names])


@pytest.mark.parametrize("key", ["band", "bandgap", "mean:band", "mean:age"])
def test_summary_holds_the_edit(key):
    """If this fails, ``summary()`` prints pre-edit ordered levels, ``Piecewise`` knots or intercept instead of the drawn values."""
    parameter, _, column = key.rpartition(":")
    name = {"band": "ordered", "bandgap": "ordered special", "age": "broken line"}[column]
    fitted = (lss if parameter else glm)(name)
    session, places = opened(fitted), [25, 40, 65]
    raise_low_half(session, key)
    names = [f"at {place}" for place in places]
    if session.terms[key].levels is not None:
        places = names = list(session.terms[key].levels)
    asked = log_price(fitted, key, places) + drawn_change(session, fitted, key, places)
    said = printed(session.to_model(), key, names)
    np.testing.assert_allclose(said, asked, rtol=0, atol=AS_DRAWN)


def test_strip_scores_the_chart():
    """If this fails, the editor metric strip or Validation report scores a different deviance from the curve shown on the chart."""
    X, y = book()
    fitted, session, _ = raised()
    mu = fitted.predict(X) * np.exp(drawn_change(session, fitted, "age", X["age"].to_numpy()))
    ratio = np.divide(y, mu, out=np.ones_like(y), where=y > 0)
    asked = 2 * np.sum(y * np.log(ratio) - (y - mu))
    session = opened(fitted, validation_data=(X, y)).select_x("age", 18, 24.99).shift("age", UP)
    with closing(session.widget()) as widget:
        assert widget._metrics("deviance")["edited"] == pytest.approx(asked, rel=1e-10)
        splits = widget._report("validation")["splits"]
    assert splits[-1]["metrics"]["edited"]["deviance"] == pytest.approx(asked, rel=1e-10)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "name, edit",
    [
        (
            "cubic",
            lambda q: q.select_indices("age", np.arange(q.terms["age"].size)).shift("age", UP),
        ),
        ("jump", lambda q: q.select_x("age", 25, 90).shift("age", UP)),
        ("broken line", lambda q: q.select_indices("age", [0, 1]).shift("age", UP)),
        ("cubic", lambda q: q.select_levels("region", ["b"]).shift("region", UP)),
    ],
    ids=["whole curve", "from a jump on", "broken line", "level"],
)
def test_exact_edits_stay(name, edit):
    """Pins that edits representable by the basis (whole-curve shift, post-jump step, ``Piecewise`` knot, factor level) stay in the coefficients."""
    from superglm.features.hand_drawn import drawn_on

    session = opened(glm(name))
    edit(session)
    saved = session.to_model()
    assert not any(drawn_on(spec) for spec in saved._specs.values())
    key = next(iter({record.term for record in session.history}))
    assert_charted_points_are_saved(session, glm(name), key)


@pytest.mark.pins_behaviour
def test_errors_are_the_fits():
    """Pins that an edited model retains the fit's standard errors and EDF and notes the edit in its summary."""
    X, _ = book()
    fitted, _, saved = raised()
    rows = X.head(200)
    _, before = fitted.predict_link(rows, se_fit=True)
    _, after = saved.predict_link(rows, se_fit=True)
    np.testing.assert_array_equal(after, before)
    assert saved.result.effective_df == fitted.result.effective_df
    assert "edit" in str(saved.summary()).lower()


@pytest.mark.pins_behaviour
def test_round_trip():
    """Pins that serialising and reloading an edited model with joblib preserves its predictions bit for bit."""
    X, _ = book()
    _, _, saved = raised()
    file = io.BytesIO()
    joblib.dump(saved, file)
    file.seek(0)
    np.testing.assert_array_equal(joblib.load(file).predict(X), saved.predict(X))


@pytest.mark.pins_behaviour
def test_session_model_untouched():
    """Pins that editing, inspecting control points and exporting leave the source fitted model unchanged."""
    X, _ = book()
    price, beta = glm().predict(X), glm().result.beta.copy()
    _, session, _ = raised()
    session.control_points("age")
    np.testing.assert_array_equal(glm().predict(X), price)
    np.testing.assert_array_equal(glm().result.beta, beta)


@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
def test_second_edit(engine):
    """If this fails, reopening a saved edited model loses the first edit, breaks a second edit or Undo, or fails to recover the fit when reversed."""
    fitted, key = (glm(), "age") if engine == "SuperGLM" else (lss("ordered"), "mean:band")
    first = opened(fitted)
    raise_low_half(first, key)
    saved, places = first.to_model(), first.terms[key].x
    if first.terms[key].levels is not None:
        places = np.array(first.terms[key].levels, dtype=object)
    session = opened(saved)
    shown = session.terms[key].edited_log_effect - first.terms[key].edited_log_effect
    assert np.ptp(shown) < AS_DRAWN
    session.select_indices(key, np.arange(session.terms[key].size)[-3:]).level_left(key)
    # Composing onto an existing edit re-reads the first edit within floating-point rounding.
    assert_saved_is_drawn(session, saved, key, rounding=1e-14)
    session.undo()
    price = log_price(saved, key, places)
    np.testing.assert_array_equal(log_price(session.to_model(), key, places), price)
    session.select_indices(key, np.arange(session.terms[key].size // 2 + 1)).shift(key, -UP)
    price = log_price(fitted, key, places)
    np.testing.assert_allclose(log_price(session.to_model(), key, places), price, atol=AS_DRAWN)


@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
def test_folds_keep_the_drawing(engine):
    """If this fails, carrying an edited curve onto a cross-validation fold with a narrower covariate range distorts the drawn shape."""
    X, y = book()
    own = ((X["age"] >= 19) & (X["age"] <= 80)).to_numpy() & (np.arange(len(X)) % 3 > 0)
    if engine == "SuperGLM":
        fitted, seen, key = glm(), y[own], "age"
        fold = SuperGLM(family="poisson", spline_penalty=1.0, terms=[s("age", k=10), REGION]).fit(
            X[own], seen
        )
    else:
        fitted, seen, key = lss(), amounts()[own], "mean:age"
        fold = gamma(s("age", k=10), rows=own)
    session = opened(fitted).select_x(key, 18, 24.99).shift(key, UP)
    drawn = session.terms[key]
    fold = model_with_edited_curves(fold, {key: drawn}, X[own], seen)
    inside = (drawn.x >= 19) & (drawn.x <= 80)
    curve = log_price(fold, key, drawn.x[inside]) - drawn.edited_log_effect[inside]
    assert np.ptp(curve) < AS_DRAWN


@pytest.mark.pins_behaviour
def test_folds_keep_a_line():
    """Pins that carrying an edited ``Numeric`` or ``Piecewise`` term onto a fold preserves its slope or knot heights."""
    X, y = book()
    young = (X["age"] <= 60).to_numpy()

    def carried(term):
        terms = [sg.term("age", term), REGION]
        full, fold = (
            SuperGLM(family="poisson", terms=terms).fit(X[rows], y[rows])
            for rows in (slice(None), young)
        )
        drawn = opened(full).select_indices("age", [0]).shift("age", UP).terms["age"]
        return drawn, model_with_edited_curves(fold, {"age": drawn}, X[young], y[young])

    drawn, fold = carried(sg.Numeric())
    slope = np.diff(log_price(fold, "age", [30.0, 31.0]))
    np.testing.assert_allclose(slope, drawn.edited_log_effect, rtol=0, atol=AS_DRAWN)
    drawn, fold = carried(Piecewise(2))
    breaks = fold._specs["age"]._knots
    moved = log_price(fold, "age", breaks) - np.interp(breaks, drawn.x, drawn.edited_log_effect)
    assert np.ptp(moved) < AS_DRAWN


def test_refit_keeps_the_drawing():
    """If this fails, refitting another term in the editor drops an untouched term's hand edit or inflates its ``ppform`` table."""
    X, y = book()
    terms = [s("age", k=10), s("month", k=6), cat("region")]
    session = opened(SuperGLM(family="poisson", spline_penalty=1.0, terms=terms).fit(X, y))
    session.select_x("age", 18, 24.99).shift("age", UP)
    session.stage_structural("knots", "month", {"count": 3, "strategy": "uniform"})
    session.refit_pending()
    assert_charted_points_are_saved(session, session.model, "age")
    table = session.to_model().rating_table_payload(X, y, continuous_kind="ppform")
    assert len(next(block for block in table.main_effects if block.name == "age").table) <= 40


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("name", ["cubic", "polynomial", "ordered lines"])
def test_refit_drops_the_edit(name):
    """Pins that refitting an edited model in Python (cloned, unpenalised or in place) drops hand edits and matches the original fit."""
    X, y = book()
    fitted = SuperGLM(family="poisson", terms=[*CURVES[name](), REGION]).fit_reml(X, y)
    session = opened(fitted)
    raise_low_half(session, CURVES[name]()[0].column)
    saved, price = session.to_model(), fitted.predict(X)
    np.testing.assert_array_equal(saved.clone_unfitted().fit_reml(X, y).predict(X), price)
    again, asked = (m.refit_unpenalised(X, y).predict(X) for m in (saved, fitted))
    np.testing.assert_array_equal(again, asked)
    np.testing.assert_array_equal(saved.fit_reml(X, y).predict(X), price)


@pytest.mark.pins_behaviour
def test_cap_follows_the_drawn_curve():
    """Pins that a relativity cap against an edited model constrains the new fit relative to the drawn curve."""
    X, _ = book()
    fitted, _, saved = raised()
    young = X["age"] < 30
    exposure = np.full(len(X), 6.0)
    price = exposure * fitted.predict(X) * np.exp(0.5 * young)
    claims = np.random.default_rng(5).poisson(price).astype(float)
    cap = sg.Constraint.fit.cap(0.9, 1.1, against=saved)
    terms = [s("age", k=14, constraint=cap), REGION]
    new = SuperGLM(family="poisson", terms=terms).fit_reml(X, claims, offset=np.log(exposure))
    ages = np.unique(X["age"])
    moved = log_price(new, "age", ages) - log_price(saved, "age", ages)
    moved = np.exp(moved - np.mean(np.interp(X["age"], ages, moved)))
    assert moved.min() > 0.9 - 1e-5
    assert moved.max() == pytest.approx(1.1, abs=1e-5)


def ruled_after_the_fit(engine, kind, rate=None):
    """Fit a model with a ``Constraint.postfit`` rule on age and an unruled month curve, returning model, response and keys."""
    X, claims = book()
    rng = np.random.default_rng(4)
    terms = [s("age", k=10, constraint=getattr(sg.Constraint.postfit, kind)), s("month", k=6)]
    if engine == "SuperLSS":
        seen = amounts() if rate is None else rng.gamma(3.0, rate / 3.0)
        model = gamma(*terms, seen=seen)
        if rate is not None:
            model.fit_reml(X, seen)
        return model, seen, "mean:age", "mean:month"
    seen = claims if rate is None else rng.poisson(rate).astype(float)
    model = SuperGLM(family="poisson", discrete=True, terms=[*terms, REGION])
    return model.fit_reml(X, seen), seen, "age", "month"


@pytest.mark.parametrize(
    "engine, kind",
    [("SuperGLM", "decreasing"), ("SuperGLM", "convex"), ("SuperLSS", "decreasing")],
)
@pytest.mark.pins_behaviour
def test_rule_leaves_an_edit_that_keeps_it(engine, kind):
    """If this fails, ``apply_shape_postfit()`` overwrites a hand-drawn curve that already satisfies its post-fit shape rule."""
    X, _ = book()
    fitted, _, age, _ = ruled_after_the_fit(engine, kind)
    session, ages = opened(fitted), np.linspace(18, 90, 721)
    if kind == "decreasing":
        session.select_indices(age, np.arange(session.terms[age].size)).isotonic(age, "decreasing")
    else:
        for low, high in ((18, 50), (50, 90)):
            session.select_x(age, low, high).linear_interpolate(age, strength=1.0)
    assert_charted_points_are_saved(session, fitted, age)
    saved = session.to_model()
    drawn = log_price(saved, age, ages)
    np.testing.assert_array_equal(log_price(saved.apply_shape_postfit(X), age, ages), drawn)


@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
def test_rule_repairs_an_edit_that_breaks_it(engine):
    """If this fails, ``apply_shape_postfit()`` fails to repair a rule-breaking hand edit via its basis projection or drops another term's edit."""
    X, _ = book()
    rate = np.exp(1.0 - 0.03 * (X["age"].to_numpy() - 18.0))
    fitted, seen, age, month = ruled_after_the_fit(engine, "decreasing", rate)
    ages, months = np.linspace(X["age"].min(), X["age"].max(), 721), np.arange(1.0, 13.0)
    before = log_price(fitted, age, ages)

    session = EditorSession.from_model(fitted, train_data=(X, seen), with_se=False)
    session.select_x(age, 30, 39.99).shift(age, np.log(1.5))
    session.select_x(month, 1, 3.5).shift(month, UP)
    saved = session.to_model().apply_shape_postfit(X)
    curve = log_price(saved, age, ages)
    assert np.max(np.diff(curve)) < 1e-9
    moved = log_price(saved, month, months) - log_price(fitted, month, months)
    np.testing.assert_allclose(moved - moved[-1], np.where(months < 4, UP, 0.0), atol=AS_DRAWN)
    if engine == "SuperLSS":
        assert np.ptp(curve - before) > 0.05
        mean = saved.predict_parameters(X)["mean"]
        assert np.mean(seen / mean) == pytest.approx(1, abs=1e-6)
    else:
        price = saved.predict(X)
        assert np.sum(price) == pytest.approx(np.sum(seen), rel=1e-6)
        ratio = np.divide(seen, price, out=np.ones_like(seen), where=seen > 0)
        deviance = 2 * np.sum(seen * np.log(ratio) - (seen - price))
        assert saved.result.deviance == pytest.approx(deviance, rel=1e-10)

    # A 2% step breaks decreasingness as drawn, while its smooth basis projection already obeys it.
    session = EditorSession.from_model(fitted, train_data=(X, seen), with_se=False)
    session.select_x(age, 40, 90).shift(age, 0.02)
    curve = log_price(session.to_model().apply_shape_postfit(X), age, ages)
    assert np.max(np.diff(curve)) < 1e-9
    moved = curve - before
    np.testing.assert_allclose(moved[(ages > 50) & (ages < 70)], 0.02, rtol=0, atol=0.005)
    np.testing.assert_allclose(moved[ages < 30], 0.0, rtol=0, atol=0.005)


@pytest.mark.pins_behaviour
def test_rule_repairs_an_edit_of_a_curve_it_made_flat():
    """Pins that a rule-breaking hand edit drawn onto a previously flattened term is still repaired by ``apply_shape_postfit()``."""
    X, _ = book()
    rate = np.exp(-1.0 + 0.02 * (X["age"].to_numpy() - 18.0))
    fitted, seen, age, _ = ruled_after_the_fit("SuperGLM", "decreasing", rate)
    fitted.apply_shape_postfit(X)
    ages = np.linspace(X["age"].min(), X["age"].max(), 721)
    assert np.ptp(log_price(fitted, age, ages)) == 0.0
    session = EditorSession.from_model(fitted, train_data=(X, seen), with_se=False)
    session.select_x(age, 60, 90).shift(age, UP)
    curve = log_price(session.to_model().apply_shape_postfit(X), age, ages)
    assert np.max(np.diff(curve)) < 1e-9


def test_closed_ends():
    """If this fails, editing or resetting one end of a closed curve leaves the two ends of the turn apart."""
    session = opened(glm("closed")).select_x("month", 10, 13).shift("month", UP)
    drawn = session.terms["month"].edited_log_effect
    assert drawn[0] == drawn[-1]
    assert_charted_points_are_saved(session, glm("closed"), "month")
    session.reset("month")
    np.testing.assert_array_equal(drawn, session.terms["month"].original_log_effect)


def test_beyond_the_data():
    """If this fails, raising a stretch up to the top of the data fails to hold that shift at values beyond the training range."""
    session = opened(glm()).select_x("age", 75, 90).shift("age", UP)
    beyond = [95.0, 120.0]
    moved = log_price(session.to_model(), "age", beyond) - log_price(glm(), "age", beyond)
    np.testing.assert_allclose(moved, UP, rtol=0, atol=AS_DRAWN)


def test_levelled_end():
    """If this fails, levelling a stretch up to the end of the data holds a flat height past it instead of keeping the boundary shift."""
    fitted = glm("polynomial")
    session = opened(fitted).select_x("age", 75, 90).level_left("age")
    curve, ages = session.terms["age"], [90.0, 95.0, 100.0]
    change = log_price(session.to_model(), "age", ages) - log_price(fitted, "age", ages)
    want = curve.edited_log_effect[-1] - curve.original_log_effect[-1]
    np.testing.assert_allclose(change, want, atol=1e-6)


@pytest.mark.pins_behaviour
def test_table_past_a_clipped_end():
    """If this fails, exporting a clipped curve raised beyond its clip point leaves the raise out of the polynomial rating table."""
    X, _ = book()
    age = sg.s("age", knots=[26, 36, 50, 65], boundary=(18, 80), extrapolation="clip")
    saved = opened(gamma(age)).select_x("mean:age", 85, 90).shift("mean:age", UP).to_model()
    rows = X.iloc[[0] * 6].assign(age=[79.0, 81.0, 84.9, 87.0, 90.0, 95.0])
    table = saved.rating_table_payload(X)
    assert not table.omitted
    want = saved.predict_parameters(rows)["mean"]
    np.testing.assert_allclose(consume(table.parameters[0], rows)[0], want, rtol=1e-8)


@pytest.mark.pins_behaviour
def test_line_of_ordered_segments_meets_its_points():
    """If this fails, the curve drawn over segmented ordered levels misses a level raised by hand."""
    X, y = book()
    term = ordered(sg.Piecewise(breaks=["30-39"], degrees=[2, 1]))
    fitted = sg.SuperGLM(family="poisson", terms=[term, REGION]).fit(X, y)
    saved = opened(fitted).select_indices("band", [5]).shift("band", UP).to_model()
    shown = saved.term_inference("band", with_se=False)
    line = shown.smooth_curve
    met = np.interp(line.level_x, line.x, line.log_relativity)
    np.testing.assert_allclose(met, shown.log_relativity, atol=0.005)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("kind", ["jump", "kink"])
@pytest.mark.parametrize("key", ["age", "mean:age"])
def test_size_of_an_edited_point(kind, key):
    """If this fails, an edit starting at a jump or a kink leaves the size in the summary or reopened editor, or the exported polynomial table, disagreeing with predictions."""
    X, y = book()
    at, step = (25.0, 0.0) if kind == "jump" else (65.0, 1e-5)
    fitted = (lss if ":" in key else glm)(kind)
    saved = opened(fitted).select_x(key, at, at + 14).shift(key, UP).to_model()
    if kind == "jump":
        size = np.diff(log_price(saved, key, [np.nextafter(at, 0), at]))[0]
    else:
        size = np.diff(log_price(saved, key, [at - step, at, at + step]), n=2)[0] / step
    if ":" in key:
        rows = saved.summary().set_index(["parameter", "term"]).loc["mean"]
        reported = rows[rows.index.str.contains(kind)].estimate.iloc[0]
        table = consume(saved.rating_table_payload(X).parameters[0], X)[0]
        predicted = saved.predict_parameters(X)["mean"]
    else:
        reported = saved.summary().to_dict()["points"][0]["size"]
        table = _predict_from_payload(_payload(saved, X, y, None, "mean", "ppform"), X)
        predicted = saved.predict(X)
    reopened = opened(saved).terms[key].metadata["points"][0]["size"]
    np.testing.assert_allclose([reported, reopened], size, atol=1e-6)
    np.testing.assert_allclose(table, predicted, rtol=1e-8)


def test_linear_term_of_a_superlss():
    """If this fails, editing or resetting part of a ``SuperLSS`` linear term shows a different line on screen from what the model saves."""
    fitted = gamma(sg.term("age", sg.Numeric()))
    session = opened(fitted).select_x("mean:age", 18, 24.99).shift("mean:age", UP)
    term = session.terms["mean:age"]
    assert abs(term.edited_log_effect[0] - term.original_log_effect[0]) > 0.01
    assert_charted_points_are_saved(session, fitted, "mean:age")
    session.reset("mean:age")
    assert_charted_points_are_saved(session, fitted, "mean:age")


@pytest.mark.pins_behaviour
def test_ruled_curve_of_a_superlss():
    """Pins that editing a ``SuperLSS`` curve under a fit-time rule projects onto the nearest feasible curve in the coefficients."""
    fitted = gamma(s("age", k=10, constraint=sg.Constraint.fit.decreasing))
    session = opened(fitted).select_x("mean:age", 40, 60).shift("mean:age", UP)
    assert np.max(np.diff(session.terms["mean:age"].edited_log_effect)) < 1e-9
    assert_charted_points_are_saved(session, fitted, "mean:age")
    assert not np.array_equal(session.to_model().coef_, fitted.coef_)


@pytest.mark.parametrize("key", ["age", "band", "mean:age", "mean:band"])
def test_contributions_hold_the_edit(key):
    """If this fails, ``term_contributions()`` omits hand edits, misplaces an ordered base-level shift, or fails to sum to ``predict_link()``."""
    parameter, _, column = key.rpartition(":")
    # Age 25 sits on the fade-out between edited and unedited grid points.
    rows = book()[0].query("age != 25").head(300)
    fitted = (lss if parameter else glm)("cubic" if column == "age" else "ordered")
    session, at_base = opened(fitted), 0.0
    if column == "age":
        session.select_x(key, 18, 24.99).shift(key, UP)
        asked = np.where(rows["age"] < 25, UP, 0.0)
    else:
        base, levels = session.model._specs[key]._base_level, session.terms[key].levels
        chosen = levels.index(base) + np.array([0, 1])
        session.select_indices(key, chosen).shift(key, UP)
        at_base = UP
        asked = np.where(rows["band"].isin([levels[i] for i in chosen]), UP, 0.0) - at_base
    saved = session.to_model()

    def of(found):
        return found[parameter] if parameter else found

    before, after = (of(m.term_contributions(rows, reference=None)) for m in (fitted, saved))
    np.testing.assert_allclose(after[column] - before[column], asked, rtol=0, atol=AS_DRAWN)
    moved = after["Intercept"] - before["Intercept"]
    np.testing.assert_allclose(moved, at_base, rtol=0, atol=AS_DRAWN)
    for reference in (None, rows.iloc[[0]]):
        parts = of(saved.term_contributions(rows, reference=reference)).sum(axis=1)
        whole = of(saved.predict_link(rows, reference=reference))
        np.testing.assert_allclose(parts, whole, rtol=0, atol=1e-12)


@pytest.mark.parametrize("name", ["cubic", "ordered"])
@pytest.mark.pins_behaviour
def test_draws_hold_the_edit(name):
    """If this fails, ``posterior_bounds()``, ``posterior_predictive()`` or ``term_inference()`` on an edited ``SuperLSS`` omits the drawn curve."""
    fitted, rows = lss(name), book()[0].query("age != 25").head(40)
    key = f"mean:{CURVES[name]()[0].column}"
    session = next(edit_three_ways(fitted, key))
    saved = session.to_model()
    factor = np.where(rows["age"] < 25, 1.10, 1.0)
    draws = dict(n_draws=60, seed=3)
    before, after = (m.posterior_bounds(rows, "mean", **draws) for m in (fitted, saved))
    np.testing.assert_allclose(after, before.mul(factor, axis=0), rtol=AS_DRAWN)
    before, after = (m.posterior_predictive(rows, **draws) for m in (fitted, saved))
    np.testing.assert_allclose(after, before * factor, rtol=AS_DRAWN)
    before, after = (m.term_inference(*key.split(":")) for m in (fitted, saved))
    places = after.x if after.levels is None else after.levels
    moved, asked = after.effect - before.effect, drawn_change(session, fitted, key, places)
    np.testing.assert_allclose(moved, asked, rtol=0, atol=AS_DRAWN)
