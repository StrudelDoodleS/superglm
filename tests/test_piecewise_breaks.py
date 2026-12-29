"""A break of a ``Piecewise`` line that the fit finds, against the same line with it typed."""

import itertools

import matplotlib
import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import EditorSession
from superglm.editor.payloads import session_payload
from superglm.export.rating_tables import build_rating_table_payload

matplotlib.use("Agg")

C = sg.Constraint.fit
BM = np.arange(50.0, 151.0)


def book(knee=70, n=3000):
    rng = np.random.default_rng(1)
    X = pd.DataFrame({"bm": rng.choice(BM, n), "other": rng.uniform(0, 1, n)})
    eta = -0.8 + 0.04 * np.minimum(X.bm - 50, knee - 50) - 0.006 * np.maximum(X.bm - 100, 0)
    return X, rng.negative_binomial(3, 3 / (3 + np.exp(eta + 0.3 * X.other))).astype(float)


def line(*breaks, **options):
    return sg.term("bm", sg.Piecewise(breaks=list(breaks), **options))


def glm(*breaks, discrete=False, **options):
    terms = [line(*breaks, **options), "other"]
    return sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms, discrete=discrete)


def lss(*breaks, discrete=False, **options):
    family = sg.NegativeBinomialLS()
    mean = family.mean(line(*breaks, **options), "other")
    return sg.SuperLSS(family, mean, family.theta(line(*breaks)), discrete=discrete)


def mean_of(model, X):
    return model.predict(X) if isinstance(model, sg.SuperGLM) else model.predict_parameters(X)


# The breaks with one found at ``p``, and the rules on the line.
LINES = {
    "alone": lambda p: ((p,), {}),
    "among typed": lambda p: ((60, p, 100), {}),
    "a capped line": lambda p: ((p, 100), {"constraint": C.cap(0.8, 1.25)}),
    "below a level stretch": lambda p: ((p, 100), {"constraint": C.flat.above(100)}),
    "a rule ends there": lambda p: ((p,), {"constraint": C.increasing.below(p) & C.flat.above(p)}),
}


ENGINES = {
    f"{name}-{engine.__name__}-{method}": (line, engine, method, discrete)
    for at, (name, line) in enumerate(LINES.items())
    for engine, method, discrete in (
        (glm, "fit_reml", True),
        [(lss, "fit_reml", False), (lss, "fit", True)][at % 2],
    )
}


@pytest.mark.parametrize("declare, engine, method, discrete", ENGINES.values(), ids=ENGINES)
def test_the_fit_is_the_one_with_the_break_typed(declare, engine, method, discrete):
    X, y = book()
    point = sg.change_point(within=(66, 72))

    def fitted(at):
        breaks, options = declare(at)
        return getattr(engine(*breaks, discrete=discrete, **options), method)(X, y)

    found = fitted(point)
    report = found.change_point(point)
    assert report.candidates == (66.0, 67.0, 68.0, 69.0, 70.0, 71.0, 72.0)
    typed = fitted(report.position)
    np.testing.assert_allclose(mean_of(found, X), mean_of(typed, X), rtol=1e-9)


@pytest.mark.parametrize("declare", LINES.values(), ids=LINES)
def test_each_place_is_compared_on_its_own_fit(declare):
    """On weights too, which move the knot a cap is measured from."""
    X, y = book()
    weight = np.where(X.bm > 110, 20.0, 1.0)
    point = sg.change_point(within=(62, 80))

    def fitted(at):
        breaks, options = declare(at)
        return glm(*breaks, **options).fit(X, y, sample_weight=weight)

    report = fitted(point).change_point(point)
    deviance = np.array([fitted(at).result.deviance for at in report.candidates])
    assert report.position == report.candidates[int(np.argmin(deviance))]
    np.testing.assert_allclose(report.criterion, deviance - deviance.min(), atol=2e-3)


def test_a_bend_on_the_whole_line_is_kept_at_each_place():
    """The line without a break has no bend to hold. The data bend down most, at 70."""
    X, _ = book()
    eta = 0.05 * np.minimum(X.bm - 50, 20) + 0.02 * np.maximum(X.bm - 110, 0) - 0.5
    y = np.random.default_rng(2).poisson(np.exp(eta)).astype(float)
    point = sg.change_point()
    found = glm(point, constraint=C.convex).fit(X, y)
    deviance = [glm(at, constraint=C.convex).fit(X, y).result.deviance for at in (70, 80, 90, 100)]
    assert found.change_point(point).position > 100
    assert found.result.deviance < min(deviance) - 1.0


def test_the_places_are_the_values_between_the_breaks_beside_it():
    X, y = book(n=1000)
    low, high = sg.change_point(), sg.change_point()
    model = glm(60, low, 75, 100, high).fit(X, y, sample_weight=(X.bm < 140) * 1.0)
    first, second = model.change_point(low), model.change_point(high)
    # 14 and 38 values are 532 places for the two of them, so the 38 are cut to 35.
    assert first.candidates == tuple(BM[11:25]) and len(second.candidates) == 35
    assert first.combinations == 14 * 35
    assert 100 < min(second.candidates) and max(second.candidates) < 139


def test_two_breaks_stay_in_order_and_share_the_places_the_search_has_room_for():
    X, y = book()
    X.loc[:1500, "bm"] = 80.0  # half the rows, so most of their quantiles
    low, high = sg.change_point(), sg.change_point()
    model = glm(low, high).fit(X, y)
    report = model.change_point(low)
    assert report.position < model.change_point(high).position
    assert report.combinations == 32 * 31 / 2 and not report.left_out
    X["bm"] += np.random.default_rng(2).uniform(0, 1, len(X))
    assert len(glm(low).fit(X.iloc[::4], y[::4]).change_point(low).candidates) == 500


@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
@pytest.mark.parametrize(
    "places, seed, slope",
    [pytest.param(14, 93, 0.65, marks=pytest.mark.pins_behaviour), (26, 124, 0.36)],
)
def test_opposite_breaks_on_two_related_inputs_are_those_of_least_squares(
    places, seed, slope, engine
):
    """Correlated opposing breaks match exact least squares both exhaustively (196 pairs) and via search (676)."""
    rng, top = np.random.default_rng(seed), places + 1
    x = rng.integers(0, top + 1, 320).astype(float)
    z = np.clip(np.rint(x + rng.standard_normal(320) * top / 15), 0, top)
    bend = round(0.8 * top)
    y = 5 + slope * (abs(x - bend) - abs(z - bend)) + rng.standard_normal(320)

    def rss(a, b):
        hinges = np.maximum(x - a, 0), np.maximum(z - b, 0)
        design = np.column_stack([np.ones(320), x, z, *hinges])
        return np.sum((y - design @ np.linalg.lstsq(design, y)[0]) ** 2)

    terms = [sg.term(name, sg.Piecewise(breaks=[sg.change_point()])) for name in "xz"]
    if engine == "SuperLSS":
        family = sg.GaussianLS()
        model = sg.SuperLSS(family, family.location(*terms), family.scale())
    else:
        model = sg.SuperGLM(family="gaussian", selection_penalty=0.0, terms=terms)
    found = model.fit(pd.DataFrame({"x": x, "z": z}), y).change_points
    best = min(itertools.product(range(1, top), repeat=2), key=lambda pair: rss(*pair))
    assert tuple(report.position for report in found) == best
    assert (found[0].combinations == places**2) == (places**2 <= 500)


def test_every_reader_shows_the_break():
    X, y = book()
    point = sg.change_point(within=(60, 99))
    model = glm(point, 100).fit(X, y)
    at = model.change_point(point).position
    text = " ".join(str(model.summary()).split())
    assert f"Change point on bm: {at:g}, the position that fits best of the 40" in text
    rows = {row.name: row for row in model.summary()._coef_rows}
    # Its place was chosen on these data, so no row of the line has a test.
    assert rows[f"bm[{at:g}]"].se > 0 and rows[f"bm[{at:g}]"].p is rows["bm"].wald_p is None
    assert model.drop1(X, y).set_index("feature").p_value.isna().to_dict() == {
        "bm": True,
        "other": False,
    }
    other = lss(point).fit(X, y).summary().set_index(["parameter", "term"])
    assert np.isnan(other.loc[("mean", "bm"), "p_value"])
    marks = [x for x in model.plot("bm").axes[0].lines if x.get_label() == "Change point"]
    assert [x.get_xdata()[0] for x in marks] == [at]
    assert at in model.term_inference("bm").x
    table = build_rating_table_payload(model, X, y).main_effects[0].table
    assert at in table.iloc[:, 0].tolist()
    session = EditorSession.from_model(model, train_data=(X, y, None))
    (found,) = session_payload(session)["bm"]["marks"]["found"]
    assert found["position"] == at


def test_a_refit_looks_again():
    point = sg.change_point(within=(60, 99))
    first = glm(point).fit(*book())
    X, y = book(knee=90)
    again, anew = first.clone_unfitted().fit(X, y), glm(point).fit(X, y)
    assert again.change_point(point).position == anew.change_point(point).position
    assert again.change_point(point).position > first.change_point(point).position


def test_a_break_that_cannot_be_found_is_refused_where_it_is_written():
    point = sg.change_point()
    with pytest.raises(ValueError, match="no degrees= beside a break the fit finds; drop degrees="):
        sg.Piecewise(breaks=[60, point], degrees=[1, 1, 0])
    basis = sg.Piecewise(breaks=["b", point])
    with pytest.raises(ValueError, match="basis= of an ordered term; name the level"):
        sg.OrderedCategorical(order=list("abcd"), basis=basis)
    with pytest.raises(ValueError, match=r"'bm'.* 0 positions to search; widen within=, or type"):
        glm(60, sg.change_point(within=(70.2, 70.8))).fit(*book())
