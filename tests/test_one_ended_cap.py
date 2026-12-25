"""A cap with one side open, on an ordinary term: ``cap(0.9, None)`` and ``cap(None, 1.1)``."""

import functools
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.diagnostics.separation import SeparationWarning
from superglm.editor.lss.rules import _on_overdispersion

C = sg.Constraint.fit
FLOOR, CEILING = C.cap(0.9, None), C.cap(None, 1.1)
EFFECT = dict(zip("ABCDE", [0.0, 0.5, -0.5, -0.3, 0.4], strict=True))


@functools.cache
def _rows():
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"x": rng.uniform(0, 10, 4000), "area": rng.choice(list("ABCDE"), 4000)})
    X["band"] = rng.choice(list("ABCDE"), 4000)
    eta = 0.5 * np.sin(X["x"]) + X["area"].map(EFFECT) + X["band"].map(EFFECT)
    return X, rng.poisson(np.exp(0.5 + eta)).astype(float), rng.gamma(4.0, np.exp(eta) / 4.0)


def _relativities(rule, engine):
    """Those of a spline, a set of levels and an ordered term, each under ``rule``."""
    X, count, amount = _rows()
    basis = sg.Spline(kind="cr", n_knots=3, constraint=rule)
    band = sg.OrderedCategorical(order=list("ABCDE"), basis=basis, base="A")
    area = sg.cat("area", base="A", constraint=rule)
    terms = [sg.s("x", k=9, constraint=rule), area, sg.term("band", band)]
    binned, gamma = "binned" in engine, sg.GammaLS()
    if "lss" in engine:
        model = sg.SuperLSS(gamma, gamma.mean(*terms), gamma.scale(area), discrete=binned)
        model.fit_reml(X, amount)
        return {name: model.term_inference("mean", name).multiplier for name in X}
    model = sg.SuperGLM(family="poisson", terms=terms, discrete=binned)
    model.fit_reml(X, count) if binned else model.fit(X, count)
    return {name: model.term_inference(name, with_se=False).relativity for name in X}


@pytest.mark.parametrize("engine", ["exact", "binned", "lss", "lss binned"])
def test_the_bounded_side_holds_and_the_other_is_free(engine):
    floor, ceiling = _relativities(FLOOR, engine), _relativities(CEILING, engine)
    for term in floor:
        assert floor[term].min() >= 0.9 * (1 - 1e-9) and floor[term].max() > 1.2
        assert ceiling[term].max() <= 1.1 * (1 + 1e-9) and ceiling[term].min() < 0.8


def _levels(rule, empty="", method="fit", crossed=False):
    """Poisson counts by area, with no response on the rows ``empty`` picks, and its warnings."""
    X, count, _ = _rows()
    terms = [sg.s("x", k=8), sg.cat("area", base="A", constraint=rule)]
    if crossed:
        terms += [band := sg.cat("band", base="A"), sg.interaction(terms[1], band)]
    model = sg.SuperGLM(family="poisson", terms=terms)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(model, method)(X, np.where(X.eval(empty), 0.0, count) if empty else count)
    table = model.relativities()["area"].set_index("level")["relativity"]
    return model, table, any(issubclass(each.category, SeparationWarning) for each in caught)


def test_a_floor_of_one_is_for_levels_and_not_for_a_curve():
    assert _levels(C.cap(1, None))[1].min() == pytest.approx(1.0)
    for given in (None, {0: 1.0, 10: 1.5}):
        curve = sg.s("x", constraint=C.cap(1, None, against=given))
        with pytest.raises(ValueError, match="averages 1.0, so the curve could only be flat"):
            sg.SuperGLM(family="poisson", terms=[curve]).fit(*_rows()[:2])


def test_at_most_ten_percent_above_last_years():
    last_year = pd.Series({"A": 1.0, "B": 1.2, "C": 1.0, "D": 1.0, "E": 1.0})
    ratio = _levels(C.cap(None, 1.1, against=last_year))[1] / last_year
    assert ratio["B"] == pytest.approx(1.1) and ratio["C"] < 0.8


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize(
    "empty, rule, warned",
    [("E", CEILING, True), ("E", FLOOR, False), ("A", FLOOR, True), ("A", CEILING, False)],
)
def test_only_a_floor_stops_a_level_with_no_responses(empty, rule, warned, method):
    """The other way round for the base, A: the other levels' ceiling is what keeps it up."""
    model, table, said = _levels(rule, empty=f"area == '{empty}'", method=method)
    assert said == warned
    assert rule is FLOOR or table.max() <= 1.1 * (1 + 1e-9)
    saved = pickle.loads(pickle.dumps(model)).term_inference("area")
    assert (saved.separated is not None) == warned
    if method == "fit_reml" and rule is CEILING:
        assert bool(model.result.held_level_columns) == warned


@pytest.mark.parametrize("rule, warned", [(CEILING, True), (FLOOR, False)])
def test_only_a_floor_that_reaches_stops_a_cell_with_no_responses(rule, warned):
    cell = "area == 'C' & band == 'D'"
    assert _levels(rule.with_interactions, cell, crossed=True)[2] == warned


def test_a_ceiling_that_does_not_bind_leaves_a_cross_with_empty_cells_as_it_was():
    rng = np.random.default_rng(2)
    X = pd.MultiIndex.from_product([list("ABCDE"), list("PQRST"), range(40)]).to_frame(index=False)
    X = X.set_axis(["a", "b", "x"], axis=1).assign(x=rng.uniform(18, 85, 1000))
    y = rng.poisson(0.1 * np.exp(0.7 * np.sin(X["x"] / 11)))
    assert X[["a", "b"]][y > 0].drop_duplicates().shape[0] == 22  # of 25 cells
    fits = []
    for rule in (None, C.cap(None, 100).with_interactions):
        a, b = sg.cat("a", base="A", constraint=rule), sg.cat("b", base="P")
        terms = [sg.s("x", k=8), a, b, sg.interaction(a, b)]
        with pytest.warns(SeparationWarning):
            model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms).fit_reml(X, y)
        assert model._solver_pirls_result().converged
        assert model.result.converged == model.diagnostics()["_model"]["converged"]
        fits.append(model.predict(X)[y > 0])
    np.testing.assert_allclose(*fits, rtol=1e-2)


def test_the_two_sides_change_places_on_the_overdispersion():
    assert _on_overdispersion(C.cap(0.8, None)) == "cap(None, 1.25)"
    assert _on_overdispersion(C.cap(None, 1.25)) == "cap(0.8, None)"
