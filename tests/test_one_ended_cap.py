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
from superglm.solvers import constrained_qp as qp
from superglm.solvers import rank

C = sg.Constraint.fit
FLOOR, CEILING = C.cap(0.9, None), C.cap(None, 1.1)
EFFECT = dict(zip("ABCDE", [0.0, 0.5, -0.5, -0.3, 0.4], strict=True))


@functools.cache
def _rows():
    rng = np.random.default_rng(3)
    n = 1200
    X = pd.DataFrame({"x": rng.uniform(0, 10, n), "area": rng.choice(list("ABCDE"), n)})
    X["band"] = rng.choice(list("ABCDE"), n)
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


def test_a_bound_of_one_is_for_levels_and_not_for_a_curve():
    """Pin that a spline refuses any cap bound at 1 in SuperGLM and SuperLSS while levels allow it.

    Without it, a two-sided cap at 1 fits a flat curve or SuperLSS drops every rule on the term.
    """
    assert _levels(C.cap(1, None))[1].min() == pytest.approx(1.0)
    against = {0: 1.0, 10: 1.5}
    for rule in (C.cap(1, None), C.cap(1, None, against=against), C.cap(1, 1.5), C.cap(0.5, 1)):
        curve = sg.s("x", constraint=rule)
        with pytest.raises(ValueError, match="averages 1.0, so the curve could only be flat"):
            sg.SuperGLM(family="poisson", terms=[curve]).fit(*_rows()[:2])
    curve = sg.s("x", constraint=C.increasing & C.cap(1, 1.5))
    with pytest.raises(ValueError, match="averages 1.0, so the curve could only be flat"):
        sg.SuperLSS(sg.PoissonLS(), mean=[curve]).fit(*_rows()[:2])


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


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("family", ["poisson", "nb2", "poisson without a smooth"])
def test_a_capped_level_seen_with_one_partner_costs_little(family, method, monkeypatch, caplog):
    """A capped level seen only with one partner fits without saddle SVDs or full-width row QRs.

    Level E appears only with b == 'S', so its column copies its cell's; its rows still satisfy
    the free score equation while its main-effect relativity sits at the cap ceiling of 1.2.
    """
    rng = np.random.default_rng(4)
    n = 1200
    X = pd.DataFrame(
        {name: rng.choice(list(s), n) for name, s in {"a": "ABCDE", "b": "PQRS"}.items()}
    )
    X = X.assign(b=X["b"].where(X["a"] != "E", "S"), x=rng.uniform(18, 85, n))
    y = rng.poisson(
        np.exp(X["a"].map(dict(zip("ABCDE", [0, 0.3, -0.4, 0.1, 0.6]))) + np.sin(X["x"] / 11))
    )
    widths, qr = [], rank._tsqr_weighted_factor

    def watched(chunks, *args, **kwargs):
        first, *rest = chunks
        widths.append(first[2].shape[1])
        return qr(iter([first, *rest]), *args, **kwargs)

    monkeypatch.setattr(rank, "_tsqr_weighted_factor", watched)
    monkeypatch.setattr(qp, "_solve_saddle_least_squares", lambda *args: pytest.fail("SVD"))
    a, b = sg.cat("a", base="A", constraint=C.cap(0.9, 1.2)), sg.cat("b", base="P")
    terms = [sg.s("x", k=8), a, b, sg.interaction(a, b)]
    if family == "poisson without a smooth":
        family, terms = "poisson", terms[1:]
    family = sg.families.nb2(theta=2.0) if family == "nb2" else family
    model = getattr(sg.SuperGLM(family=family, selection_penalty=0.0, terms=terms), method)(X, y)
    assert max(widths, default=0) <= 2 and "SVD" not in caplog.text
    only = X["a"] == "E"
    weight = 1 / (1 + model.predict(X) / 2) if family != "poisson" else np.ones(len(X))
    assert (weight * (y - model.predict(X)))[only].sum() == pytest.approx(
        0, abs=1e-6 * y[only].sum()
    )
    whole = np.divide(*model.predict(pd.DataFrame({"a": ["E", "A"], "b": "S", "x": 50.0})))
    own = model.relativities()["a"].set_index("level")["relativity"]["E"]
    assert whole > 1.25 and own == pytest.approx(1.2, rel=1e-8)


@pytest.mark.pins_behaviour
def test_a_ceiling_leaves_a_cell_of_little_weight_its_own_rate():
    """Pin that a copied capped level still converges to every cell's observed rate.

    Even when one cell carries a millionth of the weight of two others, level E (seen only with
    b == 'R') stays within its relativity ceiling while its cell absorbs the remainder.
    """
    X = pd.DataFrame({"a": list("AAEBBCC"), "b": list("PRRPRPR")})
    rate = np.array([2.0, 1.0, 2.0, 2.1, 1.8, 1.96, 2.4])
    weight = np.array([1e6, 1.0, 1e6, 5e3, 3e3, 8e3, 1.8e3])
    a, b = sg.cat("a", base="A", constraint=CEILING), sg.cat("b", base="P")
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[a, b, sg.interaction(a, b)])
    model.fit(X, rate, sample_weight=weight, tol=1e-14)
    assert model.result.converged
    np.testing.assert_allclose(model.predict(X), rate, rtol=1e-9)


@pytest.mark.parametrize("ruled", ["a", "b"])
def test_a_copied_level_leaves_another_its_robust_standard_error(ruled):
    """A copied level must not blank the robust standard error of a weakly identified level.

    Level E copies its cell while one light row (b == 'P') identifies D, whose HC0 variance is
    known in closed form; the grey-subspace projection runs only when the copied factor has the
    relativity cap.
    """
    rng = np.random.default_rng(1)
    n = 1200
    X = pd.DataFrame({"a": rng.choice(list("ABCDE"), n), "b": rng.choice(list("PQR"), n)})
    X.loc[X["a"].isin(["D", "E"]), "b"] = "R"
    X.iloc[-1] = ["D", "P"]
    weight = np.r_[np.ones(n - 1), 1e-6]
    y = np.r_[rng.poisson(2.0, n - 1), 2].astype(float)
    a, b = (
        sg.cat(n, base=base, constraint=C.cap(0.3, 3.0) if n == ruled else None)
        for n, base in ("aA", "bP")
    )
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=[a, b, sg.interaction(a, b)])
    covariance = model.fit(X, y, sample_weight=weight).sandwich_covariance()
    variance = 0.0
    for level in "AD":
        at = (X["a"] == level) & (X["b"] == "P")
        score = weight[at] * (y[at] - np.average(y[at], weights=weight[at]))
        variance += np.sum(score**2) / np.sum(weight[at] * y[at]) ** 2
    assert covariance.se[3] == pytest.approx(np.sqrt(variance), rel=1e-5)
    assert np.flatnonzero(np.isnan(covariance.se)).tolist() == [4, 12]
    decided = model.result.rank_info.augmented
    assert (decided.grey_subspace is not None) == (ruled == "a")
    null = np.abs(decided.null_basis()[:, 0])  # Null vector pairs E with its cell, leaving D out.
    assert null[2] <= 1e-14 * null[3]


def test_the_two_sides_change_places_on_the_overdispersion():
    assert _on_overdispersion(C.cap(0.8, None)) == "cap(None, 1.25)"
    assert _on_overdispersion(C.cap(None, 1.25)) == "cap(0.8, None)"
