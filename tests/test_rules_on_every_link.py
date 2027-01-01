"""NEON: Caps, step limits and anchors off the log link: odds ratios on a logit, amounts elsewhere."""

import functools
import pickle
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.special import expit, log_ndtr
from scipy.stats import norm

import superglm as sg
from superglm.editor import EditorSession
from superglm.editor.payloads import session_payload

C = sg.Constraint.fit
EFFECT = dict(zip("ABCDE", [0.0, 0.9, -0.9, 0.3, -0.2], strict=True))
GLM = {"logit": "binomial", "probit": "binomial", "identity": "gaussian", "sqrt": "poisson"}
# NEON: The family, its parameter and whether that parameter's link is a logit.
LSS = {
    "location": (sg.GaussianLS, "location", False),
    "zero part": (lambda: sg.Hurdle(sg.PoissonLS()), "zero", True),
    "share": (sg.BetaLSS, "mean", True),
}
CASES = [*GLM, *LSS]
GRID = np.linspace(0.0, 10.0, 401)


def _odds(case):
    """NEON: Whether the term shows an odds ratio in ``case``, and not an amount added."""
    return case == "logit" or (case in LSS and LSS[case][2])


@functools.cache
def _rows(case, n=3000):
    """NEON: Rows whose linear predictor is a wave in ``x`` plus an effect of ``area``."""
    rng = np.random.default_rng(7)
    X = pd.DataFrame({"x": rng.uniform(0, 10, n), "area": rng.choice(list("ABCDE"), n)})
    eta = 0.6 * np.sin(X["x"]) + X["area"].map(EFFECT)
    X = X.assign(typed=0.0)
    if case == "logit":
        return X, rng.binomial(1, expit(eta)).astype(float)
    if case == "probit":
        return X, rng.binomial(1, norm.cdf(eta)).astype(float)
    if case == "sqrt":
        return X, rng.poisson((2.0 + eta) ** 2).astype(float)
    if case == "zero part":
        return X, np.where(rng.random(n) < expit(eta), 0.0, 1.0 + rng.poisson(1.5, n))
    if case == "share":
        return X, np.clip(rng.beta(8 * expit(eta), 8 * expit(-eta)), 1e-6, 1 - 1e-6)
    return X, rng.normal(eta, 0.5)


def _fitted(case, terms, X=None):
    """NEON: The model of ``case`` with ``terms`` on its parameter, and that linear predictor.

    The column ``typed`` is an offset on it.
    """
    rows, y = _rows(case)
    X = rows if X is None else X
    if case in GLM:
        model = sg.SuperGLM(family=GLM[case], link=case, selection_penalty=0.0, terms=terms)
        model.fit(X, y, offset=X["typed"].to_numpy(), tol=1e-12)
        link = model._link.link
        return model, lambda at: link(np.asarray(model.predict(at, offset=at["typed"].to_numpy())))
    make, parameter, _ = LSS[case]
    family = make()
    names = [each.name for each in family.parameters]
    declared = {name: () for name in names} | {parameter: terms}
    predictors = [
        getattr(family, name)(*declared[name], **({"offset": "typed"} if name == parameter else {}))
        for name in names
    ]
    model = sg.SuperLSS(family, *predictors).fit(X, y, lambdas=1.0, inner_tol=1e-10)
    return model, lambda at: model.predict_link(at)[parameter].to_numpy()


def _curve(case, rule=None, X=None):
    """NEON: The model and its curve of ``x`` over ``GRID``, from its average on the rows."""
    x = sg.s("x", kind="ps", knots=[2, 4, 6, 8], boundary=(0, 10), constraint=rule)
    model, eta = _fitted(case, [x], X)
    at = pd.DataFrame({"x": GRID, "area": "A", "typed": 0.0})
    return model, eta(at) - eta(_rows(case)[0]).mean()


def _effects(eta):
    """NEON: Each area's effect against A."""
    at = eta(pd.DataFrame({"x": 5.0, "area": list("ABCDE"), "typed": 0.0}))
    return dict(zip("ABCDE", at - at[0], strict=True))


@pytest.mark.parametrize("case", CASES)
def test_a_capped_level_is_the_level_typed_at_its_bound(case):
    """NEON: Guards against a bound read in the wrong unit, or dropped: the fit is then another."""
    lo, hi = (0.6, 1.5) if _odds(case) else (-0.5, 0.4)
    floor, ceiling = np.log([lo, hi]) if _odds(case) else (lo, hi)
    x = sg.s("x", k=6)
    _, free = _fitted(case, [x, sg.cat("area", base="A")])
    _, held = _fitted(case, [x, sg.cat("area", base="A", constraint=C.cap(lo, hi))])
    assert _effects(free)["B"] > ceiling + 0.1 and _effects(free)["C"] < floor - 0.1
    effects = _effects(held)
    assert effects["B"] == pytest.approx(ceiling, abs=1e-9)
    assert effects["C"] == pytest.approx(floor, abs=1e-9)
    assert all(floor - 1e-9 <= effect <= ceiling + 1e-9 for effect in effects.values())
    X = _rows(case)[0]
    typed = X.assign(
        typed=X["area"].map({"B": ceiling, "C": floor}).fillna(0.0),
        area=X["area"].replace({"B": "A", "C": "A"}),
    )
    _, same = _fitted(case, [x, sg.cat("area", base="A")], typed)
    np.testing.assert_allclose(held(X), same(typed), rtol=0, atol=1e-6)


@pytest.mark.parametrize("case", CASES)
def test_a_curve_keeps_its_cap_its_slope_limit_and_its_anchor(case):
    """NEON: Guards against a rule on a curve read as a factor where the term adds."""
    odds = _odds(case)
    cap = C.cap(0.8, 1.25) if odds else C.cap(-0.1, 0.12)
    step = C.max_step(0.3, 0.2, per=1)
    _, free = _curve(case)
    floor, ceiling = np.log([0.8, 1.25]) if odds else (-0.1, 0.12)
    _, capped = _curve(case, cap)
    assert free.min() < floor - 0.1 and free.max() > ceiling + 0.1
    assert floor - 1e-8 <= capped.min() < 0.9 * floor and 0.9 * ceiling < capped.max()
    assert capped.max() <= ceiling + 1e-8
    fall, rise = np.log([0.8, 1.3]) if odds else (-0.2, 0.3)
    slopes, limited = (np.diff(f) / np.diff(GRID) for f in (free, _curve(case, step)[1]))
    assert slopes.min() < fall - 0.05 and slopes.max() > rise + 0.05
    assert fall - 1e-7 <= limited.min() < 0.99 * fall and limited.max() <= rise + 1e-7
    at = np.searchsorted(GRID, 4.0)
    assert abs(free[at]) > 0.2
    _, held = _curve(case, C.anchor(at=4, value=1.0 if odds else 0.0))
    assert held[at] == pytest.approx(0, abs=1e-8)


@pytest.mark.parametrize("case", CASES)
def test_neighbouring_levels_keep_their_step(case):
    """NEON: Guards against a step between levels that is a logarithm where the term adds."""

    def steps(rule):
        basis = sg.Spline(kind="cr", k=5, constraint=rule)
        area = sg.term("area", sg.OrderedCategorical(order=list("ABCDE"), basis=basis, base="A"))
        return np.diff([*_effects(_fitted(case, [area])[1]).values()])

    fall, rise = np.log([0.7, 1.15]) if _odds(case) else (-0.3, 0.15)
    free, held = steps(None), steps(C.max_step(0.15, 0.3))
    assert free.min() < fall - 0.1 and free.max() > rise + 0.1
    assert fall - 1e-9 <= held.min() < 0.99 * fall and 0.99 * rise < held.max() <= rise + 1e-9


# NEON: What each fit minimises, as a function of the linear predictor, and its slope.
LOSS = {
    "logit": lambda e, y: (np.logaddexp(0, e) - y * e, expit(e) - y),
    "probit": lambda e, y: (
        -np.where(y > 0, log_ndtr(e), log_ndtr(-e)),
        -np.where(
            y > 0, np.exp(norm.logpdf(e) - log_ndtr(e)), -np.exp(norm.logpdf(e) - log_ndtr(-e))
        ),
    ),
    "identity": lambda e, y: ((y - e) ** 2 / 2, e - y),
    "sqrt": lambda e, y: (e**2 - 2 * y * np.log(e), 2 * e - 2 * y / e),
}


@pytest.mark.parametrize("case", GLM)
def test_a_capped_line_is_the_best_line_inside_the_cap(case):
    """NEON: Guards against a fit that keeps the cap and is not the best one: SciPy finds another."""
    X, y = _rows(case)
    knots, base = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0]), 2
    lo, hi = (0.8, 1.25) if case == "logit" else (-0.2, 0.25)
    line = sg.Piecewise(
        knots[1:-1], lower=0.0, upper=10.0, base=knots[base], constraint=C.cap(lo, hi)
    )
    _, eta = _fitted(case, [sg.term("x", line)])
    hats = np.column_stack([np.interp(X["x"], knots, row) for row in np.eye(len(knots))])
    hats[:, base] = 1.0  # NEON: the intercept, in the place of the base knot
    bounds = [tuple(np.log([lo, hi]))] * len(knots) if case == "logit" else [(lo, hi)] * len(knots)
    bounds[base] = (None, None) if case != "sqrt" else (0.5, None)

    def loss(b):
        value, slope = LOSS[case](hats @ b, y)
        return value.sum(), hats.T @ slope

    start = np.where(np.arange(len(knots)) == base, 2.0 if case == "sqrt" else 0.0, 0.0)
    tight = {"ftol": 1e-16, "gtol": 1e-9, "maxiter": 2000, "maxcor": 30}
    best = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=bounds, options=tight)
    effects = np.delete(best.x, base)
    assert np.isclose(effects, bounds[0][0]).any() and np.isclose(effects, bounds[0][1]).any()
    np.testing.assert_allclose(eta(X), hats @ best.x, rtol=0, atol=1e-6)


@pytest.mark.parametrize(
    "case, rule, says",
    [
        ("identity", lambda: C.cap(0.8, 1.25), "bounds that contain 0, such as cap(-2, 3)"),
        ("location", lambda: C.cap(0.8, 1.25), "bounds that contain 0, such as cap(-2, 3)"),
        ("probit", lambda: C.cap(0.8, None), "bounds that contain 0"),
        ("logit", lambda: C.cap(-2, 3), "an odds ratio; give bounds above 0 that contain 1"),
        ("zero part", lambda: C.cap(None, 0.5), "bounds above 0 that contain 1"),
        ("logit", lambda: C.max_step(1.5, per=1), "a step down below 1"),
        ("share", lambda: C.anchor(at=5, value=0), "a value above 0"),
        ("logit", lambda: C.cap(0.5, 2, against={0: 0.0, 10: 1.0}), "numbers above 0"),
    ],
)
def test_numbers_that_mean_nothing_on_the_link_are_refused_at_the_fit(case, rule, says):
    """NEON: Guards against a rule that is dropped or read in the wrong unit without a word."""
    with pytest.raises(ValueError, match=re.escape(says)):
        _fitted(case, [sg.s("x", k=6, constraint=rule())])


def test_a_cap_that_contains_no_effect_of_neither_kind_is_refused_as_it_is_written():
    """NEON: Guards against a typing error that is only found at the fit."""
    for lo, hi in [(2, 3), (0.5, 0.9), (-3, -1), (1.1, None), (None, -0.5)]:
        with pytest.raises(ValueError, match="must contain no effect"):
            C.cap(lo, hi)


@pytest.mark.parametrize("case", ["identity", "logit", "location"])
def test_a_cap_against_a_curve_bounds_the_difference_where_the_term_adds(case):
    """NEON: Guards against a comparator read only on a log link, and a table read as factors."""
    limits = (0.9, 1.1) if _odds(case) else (-0.1, 0.1)
    floor, ceiling = np.log(limits) if _odds(case) else limits
    rows = _rows(case)[0]
    last, wave = _curve(case, X=rows.assign(x=10 - rows["x"]))
    line = 0.08 * (GRID - rows["x"].mean())
    table = {x: np.exp(0.08 * x) if _odds(case) else 0.08 * x for x in (0, 10)}
    for against, target in ((last, wave), (table, line)):
        apart = _curve(case, C.cap(*limits, against=against))[1] - target
        assert floor - 1e-7 <= apart.min() < 0.9 * floor
        assert 0.9 * ceiling < apart.max() <= ceiling + 1e-7


def test_a_cap_against_a_model_that_shows_another_kind_of_number_is_refused():
    """NEON: Guards against an odds ratio compared with an amount added."""
    last, _ = _curve("identity")
    with pytest.raises(ValueError, match="the mean of the model it is against shows an amount"):
        _curve("logit", C.cap(0.9, 1.1, against=last))
    X, _ = _rows("logit")
    area, half = sg.cat("area", base="A"), sg.cat("half", base="low")
    pair = sg.interaction(
        area, half, constraint=C.cap(0.9, 1.1, against={("B", "high"): -1.0, ("C", "high"): 2.0})
    )
    with pytest.raises(ValueError, match="'area:half': .* needs numbers above 0"):
        _fitted("logit", [area, half, pair], X.assign(half=np.where(X["x"] > 5, "high", "low")))
    of = functools.partial(sg.SuperGLM, family="gamma", selection_penalty=0.0)
    inverse = of(link=sg.PowerLink(-1.0), terms=[sg.s("x", k=6)]).fit(X, 1.0 + X["x"])
    square = of(
        link=sg.PowerLink(2.0), terms=[sg.s("x", k=6, constraint=C.cap(-0.5, 0.5, against=inverse))]
    )
    with pytest.raises(ValueError, match=r"power\(-1\) link"):
        square.fit(X, 1.0 + X["x"])


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize(
    "response, rule, warned",
    [
        (1.0, C.cap(0.1, None), True),
        (1.0, C.cap(None, 10), False),
        (0.0, C.cap(0.1, None), False),
        (0.0, C.cap(None, 10), True),
    ],
)
def test_on_a_logit_link_each_side_stops_the_level_that_runs_to_it(response, rule, warned, method):
    """NEON: Guards against a level that all responded in, called finite under a floor alone."""
    X, y = _rows("logit")
    y = np.where(X["area"] == "E", response, y)
    terms = [sg.s("x", k=6), sg.cat("area", base="A", constraint=rule)]
    model = sg.SuperGLM(family="binomial", selection_penalty=0.0, terms=terms)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(model, method)(X, y)
    assert any(issubclass(each.category, sg.SeparationWarning) for each in caught) == warned
    odds = np.exp(model.term_inference("area", with_se=False).log_relativity)
    assert warned or odds.max() == pytest.approx(10) or odds.min() == pytest.approx(0.1)


def test_a_level_where_everybody_says_yes_stays_without_an_error_when_loaded():
    """NEON: A floor does not stop a level whose responses are all 1. A loaded model took the floor for
    one that does, as it is for a level of zeros, and gave the level an error of 126."""
    X, y = (
        pd.DataFrame({"g": np.repeat(list("ABC"), 100)}),
        np.r_[np.arange(200) % 3 == 0, [1] * 100],
    )
    term = sg.cat("g", base="A", constraint=C.cap(0.5, None))
    with pytest.warns(sg.SeparationWarning):
        model = sg.SuperGLM(family="binomial", selection_penalty=0.0, terms=[term]).fit(X, y)
    for each in model, pickle.loads(pickle.dumps(model)):
        assert np.isnan(each.term_inference("g").se_log_relativity).tolist() == [False, False, True]


def test_a_capped_zero_part_says_what_its_errors_rest_on():
    """NEON: Nobody in E has a zero, so without the cap its odds run to 0 and its error says nothing.
    The fit without the cap warns of it; the capped one showed an error of about 1,000 in silence."""
    X, y = _rows("zero part")
    y = np.where((X["area"] == "E") & (y == 0), 1.0, y)
    family = sg.Hurdle(sg.PoissonLS())
    for rule in None, C.cap(0.8, 1.25):
        area = sg.cat("area", base="A", constraint=rule)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sg.SuperLSS(family, family.mean(), family.zero(area)).fit(X, y)
        assert any("no response is zero in" in text for text in model.result_.warnings)
    assert model.term_inference("zero", "area").effect[-1] == pytest.approx(np.log(0.8))


def test_a_model_with_an_added_cap_opens_in_the_editor_saves_and_writes_its_code():
    """NEON: Guards against an editor that takes the logarithm of a bound below 0."""
    X = _rows("identity")[0]
    y = 0.1 * X["x"] + np.random.default_rng(3).normal(0, 0.05, len(X))
    rule = C.increasing & C.cap(-0.1, 0.12) & C.max_step(0.5, per=1)
    model = sg.SuperGLM(family="gaussian", terms=[sg.s("x", k=8, constraint=rule)]).fit(X, y)
    session = EditorSession.from_model(model, train_data=(X, y))
    shown = session_payload(session)["x"]
    cap = shown["marks"]["rules"][1]
    assert cap["text"] == "cap(-0.1, 0.12)" and not shown["rule_tools"]["cap_handles"]
    assert {point["boundary"] for point in cap["binding"]["points"]} == {"floor", "ceiling"}
    scope = {"X": X, "y": y}
    exec(model.to_python(), scope)
    for again in (pickle.loads(pickle.dumps(model)), session.to_model(), scope["model"]):
        np.testing.assert_allclose(again.predict(X), model.predict(X), rtol=0, atol=1e-7)
