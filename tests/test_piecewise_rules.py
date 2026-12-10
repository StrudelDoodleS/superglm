"""Fit-time shape rules on a ``Piecewise`` line."""

import re

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import lsq_linear

import superglm as sg
from superglm import GammaLS, Piecewise, SuperGLM, SuperLSS
from superglm.editor import EditorSession
from superglm.editor.payloads import session_payload
from superglm.model.telemetry_ops import _constraint_payload

C = sg.Constraint.fit
_KNOTS = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
_GRID = np.linspace(-2.0, 14.0, 321)  # past both end knots


def _rows(n=1500):
    rng = np.random.default_rng(4)
    X = pd.DataFrame({"x": rng.uniform(0.0, 10.0, n), "z": rng.uniform(0.0, 1.0, n)})
    return X, rng.gamma(8.0, np.exp(np.sin(X["x"])) / 8.0)


def _line(rule, **options):
    options = {"extrapolation": "extend", "base": 4.0, **options}
    return Piecewise(_KNOTS[1:-1], lower=0.0, upper=10.0, constraint=rule, **options)


def _fit(rule, method="fit", **options):
    X, y = _rows()
    terms = [sg.term("x", _line(rule, **options)), sg.s("z", k=5)]
    model = SuperGLM(
        family="gamma", selection_penalty=0.0, discrete=method == "binned", terms=terms
    )
    getattr(model, "fit" if method == "fit" else "fit_reml")(X, y)
    return model


def _log_curve(rule, method, **options):
    """The fitted line over ``_GRID``, against its value at the base knot."""
    frame = pd.DataFrame({"x": np.append(_GRID, 4.0), "z": 0.5})
    if method == "superlss":
        family = GammaLS()
        line = sg.term("x", _line(rule, **options))
        model = SuperLSS(family, family.mean(line, sg.s("z", k=5)), family.scale())
        log = model.fit_reml(*_rows()).predict_link(frame)["mean"].to_numpy()
    else:
        log = np.log(_fit(rule, method, **options).predict(frame))
    return log[:-1] - log[-1]


_SLOPE_AT = (_GRID[1:] + _GRID[:-1]) / 2
_HOLDS = {
    C.increasing: lambda f, s: s.min() > -1e-7,
    C.decreasing.above(6): lambda f, s: s[_SLOPE_AT > 6].max() < 1e-7 and s.max() > 0.1,
    C.convex: lambda f, s: np.diff(s).min() > -1e-7,
    C.concave.within(2, 6): lambda f, s: (
        np.diff(s[(_SLOPE_AT > 2) & (_SLOPE_AT < 6)]).max() < 1e-7 and np.diff(s).max() > 0.01
    ),
    C.flat.below(4): lambda f, s: abs(s[_SLOPE_AT < 4]).max() < 1e-12,
    C.max_step(0.2, 0.1, per=2): lambda f, s: (
        np.log(0.9) / 2 - 1e-7 < s.min() and s.max() < np.log(1.2) / 2 + 1e-7
    ),
    C.cap(0.8, 1.25): lambda f, s: abs(f).max() < np.log(1.25) + 1e-7,
}


@pytest.mark.parametrize("method", ["fit", "fit_reml", "binned", "superlss"])
@pytest.mark.parametrize("rule", _HOLDS, ids=lambda rule: rule.describe())
def test_the_fitted_line_keeps_its_rule_at_every_value(rule, method):
    """Past the end knots too, and off a stretch it is free. Without the rule the line breaks it."""
    ends = {"extrapolation": "clip"} if rule.kind == "cap" else {}

    def holds(constraint):
        f = _log_curve(constraint, method, **ends)
        return _HOLDS[rule](f, np.diff(f) / np.diff(_GRID))

    assert holds(rule) and not holds(None)


def test_an_increasing_line_is_the_best_increasing_line():
    """Least squares over the non-negative rises from knot to knot, by SciPy's bounded solver."""
    X, y = _rows()
    model = SuperGLM(
        family="gaussian", selection_penalty=0.0, terms=[sg.term("x", _line(C.increasing))]
    )
    model.fit(X, y)
    hats = np.column_stack([np.interp(X["x"], _KNOTS, hat) for hat in np.eye(_KNOTS.size)])
    rises = hats @ np.tri(_KNOTS.size)
    best = lsq_linear(rises, y, bounds=([-np.inf] + [0.0] * 5, np.inf), tol=1e-14)
    np.testing.assert_allclose(model.predict(X), rises @ best.x, rtol=1e-6)


def test_the_knots_of_a_flat_stretch_share_one_value_and_one_error():
    """In the fit and in its summary, which keeps the base knot in its place."""
    model = _fit(C.flat.below(4), base=8.0)
    term = model.term_inference("x")
    for flat in (term.log_relativity[:3], term.se_log_relativity[:3]):
        assert flat[0] != 0.0
        np.testing.assert_array_equal(flat, flat[0])
    assert re.findall(r"x\[\d+\]", str(model.summary())) == ["x[0]", "x[6]", "x[8]", "x[10]"]


@pytest.mark.parametrize("base", [0.0, 8.0], ids=["the base among them", "the base elsewhere"])
def test_an_edit_of_one_knot_of_a_flat_stretch_moves_them_all(base):
    model = _fit(C.flat.below(4), base=base)
    session = EditorSession.from_model(model, terms=["x"])
    knots = pd.DataFrame({"x": _KNOTS, "z": 0.5})
    before = session.edited_offset("x", X=knots)
    session.select_x("x", 0, 0)
    session.shift("x", 0.2)
    moved = [0.2] * 3 + [0.0] * 3
    np.testing.assert_allclose(session.edited_offset("x", X=knots) - before, moved, atol=1e-12)
    ratio = session.to_model().predict(knots) / model.predict(knots)
    np.testing.assert_allclose(np.log(ratio), moved, atol=1e-12)


def test_every_reader_says_the_rule_as_written():
    rules = C.increasing.above(6) & C.cap(0.5, 2)
    text = "increasing.above(6) & cap(0.5, 2)"
    model = _fit(rules, extrapolation="clip")
    assert f"mono={text} (qp)" in str(model.summary())
    assert model.term_inference("x").monotone == text
    assert _constraint_payload(model._specs["x"])["rules"] == ["increasing.above(6)", "cap(0.5, 2)"]
    session = EditorSession.from_model(model, terms=["x"])
    assert session_payload(session)["x"]["rules"]["text"] == text


@pytest.mark.parametrize(
    ("rule", "options", "message"),
    [
        (C.increasing, {"degrees": [1, 2, 1, 1, 1]}, "needs straight pieces; drop degrees="),
        (C.increasing.with_interactions, {}, "a Piecewise term has none of; drop it"),
        (C.increasing.above(sg.change_point()), {}, "ends at a knot; type the knot"),
        (sg.Constraint.postfit.increasing, {}, "a Piecewise term takes Constraint.fit rules"),
        (C.max_step(0.1), {}, r"max_step\(0.1\) needs per="),
        (C.cap(0.8, 1.25), {}, "runs on past its end knots"),
    ],
)
def test_a_rule_the_line_cannot_hold_is_refused_where_it_is_written(rule, options, message):
    with pytest.raises(ValueError, match=message):
        _line(rule, **options)


@pytest.mark.parametrize("method", ["fit", "superlss"])
def test_a_stretch_that_ends_off_a_knot_is_refused_with_the_nearest(method):
    """SuperLSS refuses it too, where a spline's refused rule is dropped with a warning."""
    with pytest.raises(ValueError, match=r"needs a knot at 7, and the nearest are \[6, 8\]"):
        _log_curve(C.increasing.above(7), method)


def test_an_ordered_term_refuses_a_rule_on_its_piecewise_basis():
    with pytest.raises(ValueError, match="Piecewise basis= of an ordered term is not supported"):
        sg.OrderedCategorical(order=list("abc"), basis=Piecewise(["b"], constraint=C.increasing))
