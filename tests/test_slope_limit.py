"""A slope limit on a fitted curve, ``Constraint.fit.max_step(up, down, per=)``.

Over any distance ``d`` the relativity changes by a factor between
``(1 - down) ** (d / per)`` and ``(1 + up) ** (d / per)``. The tests read what a
user reads, ``model.predict`` on a fine grid, and each limit has the fit without
it beside it as its control.
"""

from __future__ import annotations

import functools
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.interpolate import BSpline

import superglm as sg

C = sg.Constraint.fit
LO, HI = 17.0, 90.0
GRID = np.linspace(LO, HI, 4001)


def _steep(n=1500, seed=5):
    """Counts on an age that fall by 6% a unit near 35 and rise by 4% a unit near 70."""
    rng = np.random.default_rng(seed)
    age = np.r_[LO, HI, rng.uniform(LO, HI, n - 2)]
    falls = 0.9 / (1 + np.exp((age - 35) / 3.0))
    rises = 0.6 / (1 + np.exp(-(age - 70) / 4.0))
    y = rng.poisson(np.exp(-0.5 + falls + rises)).astype(float)
    return pd.DataFrame({"age": age}), y


@functools.cache
def _fit(rule, *, kind="cr", method="fit", discrete=False, k=12, **spline):
    X, y = _steep()
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        discrete=discrete,
        features={"age": sg.Spline(kind=kind, k=k, constraint=rule, **spline)},
    )
    return getattr(model, method)(X, y)


def _log_curve(model, x=GRID):
    return np.log(model.predict(pd.DataFrame({"age": x})))


def _per_unit(model, x=GRID):
    """The factor the prediction changes by over one unit, at every point of the grid."""
    return np.exp(np.diff(_log_curve(model, x)) / np.diff(x))


def _slope_rows(spec):
    """A built spline's rows ``A @ c >= b`` on its raw coefficients, and the limit's bounds."""
    rows = spec._build_monotone_constraints_raw()
    return rows.A, rows.b


# ── The rows ──────────────────────────────────────────────────────


@pytest.mark.parametrize("stretch", [(None, None), (0.157, 0.691)], ids=["whole", "stretch"])
@pytest.mark.parametrize(
    ("kind", "degree"),
    [("ps", 1), ("bs", 1), ("ps", 2), ("bs", 2), ("ps", 3), ("bs", 3), ("cr", 3)],
)
def test_coefficients_that_meet_the_rows_keep_the_slope_inside(kind, degree, stretch):
    """The limit, read off the derivative at every point, knots from both sides included.

    The derivative is a polynomial of degree 2 or less on each knot span, so its
    extremes are at a span's two ends or at the vertex between them. Up to
    degree 2 the rows reach the limit exactly.
    """
    lo, hi = stretch
    rule = C.max_step(0.5, 0.25, per=0.1)
    rule = rule if lo is None else rule.within(lo, hi)
    a, b = (0.0, 1.0) if lo is None else (lo, hi)
    spec = sg.Spline(
        kind=kind, degree=degree, k=8, m=min(degree, 2), boundary=(0.0, 1.0), constraint=rule
    )
    spec.build(np.linspace(0.0, 1.0, 400))
    A, bound = _slope_rows(spec)
    assert np.all(bound < 0.0)
    least, most = np.log(0.75) / 0.1, np.log(1.5) / 0.1
    knots = spec._knots
    cuts = np.unique(np.r_[a, knots[(knots > a) & (knots < b)], b])
    rng = np.random.default_rng(42)
    for _ in range(50):
        c = rng.normal(size=A.shape[1])
        c *= np.max((A @ c) / bound) ** -1  # the steepest the rows allow
        slope = BSpline(knots, c, degree).derivative()
        bend = slope.derivative() if degree == 3 else None
        ends = [(s, np.nextafter(e, s)) for s, e in zip(cuts[:-1], cuts[1:])]
        points = np.array(ends).ravel()
        values = slope(points)
        if bend is not None:
            at = np.array([bend(s) / (bend(s) - bend(e)) for s, e in ends])
            inner = np.array([s + t * (e - s) for (s, e), t in zip(ends, at) if 0 < t < 1])
            values = np.r_[values, slope(inner)]
        scale = most - least
        assert values.min() >= least - 1e-9 * scale
        assert values.max() <= most + 1e-9 * scale
        if degree <= 2:
            touches = max(values.min() / least, values.max() / most)
            assert touches == pytest.approx(1.0, rel=1e-9)


@pytest.mark.parametrize("degree", [1, 2, 3])
def test_the_rows_of_a_stretch_leave_the_rest_of_the_curve_alone(degree):
    """A curve that is steep only where the stretch does not reach meets every row with slack.

    A stretch that ends inside a knot span costs that whole span only on a
    spline of degree 1, whose slope cannot change inside it.
    """
    rule = C.max_step(0.02, per=0.1).within(0.4, 0.6)
    knots = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    spec = sg.Spline(
        kind="bs", degree=degree, knots=knots, m=1, boundary=(0.0, 1.0), constraint=rule
    )
    spec.build(np.linspace(0.0, 1.0, 400))
    A, bound = _slope_rows(spec)
    steep = np.zeros(A.shape[1])
    steep[0] = steep[-1] = 50.0
    assert np.all(A @ steep > bound)


# ── The fitted curve ──────────────────────────────────────────────


@pytest.mark.parametrize("kind", ["cr", "ps", "bs"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("discrete", [False, True])
def test_a_slope_limit_holds_at_every_point(kind, method, discrete):
    free = _per_unit(_fit(None, kind=kind, method=method, discrete=discrete))
    assert free.min() < 0.96 and free.max() > 1.03  # the limit has work to do
    model = _fit(C.max_step(0.02, per=1), kind=kind, method=method, discrete=discrete)
    assert model.result.converged
    ratio = _per_unit(model)
    assert 0.98 * (1 - 1e-9) <= ratio.min() <= 0.98 * (1 + 1e-6)  # reached going down
    assert 1.02 * (1 - 1e-6) <= ratio.max() <= 1.02 * (1 + 1e-9)  # and going up


def test_up_and_down_are_separate():
    ratio = _per_unit(_fit(C.max_step(0.02, 0.01, per=1)))
    assert 0.99 * (1 - 1e-9) <= ratio.min() <= 0.99 * (1 + 1e-6)
    assert 1.02 * (1 - 1e-6) <= ratio.max() <= 1.02 * (1 + 1e-9)


def test_per_is_a_distance():
    """The same slope written over one unit and over five is one rule, and it compounds."""
    one = _fit(C.max_step(0.02, per=1))
    five = _fit(C.max_step(1.02**5 - 1, 1 - 0.98**5, per=5))
    np.testing.assert_allclose(_log_curve(five), _log_curve(one), rtol=0, atol=1e-8)
    start = np.linspace(LO, HI - 10, 500)
    over_ten = np.exp(_log_curve(one, start + 10) - _log_curve(one, start))
    assert over_ten.min() == pytest.approx(0.98**10, rel=1e-6)  # 0.82
    assert 1.218 < over_ten.max() <= 1.02**10 * (1 + 1e-9)  # 1.22


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_wide_slope_limit_changes_nothing(method):
    wide, free = (_fit(rule, method=method) for rule in (C.max_step(0.5, per=1), None))
    np.testing.assert_allclose(_log_curve(wide), _log_curve(free), rtol=0, atol=1e-10)


@pytest.mark.parametrize("kind", ["ps", "bs"])
def test_a_straight_spline_takes_a_slope_limit(kind):
    """On degree 1 the limit holds on every span, and on a stretch on the spans it meets."""
    flat = _per_unit(_fit(C.max_step(0.02, per=1), kind=kind, degree=1, m=1))
    assert 0.98 * (1 - 1e-9) <= flat.min() <= 0.98 * (1 + 1e-6)
    assert 1.02 * (1 - 1e-6) <= flat.max() <= 1.02 * (1 + 1e-9)
    part = _per_unit(_fit(C.max_step(0.02, per=1).below(50), kind=kind, degree=1, m=1))
    below = GRID[1:] <= 50
    assert part[below].min() >= 0.98 * (1 - 1e-9) and part[below].max() <= 1.02 * (1 + 1e-9)
    assert part[~below].max() > 1.03


# ── A stretch, and other rules beside the limit ───────────────────


@pytest.mark.parametrize("kind", ["cr", "ps", "bs"])
def test_a_slope_limit_on_a_stretch_binds_only_there(kind):
    """Both ends sit inside a knot span; the curve keeps its own slope either side of them."""
    ratio = _per_unit(_fit(C.max_step(0.02, per=1).within(28.3, 52.9), kind=kind))
    inside = (GRID[:-1] >= 28.3) & (GRID[1:] <= 52.9)
    assert 0.98 * (1 - 1e-9) <= ratio[inside].min() <= 0.98 * (1 + 1e-6)
    assert ratio[inside].max() <= 1.02 * (1 + 1e-9)
    free = _per_unit(_fit(None, kind=kind))
    assert free[inside].min() < 0.95
    assert ratio[GRID[1:] < 28.3].min() < 0.975 and ratio[GRID[:-1] > 52.9].max() > 1.03


def test_two_stretches_hold_their_own_limits():
    ratio = _per_unit(_fit(C.max_step(0.01, per=1).below(50) & C.max_step(0.02, per=1).above(50)))
    below = GRID[1:] <= 50
    assert 0.99 * (1 - 1e-9) <= ratio[below].min() <= 0.99 * (1 + 1e-6)
    assert ratio[below].max() <= 1.01 * (1 + 1e-9)
    assert 1.02 * (1 - 1e-6) <= ratio[~below].max() <= 1.02 * (1 + 1e-9)


@pytest.mark.parametrize("kind", ["cr", "ps", "bs"])
@pytest.mark.parametrize("rules", ["increasing", "flat", "concave", "cap"])
def test_a_slope_limit_holds_beside_another_rule(kind, rules):
    """Both rules hold, and each alone leaves the other broken."""
    limit = C.max_step(0.01, per=1)
    other = {
        "increasing": C.increasing,
        "flat": C.flat.within(38, 60),
        "concave": C.concave.above(45),
        "cap": C.cap(0.9, 1.3),
    }[rules]

    def broken(model):
        """How far the fit is from the other rule, zero or rounding when it holds."""
        curve = _log_curve(model)
        if rules == "increasing":
            return -np.diff(curve).min()
        if rules == "flat":
            return np.ptp(curve[(GRID >= 38) & (GRID <= 60)])
        if rules == "concave":
            return np.diff(curve[GRID >= 45], 2).max() / (GRID[1] - GRID[0]) ** 2
        printed = model.term_inference("age", with_se=False, n_points=400).relativity
        return max(0.9 - printed.min(), printed.max() - 1.3)

    alone = _fit(limit, kind=kind)
    assert broken(alone) > 1e-4
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a flat stretch between knots says where it holds
        model = _fit(limit & other, kind=kind)
        only = _per_unit(_fit(other, kind=kind))
    assert model.result.converged
    assert broken(model) <= 1e-9
    ratio = _per_unit(model)
    assert only.min() < 0.987 or only.max() > 1.013
    assert ratio.min() >= 0.99 * (1 - 1e-9) and ratio.max() <= 1.01 * (1 + 1e-9)


# ── Outside the fitted range ──────────────────────────────────────


def test_a_curve_that_extends_is_told_where_its_slope_limit_stops():
    """A ``ps`` or ``bs`` runs on as its end polynomial; a ``cr`` or a clipped curve keeps the limit."""
    told = (
        r"max_step\(0\.02, per=1\) holds inside the fitted range \[17, 90\]; with "
        r"extrapolation='extend' the curve runs on past it and the limit is not held there\. "
        r"Use extrapolation='clip' to keep it$"
    )
    limit = C.max_step(0.02, per=1)
    for kind in ("ps", "bs"):
        with pytest.warns(UserWarning, match=told):
            _fit.__wrapped__(limit, kind=kind, extrapolation="extend")
    beyond = np.linspace(LO - 20, HI + 20, 4001)
    for kind, extrapolation in (("cr", "extend"), ("ps", "clip")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = _fit.__wrapped__(limit, kind=kind, extrapolation=extrapolation)
            _fit.__wrapped__(limit.within(30, 60), kind="ps", extrapolation="extend")
        ratio = _per_unit(model, beyond)
        assert ratio.min() >= 0.98 * (1 - 1e-9) and ratio.max() <= 1.02 * (1 + 1e-9)


def test_a_stretch_past_the_range_is_clipped_and_one_outside_it_refused():
    with pytest.warns(UserWarning, match=r"max_step\(0\.02, per=1\)\.below\(95\) reaches past"):
        ratio = _per_unit(_fit.__wrapped__(C.max_step(0.02, per=1).below(95)))
    assert ratio.max() <= 1.02 * (1 + 1e-9)
    with pytest.raises(ValueError, match=r"max_step\(0\.02, per=1\)\.above\(95\) lies outside"):
        _fit(C.max_step(0.02, per=1).above(95))


# ── Saved, cloned, refitted ───────────────────────────────────────


def test_a_saved_model_refits_under_its_slope_limit():
    """The rule is in the saved model: a refit on other counts keeps it."""
    model = pickle.loads(pickle.dumps(_fit(C.max_step(0.02, per=1).below(60))))
    clone = model.clone_unfitted()
    X, y = _steep(seed=8)
    for refit in (model.fit(X, y * 2), clone.fit(X, y * 2)):
        ratio = _per_unit(refit)[GRID[1:] <= 60]
        assert 0.98 * (1 - 1e-9) <= ratio.min() <= 0.98 * (1 + 1e-6)
        assert refit.term_inference("age", with_se=False).monotone == (
            "max_step(0.02, per=1).below(60)"
        )


class _ThreeFolds:
    def split(self, X, y=None, groups=None):
        rows = np.arange(len(X))
        return [(rows[rows % 3 != i], rows[rows % 3 == i]) for i in range(3)]


def test_every_fold_of_a_cross_validation_keeps_the_slope_limit():
    X, y = _steep()
    spline = sg.Spline(kind="cr", k=12, constraint=C.max_step(0.02, per=1))
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, features={"age": spline})
    folds = sg.cross_validate(model, X, y, cv=_ThreeFolds(), return_estimators=True).estimators
    assert len(folds) == 3
    for fold in folds:
        ratio = _per_unit(fold)
        assert ratio.min() >= 0.98 * (1 - 1e-9) and ratio.max() <= 1.02 * (1 + 1e-9)
