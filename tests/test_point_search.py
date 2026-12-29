"""A jump or a kink at a place the fit finds: where it lands, and the fit it leaves.

The reference is the same model with the place typed.
"""

import functools

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold

import superglm as sg
from superglm.model import change_point_ops
from superglm.solvers.irls_direct import _fit
from tests.test_change_point_fit import criterion

matplotlib.use("Agg")

C = sg.Constraint.fit
AGES = np.arange(18.0, 48.0)
KNOTS = np.linspace(18, 47, 8)[1:-1]


def book(jump=25, kink=99, seed=1, n=3000):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"age": rng.choice(AGES, n), "other": rng.uniform(0, 1, n)})
    eta = -0.3 - 0.5 * (X.age >= jump) - 0.2 * np.maximum(X.age - kink, 0) + 0.4 * X.other
    return X, rng.poisson(np.exp(eta)).astype(float)


@functools.cache
def _baseline_reml_fit(n=500):
    X, y = book(n=n)
    return model(age()).fit_reml(X, y)


def model(*terms, family="poisson", **options):
    return sg.SuperGLM(family=family, selection_penalty=0.0, terms=list(terms), **options)


def age(**options):
    return sg.s("age", n_knots=6, **options)


def knee(p):
    return C.increasing.below(p) & C.flat.above(p)


def assert_same_fit(found, typed, X):
    def numbers(m):
        errors = [row.se for row in m.summary()._coef_rows if row.se is not None]
        smoothing = (getattr(m, "_reml_lambdas", None) or {}).values()
        theta = getattr(m._distribution, "theta", 0.0)
        return [*errors, *smoothing, theta, m.result.effective_df, m.result.phi]

    np.testing.assert_allclose(found.predict(X), typed.predict(X), rtol=1e-8)
    np.testing.assert_allclose(numbers(found), numbers(typed), rtol=1e-5)


JUMP = ("jump", {}, 25.0, AGES[1:], 7.35)
KINK = ("kink", {"jump": 99, "kink": KNOTS[2]}, KNOTS[2], KNOTS, 3.84)


@pytest.mark.parametrize(
    ("case", "method", "options"),
    [
        (JUMP, "fit", {}),
        (JUMP, "fit_reml", {"discrete": True, "n_bins": 8}),
        (KINK, "fit", {"discrete": True}),
        (KINK, "fit_reml", {}),
        (JUMP, "fit_reml", {"family": sg.families.nb2(theta="auto")}),
        (JUMP, "fit_reml", {"family": "gamma"}),
    ],
)
def test_the_fit_is_the_one_with_the_place_typed(case, method, options):
    kind, truth, position, candidates, cutoff = case
    X, y = book(**truth)
    point = sg.change_point()

    def fitted(at):
        pointed = getattr(age(), kind)(at=at)
        fit = model(pointed, "other", spline_penalty=50.0, **options)
        return getattr(fit, method)(X, y + 0.5 * (options.get("family") == "gamma"))

    found = fitted(point)
    report = found.change_point(point)
    assert report.position == pytest.approx(position)
    assert (report.rules, report.cutoff) == (f"a {kind}", cutoff)
    assert report.candidates == pytest.approx(tuple(candidates))
    assert_same_fit(found, fitted(report.position), X)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    ("declare", "places"),
    [
        (lambda p: age(constraint=C.increasing).kink(at=35).jump(at=p), 28),
        (lambda p: age(constraint=C.cap(0.8, 1.2)).jump(at=p), 29),
        (lambda p: age(constraint=knee(p)).kink(at=p), 5),
        (lambda p: age(constraint=C.increasing.below(p) & C.increasing.above(p)).jump(at=p), 28),
        (lambda p: age(constraint=C.convex.below(p) & C.convex.above(p)).kink(at=p), 6),
        (lambda p: age().jump(at=p), 29),
    ],
    ids=["typed kink", "cap", "corner", "a rule each side", "a bend each side", "a jump to zero"],
)
def test_each_place_is_compared_on_its_own_fit(declare, places):
    """``fit`` takes its smoothing as given, so a place's fit is the one with it typed."""
    X, y = book(n=240)
    y[X.age >= 40] = 0.0
    point = sg.change_point()
    found = model(declare(point), spline_penalty=50.0).fit(X, y).change_point(point)
    assert len(found.candidates) == places
    values = [criterion(model(declare(x), spline_penalty=50.0).fit(X, y)) for x in found.candidates]
    assert found.position == found.candidates[int(np.argmin(values))]
    np.testing.assert_allclose(found.criterion, np.array(values) - min(values), atol=1e-3)


def test_more_places_need_no_more_weighted_systems(monkeypatch):
    built, real = [], _fit.build_centered_system

    def counted(**arguments):
        built.append(None)
        return real(**arguments)

    for module in (_fit, change_point_ops):
        monkeypatch.setattr(module, "build_centered_system", counted, raising=False)
    X, y = book()

    def systems(within):
        built.clear()
        point = sg.change_point(within=within)
        fitted = model(age().jump(at=point), spline_penalty=50.0).fit(X, y)
        assert fitted.change_point(point).position == 25.0
        return len(built)

    assert systems((24, 26)) == systems(None)


def test_places_are_compared_at_the_smoothing_of_the_fit_without_the_point():
    X, y = book(n=500)
    point = sg.change_point()
    found = model(age().jump(at=point)).fit_reml(X, y).change_point(point)
    (smoothing,) = _baseline_reml_fit(n=500)._reml_lambdas.values()
    values = [
        criterion(model(age().jump(at=x), spline_penalty=smoothing).fit(X, y))
        for x in found.candidates
    ]
    np.testing.assert_allclose(found.criterion, np.array(values) - min(values), atol=1e-4)


def test_a_rise_to_a_level_stretch_has_one_place_for_its_corner():
    X, _ = book()
    y = np.random.default_rng(2).poisson(np.exp(0.12 * np.minimum(X.age - 18, 12))).astype(float)
    point = sg.change_point()
    found = model(age(constraint=knee(point)).kink(at=point)).fit_reml(X, y)
    (report,) = found.change_points
    at = report.position
    assert at == pytest.approx(KNOTS[2])
    assert report.chosen_by == "best_fit"
    assert report.rules == "increasing.below(30.43) & flat.above(30.43) & a kink"
    assert "age[kink at 30.43]" in str(found.summary())
    assert "increasing.below(30.43) & flat.above(30.43)" in str(found.summary())
    assert_same_fit(found, model(age(constraint=knee(at)).kink(at=at)).fit_reml(X, y), X)


def test_a_point_and_another_terms_rule_are_found_together():
    X, y = book()
    step, turn = sg.change_point(within=(20, 28)), sg.change_point()
    other = sg.s("other", n_knots=3, constraint=C.decreasing.below(turn) & C.increasing.above(turn))
    found = model(age().jump(at=step), other).fit_reml(X, y)
    reports = found.change_point(step), found.change_point(turn)
    assert [r.combinations for r in reports] == [9 * 5] * 2
    # The rule lands at the bottom of the range, where only its rise is left.
    assert [r.position for r in reports] == [25.0, X.other.min()]
    curve = found.predict(pd.DataFrame({"age": 30.0, "other": np.linspace(0, 1, 200)}))
    assert np.all(np.diff(curve) >= -1e-9)


def test_a_found_place_has_a_size_and_an_error_and_no_test():
    X, y = book()
    point = sg.change_point()
    fitted = model(age().jump(at=point).kink(at=38), "other").fit_reml(X, y)
    summary = fitted.summary()
    rows = {row.name: row for row in summary._coef_rows}
    found, typed = rows["age[jump at 25]"], rows["age[kink at 38]"]
    assert found.coef < -0.3 and found.se > 0
    assert (found.z, found.p, found.ci_low, found.ci_high) == (None,) * 4
    assert None not in (typed.z, typed.p, typed.ci_low, typed.ci_high)
    assert "25 is the position that fits best" in " ".join(str(summary).split())
    assert [p["found"] for p in summary.to_dict()["points"]] == [None, "25"]
    (marked,) = fitted.term_inference("age").change_points
    assert marked.position == 25.0


def test_where_no_place_fits_the_model_is_the_fit_without_the_point(monkeypatch):
    X, y = book(n=500)
    point = sg.change_point()
    failed = change_point_ops.Refit("failed")
    monkeypatch.setattr(change_point_ops._Refits, "at", lambda *_: failed)
    with pytest.warns(UserWarning, match="could be fitted, so this fit leaves out its jump"):
        fitted = model(age().jump(at=point)).fit_reml(X, y)
    assert fitted.change_point(point).position is None
    assert "leaves out a jump" in " ".join(str(fitted.summary()).split())
    np.testing.assert_allclose(fitted.predict(X), _baseline_reml_fit(n=500).predict(X))


def test_every_refit_looks_again():
    point = sg.change_point()
    first = model(age().jump(at=point), "other").fit_reml(*book())
    X, y = book(jump=35)
    for again in (first.clone_unfitted(), first._clone_without_features({"other"})):
        assert again.fit_reml(X, y).change_point(point).position == 35.0
    assert first.change_point(point).position == 25.0


def test_the_warnings_are_the_last_fit_s(recwarn):
    X, y = book(n=500)
    for at in (25, sg.change_point()):
        model(age(constraint=C.flat.above(36)).jump(at=at)).fit(X, y, max_iter=1)
    said = [str(w.message) for w in recwarn.list]
    assert len(said) == 4 and said[:2] == said[2:]


def test_where_no_place_is_looked_for():
    X, y = book(n=500)
    point = sg.change_point()
    pointed = age(kind="ps").jump(at=point)
    path = model(pointed, "other")
    with pytest.warns(UserWarning, match="leaves out the jump or kink on 'age'"):
        path.fit_path(X, y, n_lambda=3)
    with pytest.raises(RuntimeError, match="fit_path"):
        path.change_point(point)
    with pytest.raises(ValueError, match=r"fit_ncv does not find the place .*\('age'\)"):
        model(pointed).fit_ncv(X, y, cv=KFold(3))
    with pytest.raises(NotImplementedError, match="not found with selection_penalty > 0"):
        sg.SuperGLM(family="poisson", selection_penalty=0.1, terms=[pointed]).fit(X, y)
