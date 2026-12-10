"""A jump or a kink of a spline term at a typed place.

The reference is the twin: the same model with the point's column written by hand as a numeric
term, which goes through none of the code a point adds.
"""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest

import superglm as sg

C = sg.Constraint

# No edge of the 16 bins the binned fits use.
JUMP, KINK = 25.3, 50.7


def book(n=1500, seed=1):
    """Ages 18 to 80 with a jump and a kink, an area, counts, weights (some zero) and an offset."""
    rng = np.random.default_rng(seed)
    age, area = rng.uniform(18, 80, n), rng.choice(list("ABC"), n)
    eta = -0.5 + 0.2 * np.sin((age - 18) / 9) - 0.6 * (age >= JUMP)
    eta += 0.03 * np.maximum(age - KINK, 0) + 0.2 * (area == "B")
    weight, offset = rng.uniform(0.5, 2.0, n), rng.normal(0, 0.2, n)
    weight[::17] = 0.0
    y = rng.poisson(np.exp(eta + offset)).astype(float)
    X = pd.DataFrame({"age": age, "area": area})
    return X, y, {"sample_weight": weight, "offset": offset}


def by_hand(X, jump=JUMP, kink=KINK):
    return X.assign(jump=(X.age >= jump) * 1.0, kink=np.maximum(X.age - kink, 0.0))


def model(*terms, **options):
    return sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=list(terms), **options)


# Both sides of the jump, the corner and both ends, whatever rows the fit saw.
PLACES = [10.0, 18.0, np.nextafter(JUMP, 0), JUMP, 40.0, KINK, KINK + 1, 79.0, 90.0]
PROBE = pd.DataFrame({"age": np.tile(PLACES, 2), "area": np.repeat(["A", "B"], len(PLACES))})


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("discrete", [False, True])
@pytest.mark.parametrize("kind", ["cr", "ps", "bs"])
def test_a_point_predicts_as_its_column_written_by_hand(kind, discrete, method):
    X, y, rows = book()
    age, area = sg.s("age", kind=kind), sg.cat("area")
    options = {"discrete": discrete, "n_bins": 16}
    pointed = age.jump(at=JUMP).kink(at=KINK)
    fitted = model(pointed, area, sg.interaction(pointed, area), **options)
    twin = model(age, area, "jump", "kink", sg.interaction(age, area), **options)
    getattr(fitted, method)(X, y, **rows)
    getattr(twin, method)(by_hand(X), y, **rows)
    np.testing.assert_allclose(fitted.predict(X), twin.predict(by_hand(X)), rtol=1e-8)
    smooths = [m.term_inference("age", with_se=False).edf for m in (fitted, twin)]
    assert smooths[0] == pytest.approx(smooths[1], rel=1e-6)
    # The spline holds its boundary value past the ends, and so must the hand-written kink.
    held = by_hand(PROBE.assign(age=PROBE.age.clip(X.age.min(), X.age.max())))
    np.testing.assert_allclose(fitted.predict(PROBE), twin.predict(held), rtol=1e-8)


@pytest.mark.parametrize("at", [25.0, 30.0], ids=["inside", "the highest value"])
def test_a_jump_acts_from_its_own_value_upward(at):
    X = pd.DataFrame({"age": np.repeat(np.arange(18.0, 31.0), 60)})
    y = np.random.default_rng(3).poisson(np.where(X.age >= at, 3.0, 1.0)).astype(float)
    fitted = model(sg.s("age").jump(at=at)).fit_reml(X, y)
    below, on, above = np.log(fitted.predict(pd.DataFrame({"age": [at - 1e-9, at, at + 1e-9]})))
    assert on - below > 0.4
    assert above == pytest.approx(on, abs=1e-6)


def test_the_printed_curve_is_the_predicted_one():
    X, y, rows = book()
    fitted = model(sg.s("age").jump(at=JUMP).kink(at=KINK)).fit_reml(X, y, **rows)
    curve = fitted.term_inference("age", simultaneous=True)
    assert {np.nextafter(JUMP, 0), JUMP, KINK} <= set(curve.x)
    assert len(curve.x) == len(curve.se_log_relativity) == len(curve.ci_upper_simultaneous)
    assert len(curve.x) == len(fitted.relativities(with_se=True)["age"])
    assert len(curve.x) == len(fitted.metrics(X, y, **rows).feature_se("age")["x"])
    assert fitted.plot_data("age", show_bases=True)["terms"][0]["bases"] is not None
    eta = np.log(fitted.predict(pd.DataFrame({"age": curve.x})))
    np.testing.assert_allclose(curve.log_relativity, eta - fitted.result.intercept, atol=1e-9)
    # Its average over the rows of positive weight is zero.
    kept = X[rows["sample_weight"] > 0]
    assert np.log(fitted.predict(kept)).mean() == pytest.approx(fitted.result.intercept)


def test_a_point_is_on_the_new_term_alone():
    X, y, rows = book()
    age = sg.s("age")
    age.jump(at=JUMP).kink(at=KINK)
    plain = model(age, "jump", "kink").fit(by_hand(X), y, **rows)
    assert [group.name for group in plain._groups] == ["age", "jump", "kink"]


@pytest.mark.parametrize(
    "again",
    [
        copy.deepcopy,
        lambda model: pickle.loads(pickle.dumps(model)),
        lambda m: m._clone_without_features(set()),
    ],
    ids=["copy", "pickle", "clone"],
)
def test_a_copy_and_a_refit_keep_the_point(again):
    X, y, rows = book()
    fitted = model(sg.s("age").jump(at=JUMP).kink(at=KINK), sg.cat("area")).fit_reml(X, y, **rows)
    half = {name: values[:750] for name, values in rows.items()}
    twin = model(sg.s("age"), sg.cat("area"), "jump", "kink")
    twin.fit_reml(by_hand(X)[:750], y[:750], **half)
    other = again(fitted)
    if other._result is not None:
        np.testing.assert_array_equal(other.predict(PROBE), fitted.predict(PROBE))
    refitted = other.fit_reml(X[:750], y[:750], **half)
    seen = X[:750]
    np.testing.assert_allclose(refitted.predict(seen), twin.predict(by_hand(seen)), rtol=1e-8)


@pytest.mark.parametrize(
    ("declare", "message"),
    [
        (lambda: sg.cat("area").jump(at="C"), r"cat\('area'\).jump\(at='C'\): only a spline on"),
        (lambda: sg.s("age").jump(at="C"), r"s\('age'\).jump\(at='C'\): at= takes a number"),
        (lambda: sg.s("age").jump(at=np.nan), "at= takes a number"),
        (lambda: sg.s("age").jump(at=25).kink(at=25), "has a jump at 25 already"),
        (lambda: sg.s("age", degree=1, kind="ps").kink(at=25), "corner at every knot already"),
        (lambda: sg.s("age", constraint=C.postfit.convex).jump(at=25), "use Constraint.fit"),
    ],
)
def test_refused_where_it_is_declared(declare, message):
    with pytest.raises(ValueError, match=message):
        declare()


@pytest.mark.parametrize(
    ("declare", "message"),
    [
        (
            lambda: sg.s("age").jump(at=61),
            "the jump at 61 has rows on one side of it only; the values run from 20 to 60",
        ),
        (lambda: sg.s("age").jump(at=20), "the jump at 20 has rows on one side"),
        (lambda: sg.s("age").kink(at=60), "the kink at 60 has rows on one side"),
        (
            lambda: sg.s("age", constraint=C.fit.convex).jump(at=30),
            r"convex cannot hold across the jump at 30. Write it on each side, "
            r"convex.below\(30\) & convex.above\(30\), or drop one of the two",
        ),
        (
            lambda: sg.s("age", constraint=C.fit.max_step(0.02, per=1)).jump(at=30),
            r"max_step\(0.02, per=1\) cannot hold across the jump at 30",
        ),
        (
            lambda: sg.s("age", constraint=C.fit.flat.above(30)).kink(at=40),
            r"flat.above\(30\) cannot hold across the kink at 40. Drop one of the two",
        ),
        (
            lambda: sg.s("age", constraint=C.fit.flat.below(30) & C.fit.flat.above(50)).kink(at=40),
            "cannot place the kink at 40 between two level stretches yet; drop one of the three",
        ),
        (
            lambda: sg.s("age", constraint=C.fit.increasing.with_interactions).jump(at=30),
            "a rule with .with_interactions cannot sit on a term with a jump or a kink yet",
        ),
    ],
)
def test_refused_at_the_fit(declare, message):
    # The row at 70 has no weight, so no row of the fit lies past 60.
    X = pd.DataFrame({"age": np.repeat([20.0, 30.0, 40.0, 50.0, 60.0, 70.0], 5)})
    with pytest.raises(ValueError, match=f"Feature 'age': .*{message}"):
        model(declare()).fit(X, np.ones(30), sample_weight=(X.age < 70) * 1.0)


@pytest.mark.parametrize("at", [JUMP, sg.change_point()], ids=["typed", "found"])
def test_super_lss_does_not_take_a_point_yet(at):
    X, y, _ = book(200)
    family = sg.GammaLS()
    fit = sg.SuperLSS(family, family.mean(sg.s("age").jump(at=at)), family.scale())
    with pytest.raises(NotImplementedError, match="SuperLSS does not fit .*mean:age"):
        fit.fit_reml(X, y + 1.0)
