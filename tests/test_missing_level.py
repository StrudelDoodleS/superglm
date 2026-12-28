"""Tests for blank covariate values (``missing=``) in ``SuperGLM``.

Reference: the equivalent model with blank values replaced manually alongside an indicator column.
"""

import copy
import inspect
import itertools
import pickle
import subprocess
import sys
import warnings
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm._frame import as_eager_frame
from superglm.inference.sandwich import _feed_state

C = sg.Constraint
SMOOTH = {"knots": [30.0, 45.0, 60.0], "boundary": (18.0, 80.0)}
NUMBER = {
    "cr": lambda **o: sg.s("age", **SMOOTH, **o),
    "ps": lambda **o: sg.s("age", kind="ps", **SMOOTH, **o),
    "bs": lambda **o: sg.s("age", kind="bs", **SMOOTH, **o),
    "ns": lambda **o: sg.s("age", kind="ns", **SMOOTH, **o),
    # Enough knots to keep every basis column mean below 0.1, exercising small non-zero average rows.
    "select": lambda **o: sg.s(
        "age", select=True, knots=[*range(22, 80, 4)], boundary=SMOOTH["boundary"], **o
    ),
    "increasing": lambda **o: sg.s("age", constraint=C.fit.increasing, **SMOOTH, **o),
    "closed": lambda **o: sg.s(
        "age", period=63.0, boundary=(17.0, 80.0), knots=SMOOTH["knots"], **o
    ),
    "points": lambda **o: sg.s("age", **SMOOTH, **o).jump(at=25.0).kink(at=51.0),
    "slope": lambda **o: sg.term("age", sg.Numeric(**o)),
    "polynomial": lambda **o: sg.term("age", sg.Polynomial(3, **o)),
    "line": lambda **o: sg.term("age", sg.Piecewise([30.0, 50.0, 70.0], base=50.0, **o)),
}
# Plain spline, jump/kink spline, and one term of each other numeric class.
SHORT = ["cr", "points", "slope", "polynomial", "line"]
OPTION, EITHER = ("level", "average"), (False, True)


def in_turn(names, kinds, *settings):
    """Pair each entry of ``kinds`` with ``settings`` combinations in turn instead of crossing all."""
    kinds = [kind if isinstance(kind, tuple) else (kind,) for kind in kinds]
    ways = list(itertools.product(*settings))
    rows = range(max(len(kinds), len(ways)))
    cases = [kinds[i % len(kinds)] + ways[i % len(ways)] for i in rows]
    return pytest.mark.parametrize(names, cases)


def book(n=1500, seed=1):
    """Build a synthetic Poisson dataset with 8% blank integer ages, an area factor, row weights
    (some zero), and an offset."""
    rng = np.random.default_rng(seed)
    age, area = rng.integers(18, 81, n).astype(float), rng.choice(list("ABC"), n)
    gap = rng.random(n) < 0.08
    eta = np.where(gap, 0.4, 0.3 * np.sin((age - 18) / 9) + 0.01 * age) + 0.2 * (area == "B")
    weight, offset = rng.uniform(0.5, 2.0, n), rng.normal(0, 0.2, n)
    weight[::17] = 0.0
    y = rng.poisson(np.exp(eta - 0.5 + offset)).astype(float)
    X = pd.DataFrame({"age": np.where(gap, np.nan, age), "area": area})
    return X, y, {"sample_weight": weight, "offset": offset}


def by_hand(X, fill=50.0):
    return X.assign(age=X.age.fillna(fill), blank=X.age.isna() * 1.0)


def model(*terms, **options):
    return sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=list(terms), **options)


def warned(call):
    """Return ``call()``'s result alongside captured warning messages and source filenames."""
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter("always")
        result = call()
    return result, [str(w.message) for w in seen], [w.filename for w in seen]


@in_turn("kind, discrete", NUMBER, EITHER)
def test_a_level_is_the_twins_yes_or_no_column(kind, discrete):
    X, y, rows = book()
    area = sg.cat("area")
    fitted = model(NUMBER[kind](missing="level"), area, discrete=discrete).fit_reml(X, y, **rows)
    twin = model(NUMBER[kind](), "blank", area, discrete=discrete).fit_reml(by_hand(X), y, **rows)
    np.testing.assert_allclose(fitted.predict(X), twin.predict(by_hand(X)), rtol=1e-9)
    assert fitted.result.effective_df == pytest.approx(twin.result.effective_df, abs=1e-8)
    assert fitted.result.deviance == pytest.approx(twin.result.deviance, rel=1e-12)
    own, twins = fitted.metrics(X, y, **rows), twin.metrics(by_hand(X), y, **rows)
    for name in ("aic_df", "aic", "bic"):
        assert getattr(own, name) == pytest.approx(getattr(twins, name), rel=1e-9)


@in_turn("missing, discrete", OPTION, EITHER)
def test_a_curve_is_built_on_the_rows_with_a_value(missing, discrete):
    """With over a third of rows blank, fitted knots and boundaries match a fit on non-blank rows.

    If blank rows entered knot placement, adding blanks would shift the fitted spline basis.
    """
    X, y, _ = book()
    X.loc[::3, "age"] = np.nan
    seen = X.age.notna()
    curve = {"knot_strategy": "quantile_rows", "n_knots": 5, "discrete": discrete, "n_bins": 20}
    specs = [
        model(sg.s("age", **curve, **option)).fit(X[rows], y[rows])._specs["age"]
        for option, rows in (({"missing": missing}, slice(None)), ({}, seen))
    ]
    np.testing.assert_array_equal(specs[0].fitted_knots, specs[1].fitted_knots)
    assert specs[0].fitted_boundary == specs[1].fitted_boundary


@in_turn("kind, missing, discrete", NUMBER, OPTION, EITHER)
def test_predict_gives_a_blank_row_what_was_fitted(kind, missing, discrete):
    """Blank-row predictions match the fitted linear predictor under binned and unbinned fits.

    Ages sit between bin centres so an average over bins would differ from the row average.
    """
    X, y, rows = book()
    X["age"] = np.clip(X.age + np.random.default_rng(5).uniform(-0.5, 0.5, len(X)), 18, 80)
    options = {"discrete": discrete, "n_bins": 12}
    fitted = model(NUMBER[kind](missing=missing), sg.cat("area"), **options).fit_reml(X, y, **rows)
    blank, solved = X.age.isna().to_numpy(), fitted._solver_result
    eta = fitted._dm.matvec(solved.beta) + solved.intercept
    np.testing.assert_allclose(np.log(fitted.predict(X))[blank], eta[blank], atol=1e-11)


@in_turn("kind, missing", SHORT, OPTION)
def test_a_blank_without_a_level_reads_the_average_of_its_term(kind, missing):
    """A blank with no fitted level predicts the term's average over positive-weight training rows.

    Polynomials weight that average by ``sample_weight``; other numeric terms count each
    positive-weight row once, and ``missing="level"`` warns once because training had no blanks.
    """
    X, y, rows = book()
    seen = X.age.notna()
    X, y, rows = X[seen], y[seen], {k: v[seen] for k, v in rows.items()}
    fitted = model(NUMBER[kind](missing=missing), sg.cat("area")).fit_reml(X, y, **rows)
    one = X.assign(area="A")
    weight = rows["sample_weight"]
    counts = weight if kind == "polynomial" else (weight > 0.0)
    mean = np.average(np.log(fitted.predict(one)), weights=counts)
    price, said, _ = warned(lambda: fitted.predict(one[:1].assign(age=np.nan)))
    assert np.log(price[0]) == pytest.approx(mean, abs=1e-12)
    assert len(said) == (missing == "level")


@pytest.mark.parametrize("kind", ["points", "found"])
def test_a_row_of_weight_eight_is_eight_rows_in_what_a_blank_reads(kind):
    """Under frequency weights, weighting rows by eight matches repeating those rows eight times.

    Fixed knots isolate the frequency-weighted blank average so predictions agree on both layouts.
    """
    X, y, _ = book()
    count = np.where(X.age > 60, 8.0, 1.0)
    at = np.repeat(np.arange(len(X)), count.astype(int))
    prices = []
    for rows, weight in ((np.arange(len(X)), count), (at, None)):
        turn = sg.change_point(within=(40.0, 60.0))
        found = kind == "found"
        term = NUMBER["cr" if found else kind](missing="average")
        fitted = model(term.jump(at=turn) if found else term, weight_semantics="frequency")
        prices.append(fitted.fit(X.iloc[rows], y[rows], sample_weight=weight).predict(X))
    np.testing.assert_allclose(prices[0], prices[1], rtol=1e-6)


def test_blank_rows_are_counted_with_their_copies_before_a_scale_gets_a_level():
    """Four blank rows with frequency weights summing to 24 must clear the 10-row threshold on a ``SuperLSS`` scale parameter and match expanded unit-weight rows instead of falling back to the average."""
    X = pd.DataFrame({"region": np.repeat(["a", "b", None], 4)})
    y = np.tile([-1.0, -0.5, 0.5, 1.0], 3) * np.repeat([1.0, 2.0, 4.0], 4)
    count = np.tile([4, 8, 8, 4], 3)
    scales = []
    for rows, weight in ((np.arange(12), count), (np.repeat(np.arange(12), count), None)):
        family = sg.GaussianLS()
        spread = family.scale(sg.cat("region", missing="level"))
        fitted = sg.SuperLSS(family, family.location(), spread, weight_semantics="frequency")
        fitted, said, _ = warned(lambda: fitted.fit(X.iloc[rows], y[rows], sample_weight=weight))
        scales.append(fitted.predict_parameters(X[::4])["scale"])
        assert said == []
    np.testing.assert_allclose(*scales, rtol=1e-6)
    assert scales[0].iloc[2] == pytest.approx(4.0 * scales[0].iloc[0], rel=1e-6)


def test_a_blank_row_of_weight_zero_counts_for_nothing():
    X, y, rows = book()
    seen = X.age.notna().to_numpy()
    rows["sample_weight"] = np.where(seen, rows["sample_weight"], 0.0)
    terms = [sg.s("age", missing="level"), sg.cat("area")]
    fitted, said, _ = warned(lambda: model(*terms).fit_reml(X, y, **rows))
    without = model(*terms).fit_reml(X[seen], y[seen], **{k: v[seen] for k, v in rows.items()})
    assert said == []
    np.testing.assert_allclose(fitted.predict(X), without.predict(X), rtol=1e-10)


def blank_columns(age):
    """Return ``age`` with blanks as ``None``, ``pd.NA``, nullable ``Float64``, and ``Int64``."""
    objects = [age.astype(object).where(age.notna(), empty) for empty in (None, pd.NA)]
    return [*objects, age.astype("Float64"), age.astype("Int64")]


@pytest.mark.parametrize("kind", [*SHORT, "closed"])
def test_every_blank_is_read_alike(kind):
    X, y, _ = book(600)
    twin = model(NUMBER[kind](missing="level")).fit(X, y).predict(X)
    for age in blank_columns(X.age):
        frame = X.assign(age=age)
        fitted = model(NUMBER[kind](missing="level")).fit(frame, y)
        np.testing.assert_array_equal(fitted.predict(frame), twin)
        alone = fitted.predict(frame[X.age.isna()])
        np.testing.assert_allclose(alone, twin[X.age.isna()], rtol=1e-12)


def test_polars_nulls_and_a_quote_with_no_value():
    pl = pytest.importorskip("polars")
    X, y, _ = book(600)
    nulls = pl.DataFrame({"age": [None if np.isnan(a) else a for a in X.age], "area": list(X.area)})
    fitted, twin = (model(sg.s("age", missing="level")).fit(frame, y) for frame in (nulls, X))
    np.testing.assert_array_equal(fitted.predict(nulls), twin.predict(X))
    quote = pl.DataFrame({"age": [None], "area": ["A"]})
    assert fitted.predict(quote)[0] == pytest.approx(twin.predict(X[X.age.isna()])[0], rel=1e-12)


def test_a_copy_and_a_refit_keep_the_level():
    X, y, rows = book()
    fitted = model(sg.s("age", missing="level"), sg.cat("area")).fit_reml(X, y, **rows)
    kept = copy.deepcopy(fitted), pickle.loads(pickle.dumps(fitted))
    for other in kept:
        np.testing.assert_array_equal(other.predict(X), fitted.predict(X))
    for other in (*kept, fitted._clone_without_features(set())):
        refitted = other.fit_reml(X, y, **rows)
        np.testing.assert_allclose(refitted.predict(X), fitted.predict(X), rtol=1e-12)


# -- who holds a level ------------------------------------------------------------------


def holders(frame, terms, *, y=None, weight=None, ends=("zero",), intercept=True, least=1):
    """Compile ``terms`` on ``frame`` and return which term holds each opted-in blank level.

    By default every row carries unit row weight and a positive response.
    """
    from superglm._predictor_compiler import compile_predictor_design

    ones, specs = np.ones(len(frame)), {name: make() for name, make in terms.items()}
    weight = ones if weight is None else weight
    compiled = compile_predictor_design(
        as_eager_frame(frame),
        weight,
        geometry_weight=weight,
        reporting_weight=weight,
        specs=specs,
        feature_order=tuple(specs),
        interaction_specs={},
        interaction_order=(),
        pending_interactions=(),
        model_discrete=False,
        n_bins_config=256,
        lambda2=1.0,
        separation_response=ones if y is None else y,
        response_ends=ends,
        intercept=intercept,
        least_blank_rows=least,
    )
    blanks = {name: getattr(spec, "_blank", None) for name, spec in compiled.specs.items()}
    asked = {n: b for n, b in blanks.items() if b and specs[n].missing == "level" and b.n_rows}
    return {name: name if blank.fitted else blank.held_by for name, blank in asked.items()}


def fleet(private=0):
    """Build 500 rows with blank ``age`` on ``use='company'`` (first 100) and ``private`` more."""
    use = np.repeat(["company", "private"], [100, 400])
    age = np.arange(500.0) % 60
    age[: 100 + private] = np.nan
    return pd.DataFrame({"use": use, "flag": (use == "company") * 1.0, "age": age, "year": age})


def strays():
    """Build rows blank in ``age`` and ``year``, plus 4 extra blanks in ``age`` and 24 in ``year``."""
    frame, at = fleet(), np.arange(500)
    age = frame.age.mask((at >= 100) & (at < 104))
    return frame.assign(age=age, year=frame.year.mask((at >= 104) & (at < 128)))


def uses(*others):
    """Build a ``use`` column blank where ``age`` is blank, grouped together with ``others``."""
    use = np.where(fleet().age.isna(), None, np.resize(["own", "van"], 500))
    grouping = sg.collapse_levels(np.array(["own", "van"]), groups={"rest": [*others, "(missing)"]})
    return fleet().assign(use=use), partial(sg.Categorical, missing="average", grouping=grouping)


def halves():
    """Build two categorical columns blank on opposite halves of the rows, plus a one-level flag."""
    fleet, kind = np.repeat([True, False], [200, 300]), np.arange(500) % 2
    own = np.where(fleet, np.array(["a", "b"])[kind], None)
    other = np.where(fleet, None, np.array(["c", "d"])[kind])
    flag = np.where(fleet, "yes", None)
    return pd.DataFrame({"own": own, "other": other, "flag": flag}, dtype=object)


AGE, YEAR = partial(sg.Spline, missing="level"), partial(sg.Numeric, missing="level")
FACTOR, CAP = partial(sg.Categorical, missing="level"), {"constraint": C.fit.cap(0.5, 2.0)}
ENDS = ("zero", "one")
OWN = sg.collapse_levels(["company", "private", "van"], groups={"own": ["company", "private"]})
QUIET = {"y": np.r_[np.ones(100), np.zeros(28), np.ones(372)]}


def test_who_holds_a_level():
    """Verify level-holder rules across complete columns, shared blanks, relativity caps, and groupings.

    If holder selection fails, models either emit collinear columns or drop a needed blank level.
    """
    rows = {
        "a factor": (fleet(), {"use": sg.Categorical, "age": AGE}, {"age": "use"}),
        "a yes or no number": (fleet(), {"age": AGE, "flag": sg.Numeric}, {"age": "flag"}),
        "strays without a claim": (
            fleet(3),
            {"age": AGE, "use": sg.Categorical},
            {"age": "use"},
            {"y": np.r_[np.ones(100), np.zeros(3), np.ones(397)]},
        ),
        "a stray with a claim": (
            fleet(3),
            {"age": AGE, "use": sg.Categorical},
            {"age": "age"},
            {"y": np.r_[np.ones(100), 0, 0, 1, np.ones(397)]},
        ),
        "blank together": (fleet(), {"age": AGE, "year": YEAR}, {"age": "age", "year": "age"}),
        "no claim on a blank row": (
            fleet(),
            {"age": AGE, "year": YEAR},
            {"age": None, "year": None},
            {"y": np.r_[np.zeros(100), np.ones(400)]},
        ),
        # Continuous responses have no boundary end, so every positive-weight blank row counts.
        "a severity": (fleet(), {"age": AGE}, {"age": "age"}, {"y": np.zeros(500), "ends": ()}),
        "blank rows of weight zero": (
            fleet(),
            {"age": AGE},
            {},
            {"weight": np.r_[np.zeros(100), np.ones(400)]},
        ),
        "beside an average": (
            fleet(),
            {"age": partial(AGE, missing="average"), "year": YEAR},
            {"year": "year"},
        ),
        "two factors, each blank on the other's rows": (
            halves(),
            {"own": FACTOR, "other": FACTOR},
            {"own": "own", "other": "other"},
        ),
        "a flag blank on other rows": (
            halves().assign(age=fleet().age),
            {"age": AGE, "flag": FACTOR},
            {"age": "age", "flag": "flag"},
        ),
        "a flag after a score": (
            halves().assign(age=np.where(halves().flag.isna(), np.nan, np.arange(500.0))),
            {"age": AGE, "flag": FACTOR},
            {"age": "flag", "flag": "flag"},
        ),
        "a third value on a row of weight zero": (
            fleet().assign(flag=np.where(np.arange(500) == 450, 9.0, fleet().flag)),
            {"age": AGE, "flag": sg.Numeric},
            {"age": "flag"},
            {"weight": (np.arange(500) != 450) * 1.0},
        ),
        "a use with a cap": (
            fleet(),
            {"age": AGE, "use": partial(sg.Categorical, **CAP)},
            {"age": "age"},
        ),
        "a use as a random effect": (fleet(), {"age": AGE, "use": sg.RandomEffect}, {"age": "age"}),
        # Without an intercept, the base level has no indicator column to hold the blank level.
        "no intercept, the blank rows on the base": (
            fleet(),
            {"age": AGE, "use": partial(sg.Categorical, base="company")},
            {"age": "age"},
            {"intercept": False},
        ),
        "no intercept, the base elsewhere": (
            fleet(),
            {"age": AGE, "use": partial(sg.Categorical, base="private")},
            {"age": "use"},
            {"intercept": False},
        ),
        "the first has a cap": (
            fleet(),
            {"age": partial(AGE, **CAP), "year": YEAR},
            {"age": "year", "year": "year"},
        ),
        "the cap with more room": (
            fleet(),
            {"age": partial(AGE, constraint=C.fit.cap(0.9, 1.1)), "year": partial(AGE, **CAP)},
            {"age": "year", "year": "year"},
        ),
        # Three distinct values (0 on blank rows, 1 and 2 elsewhere) cannot hold a single level.
        "a number of three values": (
            fleet().assign(flag=np.r_[np.zeros(100), 1 + np.arange(400) % 2]),
            {"age": AGE, "flag": sg.Numeric},
            {"age": "age"},
        ),
        # Row 450 lies past the 200-row fast check so the full scan must catch it.
        "one company car with an age, late in the book": (
            fleet().assign(use=np.where(np.arange(500) == 450, "company", fleet().use)),
            {"age": AGE, "use": sg.Categorical},
            {"age": "age"},
        ),
        "every blank row says yes": (
            fleet(),
            {"age": AGE},
            {"age": None},
            {"y": np.r_[np.ones(100), np.arange(400) % 2], "ends": ENDS},
        ),
        # Grouping merges ``company`` and ``private``, so ``use`` does not isolate blank rows.
        "a factor as it is grouped": (
            fleet().assign(use=np.where(np.arange(500) >= 400, "van", fleet().use)),
            {"age": AGE, "use": partial(sg.Categorical, grouping=OWN)},
            {"age": "age"},
        ),
        # Extra zero-response blanks on both sides; total blank weight settles the tie, not order.
        "strays on both sides": (
            strays(),
            {"age": AGE, "year": YEAR},
            {"age": "year", "year": "year"},
            QUIET,
        ),
        "strays on both sides, the other way round": (
            strays(),
            {"year": YEAR, "age": AGE},
            {"age": "year", "year": "year"},
            QUIET,
        ),
        "blanks grouped with other rows": (
            uses("van")[0],
            {"age": AGE, "use": uses("van")[1]},
            {"age": "age"},
        ),
        "blanks renamed by a grouping": (uses()[0], {"age": AGE, "use": uses()[1]}, {"age": "use"}),
        "nine blank rows, a later parameter": (
            fleet()[91:],
            {"age": AGE},
            {"age": None},
            {"least": 10},
        ),
        "ten blank rows, a later parameter": (
            fleet()[90:],
            {"age": AGE},
            {"age": "age"},
            {"least": 10},
        ),
        # A one-level flag has no average to fall back on, so both flags keep their own levels.
        "two flags on the same rows": (
            halves().assign(other=halves().flag),
            {"flag": FACTOR, "other": FACTOR},
            {"flag": "flag", "other": "other"},
        ),
        # Extra zero-response blanks match ``use`` on all ``y == 1`` rows, so ``use`` holds it.
        "one end of two tells": (
            fleet(3),
            {"age": AGE, "use": sg.Categorical},
            {"age": "use"},
            {"y": np.r_[np.arange(100) % 2, np.zeros(3), np.arange(397) % 2], "ends": ENDS},
        ),
    }
    found = {
        name: holders(frame, terms, **dict(*told))
        for name, (frame, terms, _, *told) in rows.items()
    }
    assert found == {name: expected for name, (_, _, expected, *_) in rows.items()}


def test_columns_blank_together_share_one_level_in_every_order():
    """When columns are blank together, an uncapped term holds the shared level in any term order.

    Otherwise reordering columns would change the fitted model or over-constrain the blank level.
    """
    at = np.arange(500)
    gap, y = at < 100, np.where((at < 100) | (at >= 109), 1.0, 0.0)
    fuel = np.array(["petrol", "diesel", "gas"], dtype=object)[at % 3]
    terms = {"value": partial(AGE, **CAP), "power": YEAR, "fuel": FACTOR}
    for strays, order in itertools.product((0, 3), itertools.permutations(terms)):
        X = pd.DataFrame({"value": at % 7 + 0.0, "power": at % 5 + 0.0, "fuel": fuel})
        for first, name in zip((100, 103, 106), X, strict=True):
            X.loc[gap | (at >= first) & (at < first + strays), name] = None
        holder = next(name for name in order if name != "value")
        found = holders(X, {name: terms[name] for name in order}, y=y)
        assert found == dict.fromkeys(order, holder)


def test_a_column_is_asked_once_what_it_marks(monkeypatch):
    """Holder checks sample 200 rows per complete numeric column once and scan each blank column once.

    If this fails, compiling models with several blank columns repeats full-column scans needlessly.
    """
    from superglm import _predictor_compiler as compiler

    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.random((5000, 12)), columns=[f"x{i}" for i in range(12)])
    frame.iloc[:, :6] = frame.iloc[:, :6].mask(rng.random((5000, 6)) < 0.1)
    looked, found, unique, blank_rows = [], [], pd.unique, compiler.blank_rows
    monkeypatch.setattr(pd, "unique", lambda x: looked.append(len(x)) or unique(x))
    monkeypatch.setattr(compiler, "blank_rows", lambda *of: found.append(of) or blank_rows(*of))
    terms = {name: YEAR if name in frame.columns[:6] else sg.Numeric for name in frame}
    assert holders(frame, terms) == {name: name for name in frame.columns[:6]}
    assert looked == [200] * 6 and len(found) == 6


def test_strays_without_a_claim_leave_the_use_its_own_number():
    """Zero-response blanks outside a marking factor let it hold the level without moving estimates.

    Otherwise a redundant blank level would inflate standard errors or shift the factor's relativities.
    """
    X, y, _ = book()
    gap = X.age.isna().to_numpy()
    X["use"] = np.where(gap, "company", "private")
    X.loc[np.flatnonzero(~gap & (y == 0))[:3], "age"] = np.nan
    level, average = (
        model(NUMBER["cr"](missing=missing), sg.cat("use", base="private")).fit_reml(X, y)
        for missing in ("level", "average")
    )
    assert level.term_inference("age").missing.held_by == "use"
    one, other = (fitted.relativities(with_se=True)["use"] for fitted in (level, average))
    pd.testing.assert_frame_equal(one, other, rtol=1e-9)


def test_a_slopes_level_does_not_move_with_the_start_of_its_column():
    X, y, _ = book()
    age, area = NUMBER["slope"](missing="level"), sg.cat("area")
    prices = [
        model(age, area, sg.interaction(age, area)).fit(frame, y).predict(frame)
        for frame in (X, X.assign(age=X.age + 1000.0))
    ]
    np.testing.assert_allclose(prices[1], prices[0], rtol=1e-7)


def test_a_pipeline_takes_a_term_that_takes_blanks():
    from sklearn.base import clone
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import FunctionTransformer

    X, y, _ = book()
    terms = [NUMBER["cr"](missing="level"), sg.cat("area")]
    options = {"family": "poisson", "smoothing": "reml", "selection_penalty": 0.0}
    piped = make_pipeline(FunctionTransformer(), sg.SuperGLMRegressor(terms=terms, **options))
    price = clone(piped).fit(X, y).predict(X)
    np.testing.assert_allclose(price, model(*terms).fit_reml(X, y).predict(X), rtol=1e-12)


# -- what is said -----------------------------------------------------------------------


def test_no_level_where_every_blank_row_says_yes():
    """In a binomial fit where all blank rows have response 1, fitting warns and uses the term average.

    Because binary responses separate at both 0 and 1, fitting a free level would diverge.
    """
    X, _, _ = book()
    gap = X.age.isna().to_numpy()
    y = np.where(gap, 1.0, np.random.default_rng(3).random(len(X)) < 0.7)
    options = {"family": "binomial", "selection_penalty": 0.0}
    built = sg.SuperGLM(terms=[NUMBER["cr"](missing="level")], **options)
    fitted, said, _ = warned(lambda: built.fit_reml(X, y))
    assert [f"'age' ({gap.sum()} rows)" in text for text in said] == [True]
    price = warned(lambda: fitted.predict(X))[0]
    logit = np.log(price / (1.0 - price))
    np.testing.assert_allclose(logit[gap], logit[~gap].mean(), atol=1e-10)


def test_one_warning_where_no_blank_row_has_a_claim():
    X, y, rows = book()
    X["year"] = X.age + 1.0
    y = np.where(X.age.isna(), 0.0, y)
    terms = [sg.s("age", missing="level"), sg.term("year", sg.Numeric(missing="level"))]
    terms.append(sg.term("area", sg.RandomEffect()))
    fitted, said, where = warned(lambda: model(*terms).fit_reml(X, y, **rows))
    count = int((X.age.isna() & (rows["sample_weight"] > 0)).sum())
    assert [f"'age' ({count} rows), 'year' ({count} rows)" in text for text in said] == [True]
    assert where == [__file__]
    price, said, where = warned(lambda: fitted.predict(X[X.age.isna()][:3]))
    assert ["'age' (3 rows), 'year' (3 rows)" in text for text in said] == [True]
    assert where == [__file__]
    assert (price > 0.2 * fitted.predict(X[X.age.notna()]).mean()).all()
    # Reading fitted random effects does not warn about blank rows.
    assert warned(lambda: fitted.random_effects("area"))[1] == []


@pytest.mark.parametrize(
    ("missing", "marks"),
    [("level", []), ("average", []), ("level", [sg.cat("found")])],
    ids=["its own level", "average", "held by another"],
)
def test_a_column_that_arrives_empty_is_said(missing, marks):
    """Predicting on 100 or more all-blank rows warns of a possible failed join; fewer stay silent.

    Users are alerted when a full scoring table arrives empty, without noise on small batches.
    """
    X, y, _ = book()
    X["found"] = np.where(X.age.isna(), "no", "yes")
    fitted, said, _ = warned(lambda: model(sg.s("age", missing=missing), *marks).fit(X, y))
    assert said == []
    assert warned(lambda: fitted.predict(X))[1] == []
    empty = X.assign(age=np.nan, found="no")
    said = warned(lambda: fitted.predict(empty))[1]
    assert ["'age' (1500 rows)" in text for text in said] == [True]
    assert warned(lambda: fitted.predict(empty[:99]))[1] == []


def test_one_refusal_names_every_blank_column():
    X, y, _ = book()
    first = np.arange(len(X)) < 7
    X["year"], X["km"] = X.age + 1.0, np.where(first, np.nan, 1.0 + np.arange(len(X)))
    declared = [sg.s("age"), "year", sg.s("km"), sg.cat("area")]
    count, seen = int(X.age.isna().sum()), (X.age.notna() & X.km.notna()).to_numpy()
    fitted = model(*declared).fit(X[seen], y[seen])
    for call in (lambda: model(*declared).fit(X, y), lambda: fitted.predict(X)):
        with pytest.raises(ValueError) as refused:
            call()
        said = str(refused.value)
        head = f"X column 'age' must contain only finite values; {count} of {len(X)} rows are blank"
        assert said.startswith(head)
        assert f"'age', 'year' ({count} rows" in said and "'km' (7 rows)" in said
        assert 'missing="level"' in said and 'missing="average"' in said
    with pytest.raises(ValueError, match=r"'age', 'year' \(.*'km' \(7 rows\).*missing=\"level\""):
        warned(lambda: sg.SuperGLM(family="poisson", splines=["km"]).fit(X, y))
    with pytest.raises(ValueError, match='missing="level"') as refused:
        fitted.predict(X[~seen][-1:])
    # A single blank row is all-blank by construction and must not ask about a failed join.
    assert "join" not in str(refused.value)


def test_a_term_that_takes_no_blank_is_sent_to_a_text():
    """Blank labels in a ``RandomEffect`` or ``FactorSmooth`` are refused with ``.fillna("unknown")`` and never suggest ``missing=``."""
    X, y, _ = book()
    kept, km = X.index % 9 != 0, X.age.fillna(50.0)
    X = X.assign(km=km, broker=X.area.where(kept, None))
    smooth = sg.FactorSmooth("km", group="broker")
    for reader in (sg.term("broker", sg.RandomEffect()), sg.interaction(smooth)):
        with pytest.raises(ValueError, match="'broker' contains missing.*167 of 1500") as refused:
            model(reader).fit_reml(X, y)
        assert '.fillna("unknown")' in str(refused.value) and "missing=" not in str(refused.value)


@pytest.mark.parametrize("dtype", [float, object])
@pytest.mark.parametrize(  # ``None`` omits a main effect on ``age``, which ``basis="sz"`` requires.
    "basis, missing", [("fs", None), *itertools.product(("fs", "sz"), ("error", *OPTION))]
)
def test_a_factor_smooth_refuses_a_blank_number(basis, missing, dtype):
    """A blank numeric value in a ``FactorSmooth`` is refused at fit time regardless of any main-effect ``missing=`` option.

    Otherwise the smooth would add a constant offset to blank rows and ``predict()`` would fail on the training data.
    """
    X, y, _ = book()
    X["age"], count = X.age.astype(dtype), X.age.isna().sum()
    beside = [NUMBER["cr"](missing=missing)] if missing else []
    smooth = sg.interaction(sg.FactorSmooth("age", group="area", k=5, basis=basis))
    for discrete in EITHER:
        with pytest.raises(ValueError, match=f"'age' must.*{count} of 1500 rows") as refused:
            model(*beside, smooth, discrete=discrete).fit_reml(X, y)
        said = str(refused.value)
        assert f"leave 'age:area:{basis}' out" in said
        assert 'missing="level"' not in said and "fillna" not in said


def test_the_option_is_given_by_name_and_only_to_terms_that_have_it():
    curves = sg.Spline, sg.PSpline, sg.BSplineSmooth, sg.NaturalSpline, sg.CubicRegressionSpline
    others = sg.Numeric, sg.Polynomial, sg.Piecewise, sg.Categorical, sg.OrderedCategorical
    for taker in (sg.s, sg.cat, *curves, *others):
        option = inspect.signature(taker).parameters["missing"]
        assert option.kind is inspect.Parameter.KEYWORD_ONLY, taker
    smooth = partial(sg.FactorSmooth, "km", group="broker")
    for refusing in (partial(sg.re, "broker"), sg.RandomEffect, smooth):
        with pytest.raises(ValueError, match=r'must be .error., got .level.*\.fillna\("unknown"\)'):
            refusing(missing="level")


def test_a_column_with_no_value_at_all_is_refused_without_the_option():
    X, y, _ = book()
    empty = X.assign(age=np.nan)
    for missing in ("error", "level", "average"):
        with pytest.raises(ValueError, match="X column 'age'.*did a join fail") as refused:
            model(sg.s("age", missing=missing), sg.cat("area")).fit(empty, y)
        assert '"level"' not in str(refused.value)


def test_an_infinite_value_beside_blanks_is_named_with_its_count():
    X, y, _ = book()
    terms = [sg.s("age", missing="level"), sg.cat("area")]
    fitted, bad = model(*terms).fit(X, y), X.assign(age=X.age.where(X.index > 1, np.inf))
    for call in (lambda: model(*terms).fit(bad, y), lambda: fitted.predict(bad)):
        with pytest.raises(ValueError, match="X column 'age'.*2 of 1500 rows") as refused:
            call()
        assert "missing=" not in str(refused.value)


def test_a_text_in_a_column_of_numbers_is_named_and_not_its_blanks():
    X, y, _ = book()
    X["age"] = X.age.astype(object).where(X.index != 3, "ten")
    for kind, missing in zip(["cr", "slope", "line"], ["error", *OPTION], strict=True):
        with pytest.raises(ValueError, match="'age'.*convert") as refused:
            model(NUMBER[kind](missing=missing), sg.cat("area")).fit(X, y)
        assert "missing=" not in str(refused.value)


@pytest.mark.pins_behaviour
def test_a_model_without_the_option_holds_nothing_of_it(monkeypatch):
    """Pin that terms without ``missing=`` store no blank attributes and skip blank-handling scans.

    Saved ``SandwichCovariance`` objects hash every term attribute, so adding blank attributes to
    opted-out terms would reject saved models.
    """
    X, y, rows = book()
    X = X.assign(age=X.age.fillna(50.0))
    names = {kind: f"{kind} age" for kind in ("cr", "slope", "polynomial", "line")}
    X = X.assign(order=X.area.to_numpy(), **{name: X.age for name in names.values()})
    ages = [sg.term(name, NUMBER[kind]().spec) for kind, name in names.items()]
    area = sg.cat("area")
    order = sg.term("order", sg.OrderedCategorical(order=list("ABC"), basis=sg.Polynomial(1)))
    terms = (*ages, area, sg.interaction(ages[0], area), order)
    # Verify blank-row helpers are never called when no term opts in.
    for name in ("_level_holders", "blank_rows"):
        monkeypatch.setattr(f"superglm._predictor_compiler.{name}", None)
    fitted, read = model(*terms).fit(X, y, **rows), []
    _feed_state(SimpleNamespace(update=read.append), (fitted._specs, fitted._interaction_specs))
    assert b"_levels=" in read and not {b"missing=", b"_blank="} & set(read)


def test_the_option_is_checked_where_it_is_written():
    for declare in (sg.Spline, sg.Numeric, lambda **o: sg.Polynomial(2, **o)):
        with pytest.raises(ValueError, match="missing='mean'"):
            declare(missing="mean")


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("name", ["Numeric", "Polynomial"])
def test_a_light_feature_class_loads_no_frame_library(name):
    """Reading ``superglm.Numeric`` or ``superglm.Polynomial`` loads neither pandas nor narwhals.

    Pins that behaviour: a child forked beside other threads crashed on macOS while loading pandas.
    Mutation check: importing pandas at the top of ``superglm.features.missing`` fails this.
    """
    code = f"import sys; from superglm import {name}; print({{'pandas', 'narwhals'}} & sys.modules.keys())"
    ran = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert ran.stdout.strip() == "set()"
