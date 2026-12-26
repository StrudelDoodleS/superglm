"""Tests for blank values (``missing=``) with relativity caps, post-fit repairs, and change points."""

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import minimize
from scipy.special import xlogy

import superglm as sg
from superglm.distributional import NegativeBinomialLS

from .test_missing_level import EITHER, OPTION, book, by_hand, in_turn, model, warned
from .test_missing_level_factors import BANDS, bands

C = sg.Constraint
ENGINES = "glm", "lss"
KNOTS = {"knots": [30.0, 45.0, 60.0], "boundary": (18.0, 80.0)}


def curve(kind="cr", **options):
    return sg.s("age", kind=kind, **KNOTS, **options)


def line(**options):
    return sg.term("age", sg.Piecewise([30.0, 50.0, 70.0], base=50.0, **options))


def ordered(constraint=None, **options):
    basis = sg.Spline(knots=["2", "4"], constraint=constraint)
    return sg.term("region", sg.OrderedCategorical(order=BANDS, base="3", basis=basis, **options))


def claims(data):
    """Return ``data()`` with 1 added to the response on every row whose first column is blank."""
    X, y, rows = data()
    return X, y + X.iloc[:, 0].isna(), rows


def fitted_with(engine, *terms, discrete=False):
    """Return a fit callable for ``terms`` using ``SuperGLM`` (``"glm"``) or ``SuperLSS`` (``"lss"``)."""
    if engine == "glm":
        built = model(*terms, discrete=discrete)
        return lambda *data, **rows: built.fit_reml(*data, **rows)
    family = NegativeBinomialLS()
    built = sg.SuperLSS(family, family.mean(*terms), family.theta(), discrete=discrete)
    return lambda X, y, sample_weight: built.fit_reml(X, y, np.ceil(sample_weight))


# -- caps -------------------------------------------------------------------------------

# (term builder, dataset builder, reference value for relativity or None to use the curve average)
CAPPED = {
    "curve": (curve, book, None),
    "bs": (lambda **o: curve("bs", **o), book, None),
    "monotone": (lambda **o: curve("ps", **o), book, None),
    "points": (lambda **o: curve(**o).jump(at=25.0).kink(at=51.0), book, None),
    "line": (line, book, 50.0),
    "ordered": (ordered, bands, "3"),
}


def printed(fitted, X, column, against):
    """Return the blank relativity against ``against``, or against the log-scale mean over
    non-blank rows of ``X``."""
    blank = X[X[column].isna()][:1]
    if against is not None:
        return fitted.predict(blank)[0] / fitted.predict(blank.assign(**{column: against}))[0]
    level, others = (np.log(fitted.predict(rows)) for rows in (blank, X[X[column].notna()]))
    return np.exp(level[0] - others.mean())


@in_turn("kind, engine, discrete", CAPPED, ENGINES, EITHER)
def test_a_cap_holds_the_level_with_the_curve(kind, engine, discrete):
    """A fit-time relativity cap bounds the blank rows' level alongside the main curve.

    Without the cap the blank relativity exceeds 1.2; with ``cap(0.8, 1.1)`` it sits at 1.1.
    """
    declare, data, against = CAPPED[kind]
    X, y, rows = claims(data)
    column, weight = X.columns[0], rows["sample_weight"]
    rule = C.fit.cap(0.8, 1.1)
    rule = C.fit.increasing & rule if kind == "monotone" else rule
    fits = fitted_with(engine, declare(missing="level", constraint=rule), discrete=discrete)
    fitted = fits(X, y, sample_weight=weight)
    live = weight > 0
    assert printed(fitted, X[live], column, against) == pytest.approx(1.1, rel=1e-6)
    free = fitted_with(engine, declare(missing="level"), discrete=discrete)
    assert printed(free(X, y, sample_weight=weight), X[live], column, against) > 1.2


@pytest.mark.parametrize("kind", ["curve", "points"])
def test_a_level_on_its_cap_leaves_the_rest_of_the_fit_right(kind):
    """When a blank level binds on its cap, non-blank predictions and deviance match a fixed-offset twin.

    Reference: ``missing="average"`` with ``log(1.1)`` added to the offset on blank rows.
    """
    X, y, rows = claims(book)
    declare, rule = CAPPED[kind][0], C.fit.cap(0.8, 1.1)
    fitted = model(declare(missing="level", constraint=rule), sg.cat("area")).fit(X, y, **rows)
    offset = rows["offset"] + X.age.isna() * np.log(1.1)
    twin = model(declare(missing="average", constraint=rule), sg.cat("area")).fit(
        X, y, sample_weight=rows["sample_weight"], offset=offset
    )
    seen = X.age.notna()
    np.testing.assert_allclose(fitted.predict(X[seen]), twin.predict(X[seen]), rtol=1e-6)
    assert fitted.result.deviance == pytest.approx(twin.result.deviance, rel=1e-9)


@pytest.mark.parametrize("kind", ["line", "ordered"])
def test_a_level_on_its_cap_is_a_capped_flag_beside_the_curve(kind):
    """Under a one-sided upper cap, a piecewise or ordered blank level matches a capped indicator factor.

    If a cap without a lower bound were mishandled, predictions would diverge from the manual twin.
    """
    declare, data, against = CAPPED[kind]
    X, y, rows = claims(data)
    column, rule = X.columns[0], C.fit.cap(None, 1.1)
    hand = X.assign(**{column: X[column].fillna(against)})
    hand["blank"] = np.where(X[column].isna(), "yes", "no")
    flag = sg.cat("blank", base="no", constraint=rule)
    fitted = model(declare(missing="level", constraint=rule)).fit(X, y, **rows)
    twin = model(declare(constraint=rule), flag).fit(hand, y, **rows)
    np.testing.assert_allclose(fitted.predict(X), twin.predict(hand), rtol=1e-6)


@pytest.mark.parametrize("why", ["a given curve", "interactions"])
def test_a_cap_that_cannot_hold_the_level_leaves_it_free_and_says_so(why):
    X, y, rows = claims(book)
    old, area = model(sg.s("age", **KNOTS)).fit(X[X.age.notna()], y[X.age.notna()]), sg.cat("area")

    against = {} if why == "interactions" else {"against": old}

    def under(most, crossed):
        rule = C.fit.cap(0.5, most, **against)
        age = curve("ps", missing="level", constraint=rule if against else rule.with_interactions)
        terms = [age, area] + [sg.interaction(age, area)] * crossed
        return warned(lambda: model(*terms).fit(X, y, **rows))

    fitted, said, _ = under(1.5, crossed=not against)
    named = [text for text in said if "does not hold the level of the blank rows" in text]
    assert len(named) == 1 and "'age'" in named[0] and why in named[0]
    live = X[rows["sample_weight"] > 0]
    assert printed(fitted, live.assign(area="A"), "age", None) > 1.6
    # A cap placed at the unconstrained blank level must not report the level as binding.
    level = under(9.0, crossed=False)[0].term_inference("age").missing.relativity
    met, _, _ = under(level, crossed=False)
    assert met.term_inference("age").missing.relativity == pytest.approx(level, rel=1e-7)
    assert "on the term's cap" not in str(met.summary())


def test_a_cap_reads_last_years_curve_at_the_average_of_the_years_that_are_known():
    """A cap against an earlier model evaluates a blank numeric partner at its non-blank average.

    Otherwise blank partner values would fail the interaction cap or shift the comparison curve.
    """
    X, y, _ = book()
    rng = np.random.default_rng(4)
    now = X.assign(age=X.age.fillna(50.0), year=rng.integers(2019, 2024, len(X)).astype(float))
    y = rng.poisson(np.exp(0.004 * (now.age - 50.0) * (now.year - 2017.0))).astype(float)

    def crossed(rule=None, **options):
        age, year = curve(constraint=rule), sg.term("year", sg.Numeric(**options))
        return model(age, year, sg.interaction(age, year))

    last = crossed().fit_reml(now.assign(year=now.year - 2.0), y)
    now.loc[X.age.isna(), "year"] = np.nan
    fitted = crossed(C.fit.cap(0.999, 1.001, against=last), missing="average").fit_reml(now, y)
    at = pd.DataFrame({"age": np.linspace(18.0, 80.0, 50), "year": now.year.mean()})
    apart = np.log(fitted.predict(at) / last.predict(at))
    assert np.ptp(apart) < np.log(1.001 / 0.999) + 1e-9


@in_turn("engine, discrete", ENGINES, EITHER)
def test_a_cap_against_a_model_holds_in_the_year_the_pair_is_measured_from(engine, discrete):
    """NEON: ages were first recorded in 2022, so the pair of age and year averages the years 2022
    to 2024 and the whole book 2019 to 2024. The new prices over last year's, along age and each
    from its average, stay in the cap of 0.98 to 1.02 in the pair's average year, and reach it.
    Read at the whole book's average year, the cap let them run from 0.64 to 1.49."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({"age": rng.integers(18, 81, 3000), "year": rng.integers(2019, 2025, 3000)})
    X = X.astype(float)
    slope = 0.01 * (X.age - 50.0) * (X.year - 2022.0)
    then, now = (rng.poisson(np.exp(slope)).astype(float) for _ in range(2))
    X.loc[X.year < 2022.0, "age"] = np.nan

    def crossed(y, rule=None):
        age, year = curve(constraint=rule, missing="average"), sg.term("year", sg.Numeric())
        terms = age, year, sg.interaction(age, year)
        return fitted_with(engine, *terms, discrete=discrete)(X, y, sample_weight=np.ones(len(X)))

    last = crossed(then)
    fitted = crossed(now, C.fit.cap(0.98, 1.02, against=last))
    seen = X.dropna()
    at = seen.assign(year=seen.year.mean())
    apart = np.log(fitted.predict(at) / last.predict(at))
    ratio = np.exp(apart - apart.mean())
    assert 0.98 - 1e-6 < ratio.min() and ratio.max() < 1.02 + 1e-6
    assert ratio.min() < 0.981 or ratio.max() > 1.019


# -- repairs after the fit ---------------------------------------------------------------


@in_turn("kind, engine, missing", ["curve", "ordered"], ENGINES, OPTION)
def test_a_repair_moves_the_curve_and_not_the_level(kind, engine, missing):
    X, y, rows = book() if kind == "curve" else bands()
    column, weight = X.columns[0], rows["sample_weight"]
    declare = {"curve": lambda **o: curve("ps", **o), "ordered": ordered}[kind]
    term = declare(missing=missing, constraint=C.postfit.increasing)
    fitted = fitted_with(engine, term)(X, y, sample_weight=weight)
    blank = X[X[column].isna()][:1]
    before = np.log(fitted.predict(blank)[0])
    axis = np.sort(X[column].dropna().unique())
    grid = X[:1].loc[X.index[:1].repeat(len(axis))].assign(**{column: axis})
    assert np.diff(fitted.predict(grid)).min() < -1e-3
    fitted.apply_shape_postfit(*[X] * (engine == "glm"))
    assert np.diff(fitted.predict(grid)).min() > -1e-9
    # Post-fit repair re-estimates the shared intercept, so the blank prediction stays close.
    if engine == "glm" and kind == "curve" and missing == "level":
        assert np.log(fitted.predict(blank)[0]) == pytest.approx(before, abs=0.02)
    assert np.isfinite(fitted.predict(X)).all()
    if missing == "average":
        # Summary notes report expected responses from the repaired model, not the pre-repair fit.
        counted = np.where(X[column].isna(), np.ceil(weight) if engine == "lss" else weight, 0.0)
        table = fitted.summary()
        said = " ".join(table.note) if engine == "lss" else " ".join(str(table).split())
        assert f"seen, {counted @ fitted.predict(X):.6g} expected" in said


# -- change points ------------------------------------------------------------------------


@in_turn("kind, engine, discrete", ["rule", "jump", "kink", "break"], ENGINES, EITHER)
def test_a_place_is_found_as_beside_a_yes_or_no_column(kind, engine, discrete):
    X, y, rows = book()
    y = np.where(X.age.fillna(0) > 50, y + 1.0, y)

    def declared(at, **options):
        if kind == "rule":
            rule = C.fit.increasing.below(at)
            return sg.s("age", kind="ps", k=9, constraint=rule, **options)
        if kind == "break":
            return sg.term("age", sg.Piecewise([at], base=float(X.age.min()), **options))
        return getattr(sg.s("age", k=8, **options), kind)(at=at)

    turn, other = sg.change_point(), sg.change_point()
    weight = rows["sample_weight"]
    fitted = fitted_with(engine, declared(turn, missing="level"), discrete=discrete)(
        X, y, sample_weight=weight
    )
    twin = fitted_with(engine, declared(other), "blank", discrete=discrete)(
        by_hand(X), y, sample_weight=weight
    )
    found = fitted.change_point(turn).position
    assert found == twin.change_point(other).position
    np.testing.assert_allclose(fitted.predict(X), twin.predict(by_hand(X)), rtol=1e-6)
    if engine == "lss":
        table = fitted.summary().set_index("term")
        told = table.note.str.contains("Change point on")
        assert told["age"] and not told["age[(missing)]"]
        assert np.isfinite(table.p_value["age[(missing)]"])
    averaged = fitted_with(engine, declared(turn, missing="average"), discrete=discrete)(
        X, y, sample_weight=weight
    )
    at = averaged.change_point(turn).position
    typed = fitted_with(engine, declared(at, missing="average"), discrete=discrete)(
        X, y, sample_weight=weight
    )
    np.testing.assert_allclose(averaged.predict(X), typed.predict(X), rtol=1e-6)


@in_turn("kind, missing", ["break under a cap", "break", "kink", "jump"], OPTION)
def test_a_place_is_judged_as_if_it_had_been_typed(kind, missing):
    """Change-point profile deviances with blanks match refitting at each candidate position.

    Profile and fixed-position deviances agree within ~0.0003 (checked to 0.01), whereas
    misreading blank rows during the profile search moves deviance by 4 or more.
    """
    X, y, rows = claims(book)

    def declared(at):
        if kind in ("jump", "kink"):
            return getattr(sg.s("age", k=8, missing=missing), kind)(at=at)
        rule = {"constraint": C.fit.cap(0.8, 1.1)} if "cap" in kind else {}
        line = sg.Piecewise([at], base=float(X.age.min()), missing=missing, **rule)
        return sg.term("age", line)

    turn = sg.change_point()
    tried = model(declared(turn)).fit(X, y, **rows).change_point(turn)
    for at, deviance in [*zip(tried.candidates, tried.deviance, strict=True)][5::20]:
        typed = model(declared(at)).fit(X, y, **rows)
        assert deviance == pytest.approx(typed.result.deviance, abs=0.01)


def test_a_break_under_a_cap_is_judged_from_the_base_it_has_there():
    """NEON: each candidate's deviance is that of the best line under the cap, found by SciPy: a
    straight line on each side of the break, and three log ratios to the busiest knot (two knots and
    the blank level) in log(0.75) to log(1.3). The busiest knot is the break at most candidates and
    an end of the line without it. Measuring the blanks from that end put the deviances out by up to
    22 and chose 41, not 30."""
    rng = np.random.default_rng(42)
    age = rng.integers(18, 79, 3000).astype(float)
    age[rng.random(len(age)) < 0.17] = np.nan
    blank = np.isnan(age)
    mean = 0.45 * np.where(blank, 1.75, np.exp(0.015 * np.maximum(40.0 - age, 0.0)))
    y = rng.poisson(mean).astype(float)
    turn, limits = sg.change_point(within=(30.0, 55.0)), (0.75, 1.3)
    line = sg.Piecewise([turn], missing="level", constraint=C.fit.cap(*limits))
    tried = model(sg.term("age", line)).fit(pd.DataFrame({"age": age}), y).change_point(turn)

    def best(at):
        knots = np.array([18.0, at, 78.0])
        hats = np.column_stack([np.interp(age, knots, hat) for hat in np.eye(3)])
        hats[blank] = 0.0
        others = np.delete(hats, np.argmax(hats.sum(axis=0)), axis=1)
        columns = np.column_stack([np.ones(len(y)), others, blank])

        def loss(beta):
            eta = columns @ beta
            return np.sum(np.exp(eta) - y * eta), columns.T @ (np.exp(eta) - y)

        bounds = [(None, None), *[tuple(np.log(limits))] * 3]
        options = {"ftol": 1e-14, "gtol": 1e-9}
        found = minimize(loss, np.zeros(4), jac=True, bounds=bounds, options=options)
        return 2.0 * (found.fun + np.sum(xlogy(y, y) - y))

    reference = [best(at) for at in tried.candidates]
    np.testing.assert_allclose(tried.deviance, reference, atol=0.01)
    assert tried.position == tried.candidates[np.argmin(reference)]


def test_a_cap_holds_the_level_of_a_term_with_a_place_to_find():
    X, y, rows = claims(book)
    turn = sg.change_point()
    rule = C.fit.increasing.below(turn) & C.fit.cap(0.8, 1.1)
    age = sg.s("age", kind="ps", k=9, missing="level", constraint=rule)
    fitted = model(age).fit_reml(X, y, **rows)
    live = X[rows["sample_weight"] > 0]
    assert printed(fitted, live, "age", None) == pytest.approx(1.1, rel=1e-6)
