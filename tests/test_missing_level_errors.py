"""Tests for prediction standard errors, intervals, and term contributions with blank values.

Reference: explicit contrast matrices formed from ``predict`` and the fitted parameter covariance.
"""

from functools import cache

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

import superglm as sg
from superglm.distributional import NegativeBinomialLS

from ._prediction_reference import (
    blocks_of,
    dense_covariance,
    design_by_predict,
    designs_by_predict,
    errors_of,
    said_by,
)
from .test_missing_level import in_turn, model
from .test_missing_level_interactions import BANDS, band, book, closed, cubic, slope

ENGINES = "glm", "lss"
ENGINE = pytest.mark.parametrize("engine", ENGINES)
COLUMNS = ["age", "power", "band", "region"]


def blanked(rows, *columns):
    """Return ``rows`` with ``columns`` set to blank (``None`` for labels, ``NaN`` for numbers)."""
    empty = {name: None if name in ("band", "region") else np.nan for name in columns}
    return rows.assign(**empty)


def fitted(engine, terms, X, y, weight, fit="fit"):
    if engine == "glm":
        return getattr(model(*terms), fit)(X, y, sample_weight=weight)
    family = NegativeBinomialLS()
    built = sg.SuperLSS(family, family.mean(*terms), family.theta(terms[0]))
    return built.fit_reml(X, y, weight, max_reml_iter=3)


@cache
def every_term(engine, missing, seen):
    """Fit a model with closed-spline, numeric, ordered, and categorical blanks plus two pairs.

    Fits on all rows when ``seen`` is True, or on complete rows only when ``seen`` is False.
    """
    X, y, rows = book()
    kept = np.ones(len(X), dtype=bool) if seen else X.notna().all(axis=1).to_numpy()
    age, power = closed("age", missing=missing), slope("power", missing=missing)
    bands, region = band("band", missing=missing), sg.cat("region", missing=missing)
    terms = [age, power, bands, region, sg.interaction(age, power), sg.interaction(age, region)]
    weight = np.ceil(rows["sample_weight"])
    return fitted(engine, terms, X[kept], y[kept], weight[kept])


def dense(engine, fit, rows):
    """Return log-mean design contrasts, linear predictor values, and covariance for ``rows``."""
    if engine == "glm":
        return design_by_predict(fit, rows), np.log(fit.predict(rows)), dense_covariance(fit)
    eta = fit._require_fitted().predict_eta(rows)[:, 0]
    return designs_by_predict(fit, rows)["mean"], eta, blocks_of(fit)["mean"]


def only(engine, fit, name, contrasts):
    """Zero out all columns of ``contrasts`` outside the coefficient slices of ``name``."""
    if engine == "lss":
        fit = fit._require_fitted().compiled_predictors[0].compiled
    kept = np.zeros(contrasts.shape[1], dtype=bool)
    for group in fit._groups if engine == "glm" else fit.groups:
        kept[1 + group.start : 1 + group.end] = group.feature_name == name
    return np.where(kept, contrasts, 0.0)


def on_mean(engine, read):
    return read["mean"] if engine == "lss" else read


FITS = ("level", True), ("average", True), ("level", False), ("level", False)


@in_turn("missing, seen, engine", FITS, ENGINES)
def test_a_blank_has_the_error_of_its_contrast_in_every_reader(missing, seen, engine):
    """Intervals, link predictions, and term contributions match dense contrast errors on blanks.

    Each reader also warns once when scoring blanks for a ``missing="level"`` term trained on
    complete data.
    """
    fit, X = every_term(engine, missing, seen), book()[0]
    full = X.dropna()[:3]
    ones = [blanked(full[:1], name) for name in COLUMNS]
    rows = pd.concat([full, *ones, blanked(full[:1], *COLUMNS)], ignore_index=True)
    T, link, V = dense(engine, fit, rows)
    expected = int(missing == "level" and not seen)

    ends, said = said_by(lambda: fit.mean_interval(rows))
    reach = norm.ppf(0.975) * errors_of(T, V)
    by_hand = np.exp(np.column_stack([link, link - reach, link + reach]))
    np.testing.assert_allclose(ends, by_hand, rtol=1e-8)
    assert len(said) == expected

    blank = {"age": None, "power": np.nan, "band": pd.NA, "region": None}
    for reference in (None, blank, rows[::-1].set_axis(rows.index)):
        beside = pd.DataFrame([blank]) if isinstance(reference, dict) else reference
        its, its_link, _ = (0.0, 0.0, None) if beside is None else dense(engine, fit, beside)
        (value, error), said = said_by(
            lambda: fit.predict_link(rows, reference=reference, se_fit=True)
        )
        value, error = on_mean(engine, value), on_mean(engine, error)
        np.testing.assert_allclose(value, link - its_link, atol=1e-10)
        np.testing.assert_allclose(error, errors_of(T - its, V), rtol=1e-7, atol=1e-7)
        assert len(said) == expected
        (parts, errors), said = said_by(
            lambda: fit.term_contributions(rows, reference=reference, se_fit=True)
        )
        parts, errors = on_mean(engine, parts), on_mean(engine, errors)
        np.testing.assert_allclose(parts.sum(axis=1), link - its_link, atol=1e-10)
        assert len(said) == expected
        # Without a reference, ordered term contributions anchor at their base level rather than 0.
        for term in () if reference is None else parts:
            its_own = errors_of(only(engine, fit, term, T - its), V)
            np.testing.assert_allclose(errors[term], its_own, rtol=1e-7, atol=1e-7)


@in_turn("engine, name", ENGINES, ["age", "power"])
def test_a_blank_the_fit_never_saw_has_the_error_of_the_average(engine, name):
    """Unseen blanks read at the average carry the standard error of the mean training contrast.

    In an interaction pair they contribute zero with zero error, and a blank reference warns once.
    """
    fit, (X, _, rows) = every_term(engine, "level", False), book()
    X = X[X.notna().all(axis=1) & (rows["sample_weight"] > 0)]
    T, _, V = dense(engine, fit, X)
    average = only(engine, fit, name, T).mean(axis=0)[None]
    (parts, errors), _ = said_by(
        lambda: fit.term_contributions(blanked(X[:1], name), reference=None, se_fit=True)
    )
    part, error = (on_mean(engine, read).iloc[0] for read in (parts, errors))
    every = on_mean(engine, fit.term_contributions(X, reference=None))
    assert part[name] == pytest.approx(every[name].mean(), abs=1e-10)
    assert error[name] == pytest.approx(errors_of(average, V)[0], rel=1e-8)
    assert part["age:power"] == error["age:power"] == 0.0
    # A blank appearing only in the reference frame still triggers one column-named warning.
    _, said = said_by(lambda: fit.predict_link(X[:3], reference=blanked(X[:1], name)))
    assert len(said) == 1 and f"'{name}' (1 row)" in str(said[0])


@ENGINE
def test_a_reference_is_blank_only_where_every_term_of_its_column_takes_blanks(engine):
    X, y, rows = book()
    X, weight = X.fillna({"power": 9.0}), np.ceil(rows["sample_weight"])
    age, power = cubic("age", missing="level"), sg.term("power", sg.Numeric())
    fit = fitted(engine, [age, power], X, y, weight)
    quotes = X[["age", "power"]][:4]
    blank = quotes.assign(age=np.nan)
    moved = fit.predict_link(quotes, reference={"age": None, "power": 9.0})
    whole = fit.predict_link(quotes) - fit.predict_link(blank.assign(power=9.0))
    np.testing.assert_allclose(moved, whole, atol=1e-12)
    with pytest.raises(ValueError, match="reference column 'power': one value is required"):
        fit.predict_link(quotes, reference={"age": None, "power": None})
    with pytest.raises(ValueError, match="'power'"):
        fit.predict_link(quotes, reference=quotes.assign(age=np.nan, power=np.nan))


@in_turn("engine, column", ENGINES, ["band", "region", "age"])
def test_a_blank_that_no_term_takes_is_refused_in_the_words_of_predict(engine, column):
    """Opted-out terms raise identical refusals in ``predict``, ``predict_link``, and ``mean_interval``.

    Users see one consistent blank-column error regardless of which prediction method they call,
    including when a main curve opts in on ``age`` beside a ``FactorSmooth`` that does not.
    """
    X, y, rows = book()
    seen = X[["age", "band", "region"]].notna().all(axis=1).to_numpy()
    weight = np.ceil(rows["sample_weight"])[seen]
    smooth = sg.interaction(sg.FactorSmooth("age", group="region", k=5, basis="sz"))
    terms = [band("band"), cubic("age", missing="average"), smooth]
    fit = fitted(engine, terms, X[seen], y[seen], weight, "fit_reml")
    quotes = X[seen][:5]
    quotes = quotes.assign(**{column: [None, None, *quotes[column][2:]]})
    said = set()
    for read in (fit.predict, fit.predict_link, fit.mean_interval):
        with pytest.raises(ValueError, match=f"X column '{column}'.*2 of 5 rows") as refused:
            read(quotes)
        said.add(str(refused.value))
    assert len(said) == 1


def test_an_estimators_reference_may_be_blank_as_its_models():
    X, y, _ = book()
    terms = [cubic("age", missing="level"), sg.term("power", sg.Numeric(missing="average"))]
    X = X[["age", "power"]]
    wrapped = sg.SuperGLMRegressor(terms=terms).fit(X, y)
    given = {"reference": {"age": None, "power": None}, "se_fit": True}
    for ours, its in zip(
        wrapped.predict_link(X, **given), wrapped._model.predict_link(X, **given), strict=True
    ):
        np.testing.assert_array_equal(ours, its)


@pytest.mark.parametrize("missing", ["level", "average"])
def test_a_slope_is_averaged_over_the_rows_whose_number_has_a_value(missing):
    """Varying-slope relativities and errors average over rows where the numeric partner is non-blank.

    Where ``age`` or ``region`` is blank without an interaction level, the step is the main slope.
    """
    X, y, rows = book()
    age, power = cubic("age", missing=missing), slope("power", missing=missing)
    region = sg.cat("region", missing=missing)
    pairs = sg.interaction(age, power), sg.interaction(power, region)
    fit = model(age, power, region, *pairs).fit_reml(X, y, **rows)
    weight, there = rows["sample_weight"], X.power.notna().to_numpy()
    now, share = X[there], weight[there] / weight[there].sum()
    later = now.assign(power=now.power + 1.0)
    beta, V = np.append(0.0, fit.result.beta), dense_covariance(fit)
    for at in fit.relativities(with_se=True)["age:power"].iloc[[5, 120]].itertuples():
        steps = (design_by_predict(fit, rows.assign(age=at.x)) for rows in (later, now))
        contrast = share @ np.subtract(*steps)
        assert at.log_total_relativity == pytest.approx(contrast @ beta, abs=1e-10)
        error = errors_of(contrast[None], V)[0]
        assert at.se_log_total_relativity == pytest.approx(error, rel=1e-6)
    young = ~(X.age > 60.0)
    figure = fit.plot("age:power", X=X[young], sample_weight=weight[young])
    lines = [line.get_data() for line in figure.axes[0].lines]
    dashed = np.exp(share @ np.log(fit.predict(later) / fit.predict(now)))
    assert any(np.allclose(height, dashed, rtol=1e-10) for _, height in lines)
    drawn = max((x for x, _ in lines), key=len)
    assert (drawn.min(), drawn.max()) == (18.0, 60.0)


def test_blank_rows_give_a_region_sold_at_one_power_no_slope_of_its_own():
    """A constant-partner base region is excluded from varying-slope plots alongside averaged blanks.

    Blank rows in ``power`` or ``region`` do not fabricate slope variation for a level with one value.
    """
    X, y, rows = book()
    X.loc[X.region == "A", "power"] = 9.0
    age, power = cubic("age"), slope("power", missing="average")
    region = sg.cat("region", base="A", missing="average")
    pairs = sg.interaction(age, power), sg.interaction(power, region)
    fit = model(age, power, region, *pairs).fit(X.fillna({"age": 50.0}), y, **rows)
    words = " ".join(text.get_text() for text in fit.plot("age:power").texts)
    assert "excluding region 'A'" in " ".join(words.split())


def with_holes(n=2400):
    """Build a Poisson dataset with empty cells, zero-response cells, an absent special, and 10% blanks.

    ``region='A'`` never has ``fuel='p'``; ``region='D'`` and ``('C', 'p')`` have zero response;
    ``band`` omits ``'unknown'``; blank ``region`` rows carry positive responses.
    """
    rng = np.random.default_rng(7)
    X = pd.DataFrame(
        {
            "region": rng.choice(list("ABCD"), n, p=[0.4, 0.2, 0.2, 0.2]).astype(object),
            "fuel": rng.choice(["d", "p"], n),
            "band": rng.choice([*BANDS, "none"], n).astype(object),
            "age": rng.integers(18, 81, n).astype(float),
        }
    )
    X.loc[X.region == "A", "fuel"] = "d"
    y = rng.poisson(0.7, n).astype(float)
    y[(X.region == "D") | ((X.region == "C") & (X.fuel == "p"))] = 0.0
    for name in ("region", "band", "age"):
        X[name] = X[name].where(rng.random(n) >= 0.1, None if name != "age" else np.nan)
    return X, np.where(X.region.isna(), rng.poisson(0.7, n), y)


@pytest.mark.parametrize("missing", ["level", "average"])
def test_only_what_the_rows_leave_open_has_no_error_beside_blanks(missing):
    """Estimability checks withhold errors only on empty or separated cells, never on valid blanks.

    An averaged blank ``region`` is also estimable because it weights only estimated cells; a
    blank spline contributes 1.0 (zero log contribution and zero SE) to the pair.
    """
    X, y = with_holes()
    region, fuel = sg.cat("region", base="A", missing=missing), sg.cat("fuel", base="d")
    age, basis = sg.s("age", k=5, missing=missing), sg.Spline(kind="cr", n_knots=4)
    bands = sg.OrderedCategorical(
        order=BANDS, specials=["none", "unknown"], basis=basis, missing=missing
    )
    pairs = sg.interaction(region, fuel), sg.interaction(age, region)
    fit = said_by(lambda: model(region, fuel, age, sg.term("band", bands), *pairs).fit(X, y))[0]
    quotes = [[*"ABCD", None], ["d", "p"], [40.0, np.nan], ["1", "unknown", None, "(missing)"]]
    quotes = pd.MultiIndex.from_product(quotes, names=["region", "fuel", "age", "band"])
    quotes = quotes.to_frame(index=False)
    cell = quotes.region.fillna("blank ") + quotes.fuel
    is_open = cell.isin(["Ap", "Cp", "Dd", "Dp"]) | (quotes.band == "unknown")

    error, said = said_by(lambda: fit.predict_link(quotes, se_fit=True)[1])
    np.testing.assert_array_equal(np.isnan(error), is_open)
    known = errors_of(design_by_predict(fit, quotes), dense_covariance(fit))
    np.testing.assert_allclose(error[~is_open], known[~is_open], rtol=1e-7)
    assert len(said) == 1 and "(missing)" not in str(said[0])

    parts = said_by(lambda: fit.term_contributions(quotes, reference=None, se_fit=True))[0]
    for part in parts:
        assert (part.loc[quotes.age.isna(), "age:region"] == 0.0).all()
    cells = parts[0].loc[quotes.region.isna() & (quotes.fuel == "p"), "region:fuel"]
    assert missing == "level" or (cells != 0.0).all()


def test_a_blank_beside_many_levels_has_the_error_of_the_average_it_reads():
    """Averaged blanks on a wide (>= 64 cells) crossing keep the share-weighted average SE.

    Without excluding averaged blank rows from single-cell coding, the blank's standard error
    reflects a row in no cell rather than the levels' average, four times too large.
    """
    rng = np.random.default_rng(3)
    region, cover = rng.integers(0, 10, (2, 8000)).astype(str).astype(object)
    y = rng.poisson(1.0 + 0.5 * (region == cover)).astype(float)
    rows = pd.DataFrame({"region": np.where(rng.random(8000) < 0.1, None, region), "cover": cover})
    terms = sg.cat("region", missing="average"), sg.cat("cover")
    fit = model(*terms, sg.interaction(*terms)).fit(rows, y)
    asked = pd.DataFrame({"region": [None] * 10, "cover": [*"0123456789"]})
    link, error = fit.predict_link(asked, se_fit=True)
    known = errors_of(design_by_predict(fit, asked), dense_covariance(fit))
    np.testing.assert_allclose(error, known, rtol=1e-7)
    levels = [fit.predict_link(asked.assign(region=at)) for at in "0123456789"]
    share = rows.region.value_counts(normalize=True).sort_index().to_numpy()
    np.testing.assert_allclose(link, share @ levels, atol=1e-9)


def test_rows_with_a_blank_region_settle_a_term_beside_regions_without_claims():
    """A numeric covariate observed only on blank ``region`` rows stays estimable beside a zero-response base.

    If blank rows were misclassified as the separated base region, ``months`` would lose its error.
    """
    X, y = with_holes()
    X["months"] = np.where(X.region.isna() & (X.fuel == "d"), 1.0 + np.arange(len(X)) % 12, 0.0)
    region, fuel = sg.cat("region", base="D", missing="average"), sg.cat("fuel", base="d")
    fit = said_by(lambda: model(region, fuel, "months", sg.interaction(region, fuel)).fit(X, y))[0]
    quotes = pd.DataFrame({"region": ["A", None], "fuel": "d", "months": [0.0, 6.0]})
    error, said = said_by(lambda: fit.predict_link(quotes, se_fit=True)[1])
    known = errors_of(design_by_predict(fit, quotes), dense_covariance(fit))
    np.testing.assert_allclose(error, known, rtol=1e-6)
    assert not said
