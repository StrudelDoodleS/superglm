"""Tests for blank covariate values (``missing=``) across ``SuperLSS`` predictors.

Reference: the equivalent model with blank values replaced manually alongside an indicator column,
plus external R reference outputs from ``tests/oracles/missing_values_reference.R``.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional import GammaLS, NegativeBinomialLS

from ._prediction_reference import said_by
from .test_missing_level import (
    EITHER,
    NUMBER,
    OPTION,
    SHORT,
    blank_columns,
    book,
    by_hand,
    in_turn,
    model,
    warned,
)
from .test_missing_level_factors import BANDS, bands, ordered


def counts(*mean, theta=(), **options):
    family = NegativeBinomialLS()
    intercept = options.pop("intercept", True)
    return sg.SuperLSS(
        family, family.mean(*mean, intercept=intercept), family.theta(*theta), **options
    )


def severity(X, seed=2):
    rng = np.random.default_rng(seed)
    mean = np.exp(np.where(X.age.isna(), 0.4, 0.3 * np.sin(X.age.fillna(0) / 9)))
    return rng.gamma(3.0, mean / 3.0)


@in_turn("kind, discrete", SHORT, EITHER)
def test_a_level_on_each_parameter_is_the_twins_yes_or_no_column(kind, discrete):
    X, _, rows = book()
    y, family, weight = severity(X), GammaLS(), np.ceil(rows["sample_weight"])

    def fitted(term, frame, *beside):
        mean, spread = (
            family.mean(term, *beside, sg.cat("area")),
            family.scale(term, *beside),
        )
        model = sg.SuperLSS(family, mean, spread, discrete=discrete, weight_semantics="frequency")
        return model.fit_reml(frame, y, weight, reml_tol=1e-9).predict_parameters(frame)

    level = fitted(NUMBER[kind](missing="level"), X)
    np.testing.assert_allclose(level, fitted(NUMBER[kind](), by_hand(X), "blank"), rtol=1e-4)


@in_turn("kind, intercept, missing, discrete", [*SHORT, "select", "closed"], EITHER, OPTION, EITHER)
def test_predict_gives_a_blank_row_what_was_fitted(kind, intercept, missing, discrete):
    """Blank-row predictions match fitted link values in ``SuperLSS``, with or without an intercept.

    Without an intercept a spline is not centred, so its blank average row is non-zero and must be
    preserved at prediction time.
    """
    X, y, _ = book()
    X["age"] = np.clip(X.age + np.random.default_rng(5).uniform(-0.5, 0.5, len(X)), 18, 80)
    options = {"discrete": discrete, "n_bins": 12, "intercept": intercept}
    model = counts(NUMBER[kind](missing=missing), **options).fit_reml(X, y)
    blank = X.age.isna().to_numpy()
    eta = model._model.fit_state.solver_result.eta[blank, 0]
    np.testing.assert_allclose(np.log(model.predict(X)[blank]), eta, atol=1e-11)


@pytest.mark.parametrize(
    ("missing", "special", "n"),
    [("level", False, 600), ("average", False, 1500), *(("average", True, n) for n in (600, 1500))],
)
def test_a_blank_beside_a_shrunk_curve_of_bands_is_predicted_as_fitted(missing, special, n):
    """Ordered terms with ``select=True`` match fitted link values for ``"level"`` and ``"average"``.

    Exercises per-row (``n=600``) and compressed or binned (``n=1500``) paths, with and without a
    free special level; under ``"level"`` the blank-row score sums to zero.
    """
    X, y, _ = bands(n)
    if special:
        X.loc[X.region.notna() & (np.arange(n) % 5 == 0), "region"] = "other"
    basis = sg.Spline(kind="ps", k=5, select=True)
    specials = ["other"] if special else None
    term = sg.OrderedCategorical(order=BANDS, basis=basis, specials=specials, missing=missing)
    model = counts(sg.term("region", term), "age", discrete=n > 1000).fit_reml(X, y)
    eta = model._model.fit_state.solver_result.eta[:, 0]
    np.testing.assert_allclose(np.log(model.predict(X)), eta, atol=1e-10)
    blank = X.region.isna().to_numpy()
    if missing == "level":
        mean, theta = model.predict_parameters(X)[blank].to_numpy().T
        score = (y[blank] - mean) / (1.0 + mean / theta)
        assert score.sum() == pytest.approx(0.0, abs=1e-6 * y[blank].sum())


def test_a_free_level_beside_no_blank_row_at_the_fit():
    """An ordered term with a special and ``missing="level"`` matches a plain fit on complete data.

    Otherwise opting into blanks on a dataset or fold with no blanks would fail or shift predictions.
    """
    X, y, _ = bands(blank=0.0)
    fitted = counts(ordered("free level", missing="level")).fit_reml(X, y)
    plain = counts(ordered("free level")).fit_reml(X, y)
    np.testing.assert_allclose(fitted.predict(X), plain.predict(X), rtol=1e-10)


@pytest.mark.parametrize("method", ["split", "layer"])
def test_a_splice_reads_a_blank_in_each_piece_as_the_twins(method):
    X, _, _ = book()
    y = severity(X)

    def fitted(frame, *terms):
        splice = sg.Splice(GammaLS(), threshold=2.0, terms=terms, method=method)
        return splice.fit_reml(frame, y).predict(frame)

    level = fitted(X, NUMBER["cr"](missing="level"))
    np.testing.assert_allclose(level, fitted(by_hand(X), NUMBER["cr"](), "blank"), rtol=1e-5)


def test_every_blank_is_read_alike():
    X, y, _ = book(600)
    term = NUMBER["points"](missing="level")
    twin = counts(term).fit_reml(X, y).predict(X)
    for age in blank_columns(X.age):
        frame = X.assign(age=age)
        np.testing.assert_array_equal(counts(term).fit_reml(frame, y).predict(frame), twin)


def test_one_warning_names_a_column_that_two_parameters_read():
    X, y, _ = book()
    y = np.where(X.age.isna(), 0.0, y)
    term = sg.s("age", missing="level")
    model, said, where = warned(lambda: counts(term, theta=[term]).fit_reml(X, y))
    count = int(X.age.isna().sum())
    assert [text.count(f"'age' ({count} rows)") for text in said if "blank" in text] == [1]
    assert __file__ in where
    _, said, where = warned(lambda: model.predict(X[X.age.isna()][:3]))
    assert [text.count("'age' (3 rows)") for text in said] == [1] and where == [__file__]


@pytest.mark.parametrize("separation", ["warn", "ignore"])
def test_blank_rows_all_stopped_at_their_limit_hold_no_level(separation):
    """Right-censored blank rows hold no level of their own and fall back to the term's average.

    Because right-censored rows give only a lower censoring bound, fitting a free level diverges.
    """
    X, _, _ = book()
    y, family, blank = severity(X), GammaLS(), X.age.isna().to_numpy()
    model = sg.SuperLSS(
        family,
        family.mean(sg.s("age", missing="level")),
        family.scale(),
        separation=separation,
    )
    model, said, _ = warned(lambda: model.fit_reml(X, y, censored=np.where(blank, "right", "none")))
    assert sum(f"'age' ({blank.sum()} rows)" in text for text in said) == 1
    note = model.summary().note.str.cat(sep=" ")
    # Censored responses are not counted as uncensored observed totals in the summary note.
    assert "no level" in note and "seen" not in note
    at_average = model.predict(X[~blank]).mean()
    assert 0.5 * at_average < model.predict(X[blank][:1])[0] < 2.0 * at_average


@pytest.mark.parametrize("missing", OPTION)
@pytest.mark.parametrize("base", ["A", "F"])
def test_a_books_draws_hold_a_level_without_a_claim_and_not_the_blank_rows(base, missing):
    """Portfolio draws must hold only the zero-response level and still draw informative blank rows.

    Tests ``region='F'`` (all-zero responses) both as a non-base level and as the base level
    under ``missing='level'`` and ``missing='average'``; if this fails, blank rows with
    positive responses would be wrongly held at their fitted mean.
    """
    rng = np.random.default_rng(3)
    region = rng.choice(["A", "B", "F", None], 3000, p=[0.5, 0.25, 0.1, 0.15])
    X = pd.DataFrame({"region": region, "use": rng.choice(["x", "y"], 3000)})
    y = rng.poisson(0.2, 3000) * (X.region != "F").to_numpy(float)
    region, use = sg.cat("region", base=base, missing=missing), sg.cat("use")
    for terms in ([region], [region, use, sg.interaction(region, use)]):
        fitted, _ = said_by(lambda: counts(*terms).fit(X, y))
        for rows, held in ((X, (X.region == "F").sum()), (X[X.region.isna()], 0)):
            drawn, _ = said_by(lambda: fitted.portfolio(rows, n_draws=50))
            assert drawn.held_rows.get("mean", 0) == held and drawn.total_sd > 0


@pytest.mark.parametrize("rows", [9, 10])
def test_a_later_parameter_asks_for_ten_blank_rows_that_say_something(rows):
    """Secondary ``SuperLSS`` parameters require at least ten informative blank rows to fit a level.

    With nine blank rows ``theta`` falls back to the average and warns on ``theta:age`` so the fit
    converges; with ten it fits its own level.
    """
    X, y, _ = book()
    gap = X.age.isna().to_numpy()
    y = y + gap * (np.cumsum(gap) <= rows)
    keep = ~gap | (y > 0) & (np.cumsum(gap) <= rows)
    term = sg.s("age", missing="level")
    fit = counts(term, theta=[term]).fit_reml
    fitted, said, _ = warned(lambda: fit(X[keep], y[keep]))
    levels = [fitted.term_inference(name, "age").missing.fitted for name in ("mean", "theta")]
    assert fitted.result_.converged and levels == [True, rows == 10]
    named = [f"'theta:age' ({rows} rows)" in text for text in said if "blank" in text]
    assert named == [True] * (rows == 9)


@in_turn("make, claims", [model, counts], EITHER)
def test_a_yes_without_a_claim_is_not_in_the_average_of_a_yes_or_no_number(make, claims):
    """A binary numeric column excludes a zero-response value from its blank average in both classes.

    Whether blank rows have zero response or read ``"average"``, blanks match the identified value
    rather than being pulled by the separated one.
    """
    X, y, _ = book()
    flag = 1.0 * (np.random.default_rng(2).random(len(X)) < 0.05)
    X["flag"] = np.where(X.age.isna(), np.nan, flag)
    y = np.where((X.flag == 0.0) | (claims & X.flag.isna()), y, 0.0)
    term = sg.term("flag", sg.Numeric(missing="average" if claims else "level"))
    fitted = warned(lambda: make(term, sg.cat("area")).fit_reml(X, y))[0]
    blank, no = fitted.predict(pd.DataFrame({"flag": [np.nan, 0.0], "area": ["A", "A"]}))
    assert blank == pytest.approx(no, rel=1e-9)


def test_a_yes_or_no_number_that_runs_off_is_reported_beside_blank_rows():
    """Separation on a binary numeric column is still raised under ``missing="average"``.

    Zero-response rows on value 0 trigger ``SeparationError`` whether or not blank rows carry
    positive responses.
    """
    X, y, _ = book()
    X["flag"] = (1.0 * (np.arange(len(X)) % 8 > 0)).astype(float)
    X.loc[X.age.isna(), "flag"] = np.nan
    term = sg.term("flag", sg.Numeric(missing="average"))
    for claimed in ((X.flag == 1.0) | X.flag.isna(), X.flag == 1.0):
        with pytest.raises(sg.SeparationError, match="flag"):
            counts(term, separation="error").fit_reml(X, np.where(claimed, y, 0.0))


def test_a_blank_is_refused_by_its_column_without_the_option():
    X, y, _ = book(600)
    for kind in SHORT:
        with pytest.raises(ValueError, match=f"X column 'age'.*{X.age.isna().sum()} of 600 rows"):
            counts(NUMBER[kind](), intercept=False).fit_reml(X, y)


@pytest.mark.parametrize(
    ("intercept", "base", "holder"),
    [(True, "yes", "flag"), (False, "no", "flag"), (False, "yes", None)],
)
def test_a_flag_whose_marking_level_has_no_column_does_not_hold_the_level(intercept, base, holder):
    """Without an intercept, a factor whose base level marks the blanks cannot hold the blank level.

    Because the base level has no indicator column, the opted-in term keeps its own level so the
    blank-row score equation still vanishes.
    """
    X, y, _ = book()
    X["flag"] = np.where(X.age.isna(), "yes", "no")
    terms = NUMBER["slope"](missing="level"), sg.cat("flag", base=base)
    fitted = counts(*terms, intercept=intercept).fit_reml(X, y)
    assert fitted.term_inference("mean", "age").missing.held_by == holder
    gap = X.age.isna()
    mean, theta = fitted.predict_parameters(X)[gap].to_numpy().T
    assert ((y[gap] - mean) / (1.0 + mean / theta)).sum() == pytest.approx(0.0, abs=1e-4)


def test_the_refusal_names_the_columns_of_every_parameter():
    """Refusals count blank columns across all parameters and name only the unopted term with its parameter.

    Otherwise users would not know which parameter's term still needs ``missing=``.
    """
    X, y, _ = book()
    X["year"] = np.where(np.arange(len(X)) < 7, np.nan, 1.0 + np.arange(len(X)))
    model = counts(sg.s("age", missing="level"), theta=[sg.s("age"), "year"])
    seen = X.year.notna() & X.age.notna()
    fitted = counts(sg.s("age", missing="level"), theta=[sg.s("age"), "year"]).fit_reml(
        X[seen], y[seen]
    )
    for call in (lambda: model.fit_reml(X, y), lambda: fitted.predict(X)):
        with pytest.raises(ValueError) as refused:
            call()
        said = str(refused.value)
        assert f"'age' ({X.age.isna().sum()} rows)" in said and "'year' (7 rows)" in said
        assert "'theta:age'" in said and "'mean:age'" not in said


@pytest.mark.parametrize("basis", ["fs", "sz"])
@pytest.mark.parametrize("missing", OPTION)
def test_a_factor_smooth_refuses_a_blank_in_either_column(basis, missing):
    """Factor smooths in ``SuperLSS`` refuse blank numeric and numeric-code group values even when the main effect opts in.

    Without this refusal the fit would silently give blank rows a constant smooth offset and fail at prediction.
    """
    X, y, _ = book()
    X["code"] = np.searchsorted(list("ABC"), X.area).astype(float)
    whole = X.assign(age=X.age.fillna(50.0))
    whole.loc[:6, "code"] = np.nan
    smooth = sg.interaction(sg.FactorSmooth("age", group="code", k=5, basis=basis))
    advice = f"leave 'mean:age:code:{basis}' out", '.fillna("unknown")'
    for discrete in EITHER:
        declared = counts(NUMBER["cr"](missing=missing), smooth, discrete=discrete)
        for frame, column, said in zip((X, whole), ("age", "code"), advice, strict=True):
            with pytest.raises(ValueError, match=f"X column '{column}'") as refused:
                declared.fit_reml(frame, y)
            assert said in str(refused.value) and 'missing="level"' not in str(refused.value)


def test_a_column_that_a_random_effect_reads_in_one_parameter_is_sent_to_a_text():
    """A column used by a ``RandomEffect`` and a factor directs users to ``.fillna("unknown")``.

    Suggesting ``missing=`` would fail because the random-effect predictor cannot opt in.
    """
    X, y, _ = book()
    X.loc[:6, "area"] = None
    with pytest.raises(ValueError, match="'area'.*7 of 1500 rows") as refused:
        counts(sg.term("area", sg.RandomEffect()), theta=[sg.cat("area")]).fit_reml(X, y)
    assert '.fillna("unknown")' in str(refused.value) and "missing=" not in str(refused.value)


def test_an_infinite_value_beside_blanks_is_named_with_its_count():
    """Infinite values beside blanks in a bounded spline are refused with column name and count.

    Otherwise boundary clipping could silently absorb ``inf`` into an endpoint instead of failing.
    """
    X, y, _ = book()
    bad, term = X.assign(age=X.age.where(X.index > 1, np.inf)), NUMBER["cr"](missing="level")
    fitted = counts(term).fit_reml(X, y)
    for call in (lambda: counts(term).fit_reml(bad, y), lambda: fitted.predict(bad)):
        with pytest.raises(ValueError, match="X column 'age'.*2 of 1500 rows") as refused:
            call()
        assert "missing=" not in str(refused.value)


def test_a_parameter_without_the_option_refuses_a_blank_that_another_takes():
    """An opted-out parameter refuses blanks even when another parameter opts in with the same levels.

    Prevents a cached categorical encoding from letting blanks pass into an opted-out predictor.
    """
    X, y, _ = bands()
    levels = [*BANDS, "(missing)"]
    terms = sg.cat("region", levels=levels, missing="level"), sg.cat("region", levels=levels)
    fitted = counts(terms[0], theta=[terms[1]]).fit(X.fillna({"region": "(missing)"}), y)
    with pytest.raises(ValueError, match="X column 'region' contains missing values"):
        fitted.term_contributions(X[X.region.isna()], reference=None)


def test_an_offset_beside_a_level():
    """An intercept-free Gamma predictor with an offset balances the mean response on blank rows.

    If the offset were mishandled on blank rows, their mean response-to-prediction ratio would
    move away from 1.
    """
    X, _, rows = book()
    y, family = severity(X), GammaLS()
    X["drift"] = rows["offset"]
    mean = family.mean(NUMBER["cr"](missing="level"), offset="drift", intercept=False)
    fitted = sg.SuperLSS(family, mean, family.scale()).fit_reml(X, y)
    ratio = (y / fitted.predict(X))[X.age.isna()]
    assert ratio.mean() == pytest.approx(1.0, abs=1e-6)


def test_a_large_frame_is_scored_as_a_small_one():
    X, y, _ = book()
    model = counts(sg.s("age", missing="level"), sg.cat("area")).fit_reml(X, y)
    many = pd.concat([X] * 12, ignore_index=True)
    np.testing.assert_allclose(model.predict(many), np.tile(model.predict(X), 12), rtol=1e-12)


# External engine reference outputs generated as black boxes by
# ``Rscript tests/oracles/missing_values_reference.R`` (R 4.5.0, mgcv 1.9-5, glmmTMB 1.1.15.2)
# on ``tests/fixtures/missing_values_book.csv``.

QUOTES = pd.DataFrame(
    {
        "age": [5.0, 0.0, 16.0, np.nan, 5.0, np.nan],
        "region": ["North", "South", "East", "North", None, None],
        "log_years": np.log(np.array([12, 6, 24, 12, 12, 3]) / 12),
    }
)
AGE = {"kind": "cr", "knots": [4.0, 8.0, 12.0, 16.0], "boundary": (0.0, 20.0), "missing": "level"}
REGION = sg.cat("region", base="North", missing="level")


@pytest.mark.parametrize("missing", ["level", "average"])
def test_a_blank_is_read_against_a_reference_level_that_is_a_group(missing):
    """NEON: grouping one level under another name moves nothing in the summary's blank row.

    NEON: if this fails, ``summary()`` of a grouped factor with blanks stops. Mutation check: on
    ``82eef075f`` it says "unseen categorical levels at predict time: ['one']".
    """
    X, _, _ = book()
    y, family = severity(X), GammaLS()
    X["area"] = X["area"].astype(object).mask(np.arange(len(X)) % 7 == 0, None)
    named = sg.collapse_levels(["A", "B", "C"], groups={"one": ["A"]})

    def fitted(**area):
        mean = family.mean(sg.cat("area", missing=missing, **area))
        return sg.SuperLSS(family, mean, family.scale()).fit(X, y)

    grouped, plain = fitted(grouping=named, base="one"), fitted(base="A")
    assert "one" in str(grouped.summary())
    found, expected = (m.term_inference("mean", "area").missing for m in (grouped, plain))
    assert found.relativity == pytest.approx(expected.relativity, rel=1e-10)
    assert found.se_log_relativity == pytest.approx(expected.se_log_relativity, rel=1e-10)


def outside_book():
    d = pd.read_csv(Path(__file__).parent / "fixtures" / "missing_values_book.csv")
    return d.assign(log_years=np.log(d.months / 12)), d.claims.to_numpy(float)


@pytest.mark.parametrize(
    ("age", "smoothing", "expected", "level", "edf", "atol"),
    [
        (
            sg.s("age", **AGE),
            {"spline_penalty": 40.0 / 4.0**3},
            [0.3474408456, -0.7879831238, -0.2612751329, 0.4051258806, 0.7660691876, -0.5625401385],
            (0.3002425304, 0.1319267838),
            9.0093632009,
            1e-6,
        ),
        (
            sg.s("age", **AGE),
            None,
            [0.2907713804, -0.5355396076, -0.1311030040, 0.4076006536, 0.6984778973, -0.5709871906],
            (0.2930006872, 0.1316511026),
            7.3647763385,
            1e-5,
        ),
        (
            sg.term("age", sg.Numeric(missing="average")),
            {},
            [0.2825122551, -0.1766026200, 0.1543070154, 0.1855014042, 0.6947082795, -0.7885969325],
            None,
            5.0,
            1e-6,
        ),
    ],
    ids=["mgcv, smoothing stated", "mgcv, REML", "glm, a slope at its average"],
)
def test_a_blanks_price_is_that_of_other_engines(age, smoothing, expected, level, edf, atol):
    """Poisson predictions, blank level, standard error, and EDF match R ``mgcv`` and ``glm``.

    Compares against R 4.5.0 (``mgcv`` 1.9-5 fixed-smoothing and REML fits, and ``stats::glm``) on
    six rows with zero, one, or two blanks; regenerate with
    ``Rscript tests/oracles/missing_values_reference.R``.
    """
    X, y = outside_book()
    built = model(age, REGION, **(smoothing or {}))
    fitted = (built.fit_reml if smoothing is None else built.fit)(X, y, offset=X.log_years)
    found = np.log(fitted.predict(QUOTES, offset=QUOTES.log_years))
    np.testing.assert_allclose(found, expected, atol=atol)
    assert fitted.result.effective_df == pytest.approx(edf, abs=atol)
    if level is not None:
        blank = fitted.term_inference("age").missing
        found = np.log(blank.relativity), blank.se_log_relativity
        np.testing.assert_allclose(found, level, atol=atol)


def test_blanks_in_both_parameters_are_those_of_another_engine():
    """Negative binomial mean, dispersion, and log-mean errors with blanks match R ``glmmTMB``.

    Compares against R 4.5.0 / ``glmmTMB`` 1.1.15.2 ``nbinom2`` on six prediction rows; regenerate
    with ``Rscript tests/oracles/missing_values_reference.R``.
    """
    X, y = outside_book()
    age, family = sg.term("age", sg.Numeric(missing="level")), NegativeBinomialLS()
    mean = family.mean(age, REGION, offset="log_years")
    fitted = sg.SuperLSS(family, mean, family.theta(age, offset="log_years")).fit(X, y)
    found = fitted.predict_parameters(QUOTES)
    claims = [1.2383865963, 0.8252458233, 1.1298132191, 1.4338997154, 2.1311890915, 0.6169138622]
    size = [2.1238650418, 0.7498323760, 9.1337458733, 0.8150727048, 2.1238650418, 0.2037681762]
    error = [0.1236984079, 0.1723077026, 0.2325749735, 0.2070454020, 0.2168236720, 0.2826427268]
    np.testing.assert_allclose(found["mean"], claims, rtol=1e-6)
    np.testing.assert_allclose(found["theta"], size, rtol=1e-6)
    np.testing.assert_allclose(
        fitted.predict_link(QUOTES, se_fit=True)[1]["mean"], error, rtol=1e-6
    )
