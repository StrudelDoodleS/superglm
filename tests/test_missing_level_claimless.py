"""Tests for excluding claimless stretches from the average that blank rows read.

Reference: the simulated rate of rows off the claimless stretch, which blank rows share.
"""

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional import NegativeBinomialLS

from .test_missing_level import model, warned

C = sg.Constraint
LEVELS = list("abcde")
CURVES = {
    "smooth": lambda **o: sg.s("v", kind="ps", k=20, **o),
    "line": lambda **o: sg.term("v", sg.Piecewise([0.4, 0.8], **o)),
    "ordered": lambda **o: sg.term("v", sg.OrderedCategorical(order=LEVELS, **o)),
}


def book(kind="smooth", *, blanks, rate=1.0, low=0.8, high=1.0, n=4000, seed=1):
    """Simulate Poisson counts at ``rate`` with zero claims on ``[low, high]``.

    ``blanks`` sets the share of blank covariate rows, which still draw at ``rate``.
    """
    rng = np.random.default_rng(seed)
    v, gone = rng.random(n), rng.random(n) < blanks
    y = rng.poisson(np.where(~gone & (v >= low) & (v <= high), 0.0, rate)).astype(float)
    if kind == "ordered":
        label = np.array(LEVELS)[(v * 5).astype(int)]
        return pd.DataFrame({"v": pd.Series(np.where(gone, None, label), dtype=object)}), y
    return pd.DataFrame({"v": np.where(gone, np.nan, v)}), y


def blank_row(fitted, X):
    row = X.head(1).copy()
    row["v"] = pd.Series([None if X.v.dtype == object else np.nan], dtype=X.v.dtype)
    return float(fitted.predict(row)[0])


@pytest.mark.parametrize("blanks", [0.0, 0.1])
@pytest.mark.parametrize("kind", CURVES)
def test_a_blank_row_reads_the_average_of_the_rows_off_a_claimless_end(kind, blanks):
    """Pin that blank rows match the rate off a claimless end across curve kinds.

    Without stretch exclusion, the claimless end lowers the blank-row average to 0.6 of the
    rate or less.
    """
    X, y = book(kind, blanks=blanks)
    fitted, said, _ = warned(lambda: model(CURVES[kind](missing="average")).fit_reml(X, y))
    assert blank_row(fitted, X) == pytest.approx(1.0, abs=0.08)
    assert any("every response is 0" in text or "responses are all 0" in text for text in said)
    assert fitted._specs["v"]._blank.left_out == pytest.approx(800 * (1.0 - blanks), abs=80)


@pytest.mark.parametrize("blanks", [0.0, 0.1])
def test_a_claimless_stretch_in_the_middle_leaves_the_average_too(blanks):
    X, y = book(blanks=blanks, low=0.4, high=0.6)
    fitted = warned(lambda: model(CURVES["smooth"](missing="average")).fit_reml(X, y))[0]
    assert blank_row(fitted, X) == pytest.approx(1.0, abs=0.08)


@pytest.mark.parametrize("blanks", [0.0, 0.1])
@pytest.mark.parametrize("kind", ["smooth", "line"])
def test_a_blank_row_reads_it_in_a_distributional_fit(kind, blanks):
    X, y = book(kind, blanks=blanks, rate=2.0)
    family = NegativeBinomialLS()
    mean = family.mean(CURVES[kind](missing="average"))
    fitted = warned(lambda: sg.SuperLSS(family, mean, family.theta()).fit_reml(X, y))[0]
    row = X.head(1).assign(v=np.nan)
    assert float(np.ravel(fitted.predict(row))[0]) == pytest.approx(2.0, abs=0.12)


@pytest.mark.parametrize("blanks", [0.0, 0.1])
def test_a_blank_row_reads_the_dispersion_off_a_claimless_end(blanks):
    """Pin that an NB ``theta`` curve excludes a claimless end from its blank-row average.

    Without exclusion, an all-zero end drives ``theta`` towards 0 and lowers the blank average.
    """
    X, _ = book(blanks=blanks, n=8000)
    rng, family = np.random.default_rng(4), NegativeBinomialLS()
    y = np.where(X.v > 0.9, 0.0, rng.negative_binomial(2.0, 0.5, len(X))).astype(float)
    terms = family.mean(), family.theta(sg.s("v", kind="ps", k=8, missing="average"))
    fitted = warned(lambda: sg.SuperLSS(family, *terms).fit_reml(X, y))[0]
    theta = fitted.predict_parameters(pd.DataFrame({"v": [np.nan, 0.5]}))
    theta = np.asarray(theta, dtype=float).reshape(2, -1)[:, -1]
    assert theta[0] == pytest.approx(theta[1], rel=0.15)


@pytest.mark.parametrize("blanks", [0.0, 0.1])
@pytest.mark.parametrize("value", [0.0, 1.0])
def test_a_blank_row_reads_the_odds_off_an_end_that_is_all_no_or_all_yes(value, blanks):
    X, _ = book(blanks=blanks)
    yes = np.random.default_rng(4).random(len(X)) < 0.3
    y = np.where(X.v > 0.8, value, yes).astype(float)
    term = CURVES["smooth"](missing="average")
    fitted = warned(lambda: sg.SuperGLM(family="binomial", terms=[term]).fit_reml(X, y))[0]
    assert blank_row(fitted, X) == pytest.approx(0.3, abs=0.03)


@pytest.mark.parametrize("blanks", [0.0, 0.1])
def test_a_blank_row_reads_it_when_cross_validation_chooses_the_smoothing(blanks):
    X, y = book(blanks=blanks, n=900)
    fitted = warned(lambda: model(CURVES["smooth"](missing="average")).fit_ncv(X, y))[0]
    assert blank_row(fitted, X) == pytest.approx(1.0, abs=0.12)


def test_blank_rows_without_a_claim_that_asked_for_a_level_read_it_too():
    X, y = book(blanks=0.1)
    y[X.v.isna()] = 0.0
    fitted = warned(lambda: model(CURVES["smooth"](missing="level")).fit_reml(X, y))[0]
    assert blank_row(fitted, X) > 0.7


def test_a_silenced_warning_leaves_the_average_as_it_is():
    """Pin that ``separation="ignore"`` silences warnings without changing the blank-row average."""
    X, y = book(blanks=0.0)
    told = warned(lambda: model(CURVES["smooth"](missing="average")).fit_reml(X, y))[0]
    quiet = model(CURVES["smooth"](missing="average"), separation="ignore").fit_reml(X, y)
    assert blank_row(quiet, X) == blank_row(told, X) == pytest.approx(1.0, abs=0.08)
    assert not getattr(quiet._specs["v"], "_separated_curves", ())


def test_a_table_with_one_row_for_each_age_reads_it():
    """Pin claimless-stretch exclusion on an aggregated rate table with prior exposure weights.

    Uses 60 ages of 200 policies each, with zero claims on the last 12 ages and one blank row.
    """
    age, policies = np.append(np.arange(18.0, 78.0), np.nan), np.append(np.full(60, 200.0), 400.0)
    claims = np.append(
        np.random.default_rng(1).poisson(np.where(np.arange(60) < 48, 20.0, 0.0)), 40
    )
    X, term = pd.DataFrame({"v": age}), sg.s("v", kind="ps", k=10, missing="average")
    fitted = warned(lambda: model(term).fit_reml(X, claims / policies, sample_weight=policies))[0]
    assert blank_row(fitted, X) == pytest.approx(0.1, abs=0.008)


def test_a_term_whose_level_another_holds_reads_it_on_a_row_blank_there_alone():
    X, y = book(blanks=0.1)
    X["w"] = np.where(X.v.isna(), np.nan, np.random.default_rng(3).random(len(X)))
    terms = sg.s("w", k=6, missing="level"), CURVES["smooth"](missing="level")
    fitted = warned(lambda: model(*terms).fit_reml(X, y))[0]
    assert fitted._specs["v"]._blank.held_by == "w"
    note = " ".join(str(fitted.summary()).replace("║", " ").split())
    assert f"without {fitted._specs['v']._blank.left_out} rows" in note
    assert fitted.predict(pd.DataFrame({"v": [np.nan], "w": [0.5]}))[0] == pytest.approx(
        1.0, abs=0.08
    )


@pytest.mark.parametrize("blanks", [0.0, 0.1])
def test_a_blank_row_reads_it_at_the_end_of_a_path(blanks):
    X, y = book(blanks=blanks)
    built = sg.SuperGLM(
        family="poisson", terms=[CURVES["smooth"](missing="average")], selection_penalty=0.01
    )
    warned(lambda: built.fit_path(X, y, n_lambda=4))
    assert blank_row(built, X) == pytest.approx(1.0, abs=0.08)


@pytest.mark.parametrize("kind", ["smooth", "line"])
def test_an_end_that_a_cap_holds_leaves_the_average_too(kind):
    """Pin that a claimless end leaves the blank-row average even when held by a relativity cap.

    The relativity cap holds the claimless end at 0.5, yet its rows still convey no rate evidence.
    """
    X, y = book(kind, blanks=0.0)
    term = CURVES[kind](missing="average", constraint=C.fit.cap(0.5, 2.0))
    fitted = warned(lambda: model(term).fit_reml(X, y))[0]
    ((low, _),) = fitted._specs["v"]._blank.claimless
    assert low == pytest.approx(0.8, abs=0.01)
    others = np.log(fitted.predict(X[X.v < low])).mean()
    assert np.log(blank_row(fitted, X)) == pytest.approx(others, abs=1e-9)


def test_the_note_counts_the_rows_left_out():
    X, y = book(blanks=0.1)
    fitted = warned(lambda: model(CURVES["smooth"](missing="average")).fit_reml(X, y))[0]
    out = fitted._specs["v"]._blank.left_out
    assert out == pytest.approx(np.count_nonzero(X.v >= 0.8), abs=20)
    note = " ".join(str(fitted.summary()).replace("║", " ").split())
    assert f"without {out} rows" in note


@pytest.mark.parametrize(
    "direction, rates",
    [("increasing", [0.3, 0.3, 0.3, 0.3, 1.0]), ("decreasing", [0.9, 0.75, 0.25, 0.1, 1.0])],
)
def test_a_blank_row_reads_the_zero_probability_off_an_end_of_zeros(direction, rates):
    """Pin that a hurdle ``zero`` curve excludes an all-zero end under either monotone shape rule.

    All-zero rows drive the ``zero`` probability towards 1, and they leave the blank-row average
    whether the monotone rule holds the end or allows it to rise.
    """
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"v": np.repeat(np.arange(5.0), 500)})
    y = np.where(rng.random(2500) < np.repeat(rates, 500), 0.0, rng.poisson(2.0, 2500) + 1.0)
    line = sg.Piecewise([1.0, 2.0, 3.0], missing="average", constraint=getattr(C.fit, direction))
    family = sg.Hurdle(sg.PoissonLS(), parametrisation="base")
    terms = family.mean(), family.zero(sg.term("v", line))
    fitted = warned(lambda: sg.SuperLSS(family, *terms).fit(X, y))[0]
    zero = fitted.predict_parameters(pd.DataFrame({"v": [0.0, 1.0, 2.0, 3.0, np.nan]}))
    zero = zero.iloc[:, -1].to_numpy()
    odds = np.log(zero / (1.0 - zero))
    assert odds[4] == pytest.approx(odds[:4].mean(), abs=1e-6)


@pytest.mark.parametrize("engine", ["glm", "lss"])
@pytest.mark.parametrize("kind", ["break", "jump"])
def test_a_search_for_a_change_point_leaves_out_the_rows_a_direct_fit_does(kind, engine):
    """Pin that change-point search deviances match direct fits at the same fixed placement.

    Without excluding claimless stretches inside candidate evaluation, search and direct-fit
    deviances disagree on blank rows.
    """
    X = pd.DataFrame({"v": np.random.default_rng(42).integers(1, 101, 3000).astype(float)})
    X.loc[::10, "v"] = np.nan
    y = np.random.default_rng(43).poisson(np.where(X.v > 80, 0.0, 1.0)).astype(float)

    def fit(at):
        term = sg.s("v", kind="ps", k=8, missing="average").jump(at=at)
        if kind == "break":
            term = sg.term("v", sg.Piecewise([at], base=1.0, missing="average"))
        if engine == "glm":
            return warned(lambda: model(term, tol=1e-10).fit(X, y))[0]
        return warned(lambda: sg.SuperLSS(sg.PoissonLS(), mean=[term]).fit(X, y, lambdas=0.1))[0]

    point = sg.change_point(within=(65.0, 90.0))
    place = 80.0 if kind == "break" else 81.0
    found, typed = fit(point).change_point(point), fit(place)
    deviance = typed.result.deviance if engine == "glm" else -2.0 * typed.result_.log_likelihood
    searched = found.deviance[found.candidates.index(place)]
    assert searched == pytest.approx(deviance, abs=1e-3)
    assert blank_row(typed, X) == pytest.approx(1.0, abs=0.08)


def test_a_refit_on_claims_everywhere_reads_every_row():
    """Pin that refitting on data with claims everywhere clears previously recorded stretches."""
    X, y = book(blanks=0.1)
    fitted = warned(lambda: model(CURVES["smooth"](missing="average")).fit_reml(X, y))[0]
    assert fitted._specs["v"]._blank.left_out
    y = np.random.default_rng(6).poisson(1.0, len(X)).astype(float)
    warned(lambda: fitted.fit_reml(X, y))
    assert fitted._specs["v"]._blank.left_out == 0


def stretches(x, cover, *informative, **how):
    from superglm.features.missing import claimless_stretches

    return claimless_stretches(x, cover, informative, **how)


@pytest.mark.parametrize("low", [18000, 9000], ids=["end", "middle"])
@pytest.mark.parametrize(
    "every, rate, leaves",
    [(100, 0, True), (1500, 0, False), (100, 1 / 7, False)],
    ids=["enough claims beside it", "too few claims beside it", "a seventh of the claims"],
)
def test_a_run_leaves_where_chance_does_not_explain_it(low, every, rate, leaves):
    """Pin stretch exclusion on end and middle runs across sufficient, sparse, and partial rates.

    Uses 20,000 rows with a claim every ``every``-th row and 2,000 rows at ``rate`` times that.
    """
    x = np.arange(20000.0)
    inside = (x >= low) & (x < low + 2000)
    claims = np.where(inside, rate > 0 and x % round(every / (rate or 1)) == 0, x % every == 0)
    found = stretches(x[::-1], np.ones(20000), x >= 0.0, claims[::-1])
    assert len(found) == leaves
    for start, end in found:
        assert low - every < start <= low
        assert low + 1999 <= end < low + 2000 + every


def test_short_cover_explains_a_run():
    """Pin that low exposure cover explains a claimless run that full exposure would exclude.

    Compares 600 claimless rows carrying one month of cover each against one full year each.
    """
    x, year = np.arange(6000.0), np.arange(6000) < 5400
    claims = year & (x % 50 == 0)
    assert stretches(x, np.ones(6000), claims) == ((5351.0, 5999.0),)
    assert stretches(x, np.where(year, 1.0, 1.0 / 12.0), claims) == ()


def test_a_weight_is_evidence_where_it_counts_rows():
    """Pin that weights scale informative counts only when representing replicated rows.

    Compares uniform weight 50 under row-unit counts against 50 replicated copies per row.
    """
    x, weight = np.arange(400.0), np.full(400, 50.0)
    claims, copy = (x % 60 == 0) & (x < 300), np.repeat(np.arange(400), 50)
    assert stretches(x, weight, claims) == stretches(x, np.ones(400), claims) == ()
    written_out = stretches(x[copy], np.ones(20000), claims[copy])
    assert stretches(x, weight, claims * weight) == written_out != ()


def test_the_order_of_the_rows_decides_nothing():
    """Pin that ``claimless_stretches`` is invariant to row order at an exact ``BESIDE`` tie.

    Uses weights whose float64 sums round differently across permutations where ``near = 2 * run``.
    """
    x, cover = np.repeat([0.0, 1.0, 2.0], [2000, 200, 100]), np.tile([0.1, 0.9], 1150)
    claims = np.arange(2300) % np.where(x == 0, 500, 10) == 0
    orders = [np.random.default_rng(seed).permutation(2300) for seed in range(20)]
    found = {stretches(x[at], cover[at], claims[at] & (x[at] < 2)) for at in orders}
    assert found == {((2.0, 2.0),)}


def test_cover_that_is_lost_in_the_sum_says_nothing():
    x = np.arange(400.0)
    with np.errstate(all="raise"):
        assert stretches(x, np.where(x < 300, 1.0, 1e-17), (x % 2 == 0) & (x < 300)) == ()


@pytest.mark.parametrize("cut", [0, 5, 11])
@pytest.mark.parametrize("none, leaves", [([0], []), ([11, 0, 1], [11, 0, 1])])
def test_a_closed_curve_has_no_ends(none, leaves, cut):
    """Pin that closed-curve stretch exclusion is invariant to where the circle is joined.

    A single claimless month beside two single-claim months stays regardless of the join,
    whereas a three-month claimless winter leaves even when the join cuts through it.
    """
    month, claims = np.repeat(np.arange(12), 100), np.full(12, 20)
    claims[[10, 11] if none == [0] else []], claims[none] = 1, 0
    says = np.arange(1200) % 100 < claims[month]
    x = (month - cut) % 12 + 1.0
    found = stretches(x, np.ones(1200), says, period=12.0)
    from superglm.features.missing import off_stretches

    np.testing.assert_array_equal(off_stretches(x, found), ~np.isin(month, leaves))


def test_rows_off_many_stretches_are_those_on_none():
    from superglm.features.missing import off_stretches

    rng = np.random.default_rng(0)
    low = rng.random(60)
    many, x = list(zip(low, low + 0.02 * rng.random(60))), np.append(rng.random(3000), np.nan)
    on = np.any([(x >= a) & (x <= b) for a, b in many], axis=0)
    np.testing.assert_array_equal(off_stretches(x, many), ~on)
    assert off_stretches(x, ()).all()


@pytest.mark.parametrize("kind", ["smooth", "line"])
def test_values_beyond_a_clipped_end_are_read_at_it(kind):
    """Pin that values beyond a clipped curve end count at that boundary before stretch checks.

    Rows at 9 and 10 have no claims, but clipping maps them to 8 where claims occur.
    """
    x = np.r_[np.repeat(np.arange(11.0), 200), np.full(500, np.nan)]
    y = np.where(x == 7, np.arange(len(x)) % 5 == 0, x <= 8).astype(float)
    point = sg.change_point(within=(4.0, 7.0))

    def fit(values):
        term = sg.s("v", kind="ps", k=6, boundary=(0.0, 8.0), missing="average").jump(at=point)
        if kind == "line":
            term = sg.term("v", sg.Piecewise([point], base=0.0, upper=8.0, missing="average"))
        return warned(lambda: model(term, tol=1e-10).fit(pd.DataFrame({"v": values}), y))[0]

    raw, clipped = fit(x), fit(np.minimum(x, 8.0))
    assert raw._specs["v"]._blank.left_out == 0
    found, wanted = (m.change_point(point) for m in (raw, clipped))
    np.testing.assert_allclose(found.deviance, wanted.deviance, rtol=1e-9)
    at = pd.DataFrame({"v": [0.0, 7.0, 8.0, np.nan]})
    np.testing.assert_allclose(raw.predict(at), clipped.predict(at), rtol=1e-6)


def test_a_row_without_weight_says_nothing_of_exposure():
    X, y = book(blanks=0.0)
    weight, offset = np.ones(len(X)), np.zeros(len(X))
    weight[0], offset[0] = 0.0, 600.0
    rows = dict(sample_weight=weight, offset=offset)
    fitted = warned(lambda: model(CURVES["smooth"](missing="average")).fit_reml(X, y, **rows))[0]
    assert blank_row(fitted, X) == pytest.approx(1.0, abs=0.08)


def test_an_offset_that_is_no_exposure_leaves_every_row_in():
    """Pin that a varying non-log offset disables claimless-stretch exclusion.

    Known log-odds of -15 at 4 explain the absence of positive responses there.
    """
    v = np.repeat(np.arange(5.0), 3000)
    offset, odds = np.where(v == 4, -15.0, 0.0), 2.0 ** (v - 2)
    chance = odds / (1.0 + odds)
    y = np.where(v == 4, 0.0, np.arange(15000) % 3000 < 3000 * chance).astype(float)
    term = sg.term("v", sg.Polynomial(1, missing="average"))
    fitted = sg.SuperGLM(family="binomial", terms=[term], selection_penalty=0.0)
    fitted.fit(pd.DataFrame({"v": v}), y, offset=offset)
    assert fitted._specs["v"]._blank.left_out == 0


@pytest.mark.parametrize("weighted", [False, True])
def test_a_table_of_counts_reads_as_its_labels_written_out(weighted):
    """Pin that a ``MultinomialLSS`` count table matches its expanded label rows.

    Each table row contributes its class counts as informative responses, scaled by
    frequency weights when weighted.
    """
    law = sg.MultinomialLSS(("no", "yes", "other"))
    table = np.array([[80, 20, 50]] * 4 + [[100, 0, 50]])
    v, labels = np.repeat(np.arange(5.0), 150), np.repeat(np.tile(law.classes, 5), table.ravel())
    how, weight = {"weight_semantics": "frequency"}, np.full(5, 10.0 if weighted else 1.0)
    counts = pd.DataFrame(table / weight[:, None], columns=law.classes)
    line = sg.term("v", sg.Piecewise([2.0], missing="average"))

    def read(v, y, **rows):
        fitted = sg.SuperLSS(law, *law.all_odds(line), **how).fit(pd.DataFrame({"v": v}), y, **rows)
        return fitted.predict(pd.DataFrame({"v": [np.nan, 0.0, 1.0, 2.0, 3.0]})).to_numpy()

    written_out = warned(lambda: read(v, labels))[0]
    found = warned(lambda: read(np.arange(5.0), counts, sample_weight=weight))[0]
    np.testing.assert_allclose(found, written_out, rtol=1e-5)
    blank, *rest = np.log(found[:, 1] / found[:, 0])
    assert blank == pytest.approx(np.mean(rest), abs=1e-9)


def test_rows_of_another_class_say_nothing_of_a_pair():
    """Pin that third-class rows add no cover to a multinomial class-vs-reference pair.

    At 4 almost every row is ``"other"``, so zero ``"yes"`` among three ``"no"`` rows stays.
    """
    label = np.arange(2500) % 2
    label = np.where(np.arange(2500) < 2000, np.where(np.arange(2500) % 10 == 9, 2, label), 2)
    label[2000:2003] = 0
    law = sg.MultinomialLSS(("no", "yes", "other"))
    line = sg.term("v", sg.Piecewise([2.0], missing="average"))
    X = pd.DataFrame({"v": np.repeat(np.arange(5.0), 500), "known": np.arange(2500) % 2 * 0.1})

    def left_out(labels, offset=None):
        odds = law.odds("yes", line, offset=offset), law.odds("other", line)
        fitted = sg.SuperLSS(law, *odds).fit(X, np.array(law.classes)[labels])
        return [p.compiled.specs["v"]._blank.left_out for p in fitted._model.compiled_predictors]

    assert warned(lambda: left_out(label))[0] == [0, 0]
    # Forty ``"no"`` rows without ``"yes"`` exceed chance, excluding all 500 rows at 4.
    label[2000:2040] = 0
    assert warned(lambda: left_out(label))[0] == [500, 0]
    # A varying offset on one class's odds is not an exposure and disables stretch exclusion.
    assert warned(lambda: left_out(label, offset="known"))[0] == [0, 0]


def test_a_zero_probability_has_two_ends():
    """Pin that a hurdle ``zero`` predictor excludes both all-zero and all-positive stretches."""
    v = np.repeat(np.arange(5.0), 500)
    y = np.where(v <= 1, 0.0, np.where(v == 4, 1.0, np.arange(2500) % 2)) * (
        1.0 + np.arange(2500) % 3
    )
    family = sg.Hurdle(sg.PoissonLS(), parametrisation="base")
    line = sg.Piecewise([1.0, 2.0, 3.0], missing="average")
    terms = family.mean(), family.zero(sg.term("v", line))
    fitted = warned(lambda: sg.SuperLSS(family, *terms).fit(pd.DataFrame({"v": v}), y))[0]
    blank = fitted.predict_parameters(pd.DataFrame({"v": [np.nan]})).iloc[0, -1]
    assert blank == pytest.approx(0.5, abs=1e-3)


def test_a_special_level_may_be_all_that_stays():
    """Pin that blank rows read a remaining special level when all ordered curve levels leave."""
    label = np.random.default_rng(5).choice([*LEVELS, "other"], 3000)
    y = np.random.default_rng(6).poisson(np.where(label == "other", 2.0, 0.0)).astype(float)
    X = pd.DataFrame({"v": pd.Series(label, dtype=object)})
    term = sg.OrderedCategorical(order=LEVELS, specials=["other"], missing="average")
    fitted = warned(lambda: model(sg.term("v", term)).fit_reml(X, y))[0]
    assert blank_row(fitted, X) == pytest.approx(y[label == "other"].mean(), rel=1e-3)


def test_every_row_stays_if_every_row_would_leave():
    """Pin that ``claimless_stretches`` returns ``()`` when excluding runs would drop every row.

    Uses a binary response that is all 0 below 200 and all 1 from 200 onwards.
    """
    x = np.arange(400.0)
    assert stretches(x, np.ones(400), x < 200) == ((200.0, 399.0),)
    assert stretches(x, np.ones(400), x < 200, x >= 200) == ()


def test_a_special_level_of_an_ordered_term_keeps_its_own_share():
    """Pin that ordered special levels stay outside curve stretches and keep their own share."""
    X, y = book("ordered", blanks=0.0)
    other = np.random.default_rng(5).random(len(X)) < 0.2
    X["v"], y = X.v.mask(other, "other"), np.where(other, 1.0 * (np.arange(len(X)) % 2), y)
    term = sg.OrderedCategorical(order=LEVELS, specials=["other"], missing="average")
    fitted = warned(lambda: model(sg.term("v", term)).fit_reml(X, y))[0]
    rows = X.v != "e"
    others = np.log(fitted.predict(X[rows])).mean()
    assert np.log(blank_row(fitted, X)) == pytest.approx(others, abs=1e-9)
