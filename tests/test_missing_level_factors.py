"""Tests for blank values (``missing=``) on categorical and ordered terms.

References: a categorical twin with blanks replaced by a distinct label, and explicit indicator
columns holding level shares for ``missing="average"``.
"""

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional import NegativeBinomialLS
from superglm.distributional._score import _group_limits
from superglm.features.missing import coded_support
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix, SupportCompressedSSPGroupMatrix
from superglm.model.separated_levels import separated_columns
from superglm.model.telemetry_ops import edf_by_term
from superglm.reml.identified import laplace_excluded_coefficients
from superglm.solvers.mode_score import column_spreads, column_sums

from .test_missing_level import EITHER, OPTION, in_turn, model, warned

LEVEL = "(missing)"
REGIONS = {
    "text": ["A", "B", "C", "D"],
    "number": [1.0, 2.0, 3.0, 7.0],
}


def book(n=1500, seed=4, labels="text", blank=0.15):
    """Build a Poisson dataset with a 4-level ``region`` (``blank`` share blank), ``age``, and
    row weights."""
    rng = np.random.default_rng(seed)
    at, gap = rng.choice(4, n, p=[0.3, 0.4, 0.2, 0.1]), rng.random(n) < blank
    region = np.array(REGIONS[labels], dtype=object)[at]
    age, weight = rng.integers(18, 81, n).astype(float), rng.uniform(0.2, 1.0, n)
    effect = np.where(gap, 0.6, np.array([0.3, 0.0, -0.4, 0.5])[at])
    y = rng.poisson(weight * np.exp(effect + 0.01 * age - 0.5)).astype(float)
    region[gap] = np.nan
    X = pd.DataFrame({"region": region, "age": age})
    return X, y, {"sample_weight": weight}


def typed(X, text="z"):
    """Return ``X`` with blank ``region`` entries replaced by ``text`` as their own level."""
    return X.assign(region=X.region.astype(object).where(X.region.notna(), text))


def shares(X, weight):
    """Return each non-blank ``region`` level's share of total ``sample_weight``."""
    total = pd.Series(weight).groupby(X.region.to_numpy()).sum()
    return total / total.sum()


@in_turn("labels, discrete", REGIONS, EITHER)
def test_a_factors_level_is_a_text_typed_into_the_blanks(labels, discrete):
    X, y, rows = book(labels=labels)
    text = "z" if labels == "text" else 99.0
    age = sg.s("age", k=8)
    fitted = model(sg.cat("region", missing="level"), age, discrete=discrete).fit_reml(X, y, **rows)
    twin = model(sg.cat("region"), age, discrete=discrete).fit_reml(typed(X, text), y, **rows)
    np.testing.assert_allclose(fitted.predict(X), twin.predict(typed(X, text)), rtol=1e-10)
    np.testing.assert_allclose(fitted.result.beta, twin.result.beta, atol=1e-9)
    assert fitted._specs["region"]._levels == [*REGIONS[labels], LEVEL]


def test_every_blank_of_a_factor_is_one_level():
    X, y, rows = book()
    twin = model(sg.cat("region", missing="level")).fit(X, y, **rows).predict(X)
    texts = [X.region.where(X.region.notna(), empty) for empty in (None, pd.NA, LEVEL)]
    for region in (*texts, X.region.astype("category"), X.region.astype("string")):
        frame = X.assign(region=region)
        fitted = model(sg.cat("region", missing="level")).fit(frame, y, **rows)
        np.testing.assert_array_equal(fitted.predict(frame), twin)
        np.testing.assert_array_equal(fitted.predict(X), twin)


@in_turn("base, weighted", ["most_exposed", "first", LEVEL], EITHER)
def test_blank_rows_are_the_base_only_where_that_is_typed(base, weighted):
    X, y, rows = book(blank=0.7)
    rows = rows if weighted else {}
    fitted = model(sg.cat("region", base=base, missing="level")).fit(X, y, **rows)
    twin = model(sg.cat("region")).fit(typed(X), y, **rows)
    assert (fitted._specs["region"]._base_level == LEVEL) == (base == LEVEL)
    np.testing.assert_allclose(fitted.predict(X), twin.predict(typed(X)), rtol=1e-9)


@pytest.mark.parametrize(("discrete", "cap"), [(False, None), (True, None), (False, (0.8, 1.2))])
def test_the_average_is_that_of_the_levels_columns(discrete, cap):
    """Under ``missing="average"``, a factor matches explicit columns carrying non-blank level shares.

    Predictions and ``aic_df`` agree with the manual twin, and blank-row predictions match fitted
    values with or without a relativity cap.
    """
    X, y, rows = book()
    part = shares(X, rows["sample_weight"])
    columns = {level: np.where(X.region.isna(), part[level], X.region == level) for level in "ACD"}
    hand, age = X.assign(**columns), sg.s("age", k=8)
    rule = cap and sg.Constraint.fit.cap(*cap)
    term = sg.cat("region", missing="average", constraint=rule)
    fitted = model(term, age, discrete=discrete).fit_reml(X, y, **rows)
    blank = X.region.isna().to_numpy()
    if cap is None:
        twin = model(*"ACD", age, discrete=discrete).fit_reml(hand, y, **rows)
        np.testing.assert_allclose(fitted.predict(X), twin.predict(hand), rtol=1e-9)
        counted = [m.metrics(at, y, **rows).aic_df for m, at in ((fitted, X), (twin, hand))]
        assert counted[0] == pytest.approx(counted[1], abs=1e-7)
    solved = fitted._solver_result
    eta = fitted._dm.matvec(solved.beta) + solved.intercept
    np.testing.assert_allclose(np.log(fitted.predict(X))[blank], eta[blank], atol=1e-12)


@in_turn("engine, discrete", ["glm", "lss"], EITHER)
def test_no_pass_over_the_rows_for_each_level_of_a_factor_at_its_average(
    engine, discrete, monkeypatch
):
    X, y, _ = book()
    model_of = np.random.default_rng(5).integers(10, 30, len(X)).astype(str)
    X["model"] = np.where(X.region.isna(), None, model_of)
    one_column = []
    for held in (DesignMatrix, SupportCompressedSSPGroupMatrix):

        def counted(self, v, product=held.matvec):
            one_column.append(np.count_nonzero(v) == 1)
            return product(self, v)

        monkeypatch.setattr(held, "matvec", counted)
    terms, family = (sg.cat("model", missing="average"), sg.s("age", k=8)), NegativeBinomialLS()
    if engine == "glm":
        model(*terms, discrete=discrete).fit_reml(X, y)
    else:
        sg.SuperLSS(family, family.mean(*terms), family.theta(), discrete=discrete).fit_reml(X, y)
    assert not any(one_column)


def test_the_sums_over_a_blocks_distinct_rows_are_those_over_its_rows():
    """Distinct-row reductions for an averaged factor match the dense matrix across zero and tiny weights.

    Otherwise ``column_sums``, ``column_spreads``, ``_group_limits``, or weak-identification checks
    would disagree with the dense design.
    """
    rng = np.random.default_rng(3)
    codes, blank = rng.integers(-1, 4, 500), rng.random(500) < 0.2
    weight = np.where(codes == 1, 0.0, np.where(codes == 2, 1e-20, rng.uniform(0.2, 1.0, 500)))
    support, at = coded_support(codes, blank, np.array([0.4, 0.0, 0.0, 0.5]))
    held = SupportCompressedSSPGroupMatrix(support, np.eye(4), at)
    columns, live, sizes, found = np.arange(4), weight > 0, rng.random((2, 500)), []
    for matrix in (held, DenseGroupMatrix(held.toarray())):
        dm, centre = DesignMatrix([matrix], 500, 4), matrix.rmatvec(weight) / weight.sum()
        found.append(
            (
                column_sums(dm, columns, centre, (*sizes, weight), live),
                *column_spreads(dm, columns, live),
                *_group_limits(matrix, None, None, True),
                laplace_excluded_coefficients(dm, weight, None),
            )
        )
    for distinct, dense in zip(*found, strict=True):
        np.testing.assert_allclose(distinct, dense, rtol=1e-12)
    assert list(found[0][-1]) == [2]


@pytest.mark.parametrize("missing", ["level", "average"])
def test_a_blank_that_no_training_row_had_reads_the_average_of_the_levels(missing):
    X, y, rows = book(blank=0.0)
    fitted = model(sg.cat("region", missing=missing), sg.s("age", k=8)).fit_reml(X, y, **rows)
    one = X.assign(age=40.0)
    mean = np.average(np.log(fitted.predict(one)), weights=rows["sample_weight"])
    price, said, _ = warned(lambda: fitted.predict(one[:2].assign(region=None)))
    np.testing.assert_allclose(np.log(price), mean, atol=1e-12)
    assert ["'region' (2 rows)" in text for text in said] == [True] * (missing == "level")
    part = fitted.relativities()["region"].set_index("level").log_relativity
    assert part[LEVEL] == pytest.approx(
        np.log(price[0] / fitted.predict(one[X.region == "B"])[0]), abs=1e-12
    )


@pytest.mark.parametrize(
    ("separation", "cap", "counted"),
    [("warn", None, "ABC"), ("ignore", None, "ABC"), ("warn", (0.2, 5.0), "ABCD")],
    ids=["warn", "ignore", "held by a cap"],
)
def test_a_level_without_a_claim_is_left_out_of_the_average(separation, cap, counted):
    """A separated level with zero response is excluded from the blank average unless capped.

    Otherwise a diverging level would drag blank-row predictions sharply downwards; under a
    relativity cap it remains in the average like any other level.
    """
    X, y, rows = book()
    y = np.where(X.region == "D", 0.0, y)
    rule = {} if cap is None else {"constraint": sg.Constraint.fit.cap(*cap)}
    term = sg.cat("region", missing="average", base="A", **rule)
    fitted = warned(lambda: model(term, separation=separation).fit(X, y, **rows))[0]
    kept = X.region.isin(list(counted)).to_numpy()
    log_price = pd.Series(np.log(fitted.predict(X[kept])))
    mean = np.average(log_price, weights=rows["sample_weight"][kept])
    assert np.log(fitted.predict(X[X.region.isna()])[0]) == pytest.approx(mean, abs=1e-12)


def blank_beside(fitted, X, parameter, levels):
    """Return a blank region's ``parameter`` on its link, and the mean over rows of ``levels``."""
    link = warned(lambda: fitted.predict_link(X))[0][parameter].to_numpy()
    return link[X.region.isna()][0], link[X.region.isin(list(levels))].mean()


@pytest.mark.parametrize("bounds, counted", [((0.5, None), "ABC"), ((None, 2.0), "ABCD")])
@pytest.mark.parametrize("parameter", ["dispersion", "zero", "mean"])
def test_only_a_ceiling_holds_a_level_that_runs_up_in_a_blanks_average(parameter, bounds, counted):
    """Only an upper cap bound keeps an upward-separating level in the blank-row average.

    All-zero responses drive Tweedie dispersion and a hurdle zero predictor upward, and
    right-censored rows drive a Gamma mean upward; without an upper bound, including that
    level biases the blank-row average.
    """
    X, _, _ = book()
    gone, rng = (X.region == "D").to_numpy(), np.random.default_rng(3)
    y = rng.gamma(2.0, 0.5, len(X))
    term = sg.cat("region", base="A", missing="average", constraint=sg.Constraint.fit.cap(*bounds))
    if parameter == "mean":
        lss, more = sg.SuperLSS(sg.GammaLS(), mean=[term]), {"censored": gone}
    else:
        family = sg.TweedieLSS() if parameter == "dispersion" else sg.Hurdle(sg.GammaLS())
        lss, more = sg.SuperLSS(family, **{parameter: [term]}), {}
        y = np.where(gone | (rng.random(len(X)) < 0.4), 0.0, y)
    fitted = warned(lambda: lss.fit(X, y, **more))[0]
    blank, others = blank_beside(fitted, X, parameter, counted)
    assert blank == pytest.approx(others, abs=1e-9)


@pytest.mark.parametrize("bounds, counted", [((None, 0.6), "ABC"), ((-0.6, None), "ABCD")])
def test_only_a_floor_holds_a_level_of_zeros_on_the_cloglog_link(bounds, counted):
    """A lower cap bound keeps an all-zero level in the blank-row average on the cloglog link.

    ``log(-log(P(0)))`` falls as zeros become more likely; reading it like the logit link keeps the
    level under an upper bound that does not stop it, and drops it under the bound that does.
    """
    X, _, _ = book()
    rng, family = np.random.default_rng(3), sg.Hurdle(sg.PoissonLS())
    y = np.where(
        (X.region == "D") | (rng.random(len(X)) < 0.4), 0.0, 1.0 + rng.poisson(1.0, len(X))
    )
    term = sg.cat("region", base="A", missing="average", constraint=sg.Constraint.fit.cap(*bounds))
    fitted = warned(
        lambda: sg.SuperLSS(family, family.mean(), family.zero(term, link="cloglog")).fit(X, y)
    )[0]
    blank, others = blank_beside(fitted, X, "zero", counted)
    assert blank == pytest.approx(others, abs=1e-9)


@pytest.mark.parametrize("link, away", [("logit", (None, 0.6)), ("cloglog", (-0.6, None))])
def test_a_level_without_a_zero_leaves_a_blanks_average_unless_a_cap_holds_it(link, away):
    """Pin that a never-zero level leaves a hurdle zero-part blank average unless bounded by a cap.

    A relativity cap keeps the level only when it bounds the diverging side (lower on logit,
    upper on cloglog); without this, an arbitrary solver-stop value enters the blank-row average.
    """
    X, _, _ = book()
    rng, family = np.random.default_rng(3), sg.Hurdle(sg.PoissonLS())
    zero = (X.region != "D") & (rng.random(len(X)) < 0.4)
    y = np.where(zero, 0.0, 1.0 + rng.poisson(1.0, len(X)))
    for bounds, counted in ((None, "ABC"), (away, "ABC"), ((-0.6, 0.6), "ABCD")):
        if link == "logit" and bounds is not None:
            bounds = [None if end is None else np.exp(end) for end in bounds]
        cap = None if bounds is None else sg.Constraint.fit.cap(*bounds)
        term = sg.cat("region", base="A", missing="average", constraint=cap)
        model = sg.SuperLSS(family, family.mean(), family.zero(term, link=link))
        blank, others = blank_beside(warned(lambda: model.fit(X, y))[0], X, "zero", counted)
        assert blank == pytest.approx(others, abs=1e-9)


@pytest.mark.pins_behaviour
def test_a_level_without_a_zero_stays_where_the_mean_counts_the_zeros():
    """Pin that default-form ``ZIP()`` keeps a never-zero level in the blank-row average.

    Because ``mean`` counts the zeros, positive counts identify ``extra_zero`` as
    ``1 - mean / (mean_y - 1)``; without this, a finite level would be wrongly dropped.
    """
    X = pd.DataFrame({"region": ["A"] * 100 + ["B"] * 12 + [None]})
    y = np.array([0, 0, 0, 1, 3] * 20 + [2, 3] * 6, float)
    term = sg.cat("region", base="A", missing="average")
    fitted = sg.SuperLSS(sg.ZIP(), extra_zero=[term]).fit(X[:-1], y)
    chance = fitted.predict_parameters(X[100:101]).iloc[0]
    assert chance["extra_zero"] == pytest.approx(1 - chance["mean"] / 1.5, rel=1e-6)
    blank, every = blank_beside(fitted, X, "extra_zero", "AB")
    assert blank == pytest.approx(every, abs=1e-9)


@pytest.mark.parametrize("base", ["A", "D"])
def test_a_level_without_a_claim_is_held_in_a_search_beside_an_average_too(base):
    """Under ``fit_reml``, a zero-response level beside ``missing="average"`` receives a level hold.

    It contributes the same effective degrees of freedom as in a complete dataset without blanks.
    """
    X, y, rows = book()
    quiet, seen = (X.region == "D").to_numpy(), X.region.notna().to_numpy()
    y, weight = np.where(quiet, 0.0, y), rows["sample_weight"]

    def search(kept, base, missing):
        terms = sg.cat("region", missing=missing, base=base), sg.s("age", k=8)
        fit = model(*terms).fit_reml
        return warned(lambda: fit(X[kept], y[kept], sample_weight=weight[kept]))[0]

    def added(kept, missing):
        rest = kept & ~quiet
        whole, without = search(kept, base, missing), search(rest, "A", missing)
        np.testing.assert_allclose(whole.predict(X[rest]), without.predict(X[rest]), rtol=1e-3)
        return whole.result.effective_df - without.result.effective_df

    everyone = np.full(len(X), True)
    assert added(everyone, "average") == pytest.approx(added(seen, "error"), abs=1e-3)


@in_turn("base, discrete", "AD", EITHER)
def test_a_level_held_in_a_search_beside_an_average_counts_as_in_a_fit(base, discrete):
    """A level hold beside an averaged factor matches ``fit`` at the same smoothing parameters in EDF.

    Even when ``zone`` marks the same zero-response rows, total and per-term EDF are counted once.
    """
    X, y, rows = book()
    quiet = (X.region == "D").to_numpy()
    X["zone"] = np.where(quiet, "coast", np.where(X.age % 2, "north", "south"))
    y = np.where(quiet, 0.0, y)
    terms = sg.cat("zone"), sg.cat("region", missing="average", base=base), sg.s("age", k=8)
    held = warned(lambda: model(*terms, discrete=discrete).fit_reml(X, y, **rows))[0]
    options = {"discrete": discrete, "spline_penalty": held.reml_diagnostics()["lambdas"]}
    free = warned(lambda: model(*terms, **options).fit(X, y, **rows))[0]
    assert held.result.held_level_columns and not free.result.held_level_columns
    assert held.result.effective_df == pytest.approx(free.result.effective_df, abs=1e-6)
    own, unheld = (edf_by_term(fitted)["by_feature"] for fitted in (held, free))
    assert own == pytest.approx(unheld, abs=1e-6)


@pytest.mark.parametrize("base", ["A", "D"])
@pytest.mark.parametrize("quiet", ["a level", "a level, crossed", "a cell"])
def test_a_search_that_ignores_rows_without_a_claim_ignores_them_beside_an_average(quiet, base):
    """Detect genuinely separated levels and cells quietly under ``separation="ignore"`` beside an averaged factor.

    Averaged blank rows neither hide truly separated columns nor trigger warnings on ``region``;
    where a base-level cell shares only ``area``'s column and averaged blank rows in that area
    carry responses, no column is separated.
    """
    X, y, rows = book()
    X["area"] = np.where(np.arange(len(X)) % 3, "east", "west")
    region, area = sg.cat("region", missing="average", base=base), sg.cat("area")
    crossed = [] if quiet == "a level" else [sg.interaction(area, region)]
    y = np.where((X.region == "D") & ((X.area == "west") | (quiet != "a cell")), 0.0, y)
    fit = model(region, area, sg.s("age", k=8), *crossed, separation="ignore").fit_reml
    fitted, said, _ = warned(lambda: fit(X, y, **rows))
    assert not [text for text in said if "region" in text]
    found = separated_columns(fitted, y, rows["sample_weight"])
    assert bool(found) == ((quiet, base) != ("a cell", "D"))


# -- groupings, declared levels, bindings ------------------------------------------------


def test_a_grouping_puts_blanks_in_a_group_or_texts_with_the_blanks():
    """Groupings can merge ``(missing)`` into a group or fold placeholder texts into ``(missing)``.

    Otherwise users cannot combine rare levels with blanks or treat texts such as ``"N/A"`` as blank.
    """
    X, y, rows = book()
    groups = {"Other": ["D", LEVEL]}
    grouping = sg.collapse_levels(X.region, groups=groups)
    fitted = model(sg.cat("region", grouping=grouping, missing="level")).fit(X, y, **rows)
    twin = model(sg.cat("region")).fit(typed(X, "D"), y, **rows)
    np.testing.assert_allclose(fitted.predict(X), twin.predict(typed(X, "D")), rtol=1e-10)

    gap, texts = np.flatnonzero(X.region.isna()), [None, np.nan, "", " ", "N/A"]
    many = X.copy()
    many.loc[gap, "region"] = pd.Series([texts[i % 5] for i in range(len(gap))], index=gap)
    grouping = sg.collapse_levels(many.region, groups={LEVEL: ["", " ", "N/A"]})
    fitted = model(sg.cat("region", grouping=grouping, missing="level")).fit(many, y, **rows)
    twin = model(sg.cat("region")).fit(typed(X), y, **rows)
    np.testing.assert_allclose(fitted.predict(many), twin.predict(typed(X)), rtol=1e-10)
    quote = pd.DataFrame({"region": texts, "age": 40.0})
    assert len(set(fitted.predict(quote))) == 1


def test_whole_number_codes_with_blanks_are_grouped_and_quoted():
    """Integer codes with blanks give identical grouped predictions across pandas, Arrow, float, and Polars.

    Even when blanks promote integers to floats, groupings match the same codes supplied as strings.
    """
    pl = pytest.importorskip("polars")
    X, y, rows = book()
    codes = X.region.map({"A": 1.0, "B": 4.0, "C": 7.0, "D": 9.0})
    whole = [None if np.isnan(code) else int(code) for code in codes]
    frames = [X.assign(region=codes.astype(kind)) for kind in ("Int64", "int64[pyarrow]")]
    frames += [X.assign(region=codes), pl.DataFrame({"region": whole, "age": list(X.age)})]

    def prices(frame, column, quote):
        names = sg.collapse_levels(column).all_original_levels
        grouping = sg.collapse_levels(column, from_level=names[2])
        assert len(names) == 4
        fitted = model(sg.cat("region", missing="level", grouping=grouping), "age").fit(
            frame, y, **rows
        )
        return [
            *fitted.predict(frame),
            *fitted.predict(pd.DataFrame({"region": quote, "age": 40.0})),
        ]

    text = X.assign(region=[code and str(code) for code in whole])
    told = [prices(frame, frame["region"], [4, 9]) for frame in frames]
    # Grouping built from a complete integer column without blanks.
    told.append(prices(X.assign(region=codes), codes.dropna().astype(int), [4, 9]))
    twin = prices(text, text.region, ["4", "9"])
    np.testing.assert_allclose(told, [twin] * len(told), rtol=1e-12)


def test_a_range_of_levels_leaves_the_blank_out():
    X, y, rows = book()
    grouping = sg.collapse_levels(X.region, below="C")
    assert grouping.grouped_levels == ["<C", "C", "D"]
    fitted = model(sg.cat("region", grouping=grouping, missing="level")).fit(X, y, **rows)
    assert fitted._specs["region"]._levels == ["<C", "C", "D", LEVEL]


@pytest.mark.pins_behaviour
def test_a_grouping_of_an_array_still_covers_its_texts():
    """Pin that a grouping built from a raw array still covers stringified values without ``missing=``.

    Code that converts missing entries to the literal text ``"nan"`` must keep mapping them to their
    own level when the term has not opted in.
    """
    X, y, rows = book()
    grouping = sg.collapse_levels(X.region.to_numpy(), groups={"Rare": ["C", "D"]})
    text = X.assign(region=[str(value) for value in X.region])
    fitted = model(sg.cat("region", grouping=grouping)).fit(text, y, **rows)
    assert fitted._specs["region"]._levels == ["A", "B", "Rare", "nan"]


@pytest.mark.parametrize("grouped", [False, True], ids=["", "grouped"])
def test_declared_levels_need_not_name_the_blank(grouped):
    X, y, rows = book()
    grouping = sg.collapse_levels(X.region, groups={"Rare": ["C", "D"]}) if grouped else None
    options = {"grouping": grouping, "missing": "level"}
    ways = None, X.region, [*sorted(X.region.dropna().unique()), None], ["A", "B", "C", "D"]
    seen, *others = (
        model(sg.cat("region", levels=levels, **options)).fit(X, y, **rows) for levels in ways
    )
    for fitted in others:
        assert fitted._specs["region"]._levels == seen._specs["region"]._levels
        np.testing.assert_array_equal(fitted.predict(X), seen.predict(X))


def test_a_binding_places_the_blank_last():
    X, _, rows = book()
    grouping = sg.collapse_levels(X.region, groups={"Rare": ["C", "D"]})
    for options in ({"missing": "level"}, {"missing": "average", "grouping": grouping}):
        term = sg.Categorical(**options)
        binding = term.resolve_binding(X.region.to_numpy(), rows["sample_weight"])
        term.apply_level_binding(binding)
        assert term._working_universe()[-1] == LEVEL and binding.base == "B"


def test_a_policy_for_new_levels_does_not_decide_about_a_blank():
    X, y, rows = book()
    region = pd.Series([None, np.nan, pd.NA, "B"], dtype=object)
    prices = []
    for unseen in ("error", "base"):
        fitted = model(sg.cat("region", unseen=unseen, missing="level")).fit(X, y, **rows)
        price, said, _ = warned(
            lambda model=fitted: model.predict(pd.DataFrame({"region": region}))
        )
        assert said == []
        prices += [*price[:3] / price[3]]
    assert len(set(prices)) == 1 and prices[0] > 1.2


# -- ordered terms -----------------------------------------------------------------------

BANDS = ["1", "2", "3", "4", "5", "6"]
ORDERED = {
    "curve": {"order": BANDS, "basis": sg.Spline(knots=["2", "4"])},
    "closed bands": {"order": BANDS, "basis": sg.Spline(period=6, n_knots=4)},
    "free level": {"order": BANDS, "basis": sg.Spline(knots=["2", "4"]), "specials": ["6"]},
    "line": {"order": BANDS, "basis": sg.Piecewise(["3"])},
    "polynomial": {"order": BANDS, "basis": sg.Polynomial(2)},
}


def bands(n=1500, blank=0.15):
    """Build a Poisson dataset with six ordered bands in ``region`` (``blank`` share blank),
    ``age``, and row weights."""
    rng = np.random.default_rng(8)
    at, gap = rng.integers(0, 6, n), rng.random(n) < blank
    effect = np.where(gap, 0.6, np.array([0.5, 0.3, 0.0, -0.1, -0.1, 0.9])[at])
    age, weight = rng.integers(18, 81, n).astype(float), rng.uniform(0.2, 1.0, n)
    y = rng.poisson(weight * np.exp(effect + 0.01 * age - 0.5)).astype(float)
    X = pd.DataFrame({"region": np.where(gap, None, np.array(BANDS, dtype=object)[at]), "age": age})
    return X, y, {"sample_weight": weight}


def ordered(kind, **options):
    return sg.term("region", sg.OrderedCategorical(base="3", **ORDERED[kind], **options))


@in_turn("kind, discrete, fit", ORDERED, EITHER, ["fit", "fit_reml"])
def test_an_ordered_terms_level_is_the_twins_yes_or_no_column(kind, discrete, fit):
    X, y, rows = bands()
    hand, age = X.assign(region=X.region.fillna("3"), blank=X.region.isna() * 1.0), sg.s("age", k=8)
    fitted, twin = (
        getattr(model(*terms, age, discrete=discrete), fit)(frame, y, **rows)
        for terms, frame in (
            ([ordered(kind, missing="level")], X),
            ([ordered(kind), "blank"], hand),
        )
    )
    np.testing.assert_allclose(fitted.predict(X), twin.predict(hand), rtol=1e-8)
    assert fitted.result.effective_df == pytest.approx(twin.result.effective_df, abs=1e-6)


@in_turn("kind, missing", ["curve", "free level", "polynomial"], OPTION)
def test_an_ordered_terms_blank_without_a_level_reads_the_average(kind, missing):
    X, y, rows = bands(blank=0.0)
    fitted = model(ordered(kind, missing=missing), sg.s("age", k=8)).fit_reml(X, y, **rows)
    one = X.assign(age=40.0)
    weight = rows["sample_weight"] if kind == "polynomial" else None
    mean = np.average(np.log(fitted.predict(one)), weights=weight)
    price, said, _ = warned(lambda: fitted.predict(one[:2].assign(region=None)))
    np.testing.assert_allclose(np.log(price), mean, atol=1e-12)
    assert ["'region' (2 rows)" in text for text in said] == [True] * (missing == "level")
    spec = fitted._specs["region"]
    printed = spec.reconstruct(fitted.result.beta[fitted._groups[0].start : fitted._groups[-2].end])
    base = fitted.predict(one[X.region == spec._base_level])[0]
    assert printed["level_relativities"][LEVEL] == pytest.approx(price[0] / base, rel=1e-12)


@in_turn("kind, discrete", ["closed bands", "polynomial", "line"], EITHER)
def test_an_ordered_average_is_priced_as_it_was_fitted(kind, discrete):
    X, y, rows = bands()
    terms = ordered(kind, missing="average"), sg.s("age", k=8)
    fitted = model(*terms, discrete=discrete).fit_reml(X, y, **rows)
    blank, solved = X.region.isna().to_numpy(), fitted._solver_result
    eta = fitted._dm.matvec(solved.beta) + solved.intercept
    np.testing.assert_allclose(np.log(fitted.predict(X))[blank], eta[blank], atol=1e-12)
    prices = np.log(fitted.predict(X[~blank].assign(age=40.0)))
    weight = rows["sample_weight"][~blank] if kind == "polynomial" else None
    price = np.log(fitted.predict(X[blank][:1].assign(age=40.0))[0])
    assert price == pytest.approx(np.average(prices, weights=weight), abs=1e-12)


def test_a_blank_at_the_average_of_levels_that_all_lack_a_claim_has_a_price():
    """When every non-blank level has zero response, ``missing="average"`` falls back to all levels.

    Every row then predicts the overall mean response rather than failing with an empty average.
    """
    X, y, _ = book()
    y = np.where(X.region.isna(), y, 0.0)
    fitted, _, _ = warned(lambda: model(sg.cat("region", missing="average")).fit(X, y))
    np.testing.assert_allclose(fitted.predict(X), y.mean(), rtol=1e-6)


def test_a_free_level_without_a_claim_is_not_in_an_ordered_average():
    """A declared special level with zero response is excluded from an ordered term's blank average.

    Otherwise its diverging estimate would distort predictions on blank rows.
    """
    X, y, rows = bands()
    term = ordered("free level", missing="average")
    fit = model(term).fit
    fitted = warned(lambda: fit(X, np.where(X.region == "6", 0.0, y), **rows))[0]
    mean = np.log(fitted.predict(X[X.region.isin(BANDS[:5])])).mean()
    assert np.log(fitted.predict(X[X.region.isna()])[0]) == pytest.approx(mean, abs=1e-12)


def test_texts_join_an_ordered_terms_blanks():
    X, y, rows = bands()
    gap = np.flatnonzero(X.region.isna())
    many = X.copy()
    many.loc[gap[::2], "region"] = "N/A"
    grouping = sg.collapse_levels(many.region, groups={LEVEL: ["N/A"]})
    fitted = model(ordered("curve", grouping=grouping, missing="level")).fit(many, y, **rows)
    twin = model(ordered("curve", missing="level")).fit(X, y, **rows)
    np.testing.assert_allclose(fitted.predict(many), twin.predict(X), rtol=1e-10)


def test_the_option_belongs_to_the_ordered_term_not_its_basis():
    with pytest.raises(ValueError, match="basis=.*missing='level'"):
        sg.OrderedCategorical(order=BANDS, basis=sg.Spline(missing="level"))


# -- SuperLSS ----------------------------------------------------------------------------


@pytest.mark.parametrize("discrete", EITHER)
def test_a_factors_level_on_each_parameter_is_the_twins(discrete):
    X, y, _ = book()
    family = NegativeBinomialLS()

    def fitted(term, frame):
        parameters = family.mean(term, sg.s("age", k=8)), family.theta(term)
        lss = sg.SuperLSS(family, *parameters, discrete=discrete).fit_reml(frame, y)
        return lss.predict_parameters(frame)

    level = fitted(sg.cat("region", missing="level"), X)
    np.testing.assert_allclose(level, fitted(sg.cat("region"), typed(X)), rtol=1e-8)


@in_turn("intercept, discrete", EITHER, EITHER)
def test_an_average_factor_is_priced_as_it_was_fitted(intercept, discrete):
    X, y, _ = book()
    family = NegativeBinomialLS()
    mean = family.mean(sg.cat("region", missing="average"), sg.s("age", k=8), intercept=intercept)
    lss = sg.SuperLSS(family, mean, family.theta(), discrete=discrete).fit_reml(X, y)
    blank = X.region.isna().to_numpy()
    eta = lss._model.fit_state.solver_result.eta[blank, 0]
    np.testing.assert_allclose(np.log(lss.predict(X)[blank]), eta, atol=1e-11)


@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_two_factors_blank_on_each_others_rows_have_one_number_for_two_levels(engine):
    """Two factors blank on opposite halves recover the four cell means and withhold blank errors.

    Because the data do not identify each blank level separately, their standard errors are NaN
    while non-blank level errors stay finite.
    """
    rng = np.random.default_rng(5)
    fleet, kind = rng.random(1500) < 0.12, rng.integers(0, 2, 1500)
    own = np.where(fleet, np.array(["a", "b"], dtype=object)[kind], None)
    other = np.where(fleet, None, np.array(["c", "d"], dtype=object)[kind])
    X = pd.DataFrame({"own": own, "other": other})
    y = rng.negative_binomial(2.0, 2.0 / (2.0 + np.where(fleet, 0.5, 0.2) * (1.0 + 0.3 * kind)))
    terms, family = [sg.cat(name, missing="level") for name in X], NegativeBinomialLS()
    if engine == "glm":
        fitted = model(*terms).fit(X, y)
        assert fitted.result.effective_df == pytest.approx(4.0, abs=1e-8)
        found = [table.se_log_relativity for table in fitted.relativities(with_se=True).values()]
    else:
        fitted = sg.SuperLSS(family, family.mean(*terms), family.theta()).fit(X, y)
        found = [fitted.term_inference("mean", name).se for name in X]
    cells = 2 * fleet + kind
    price = np.bincount(cells, y) / np.bincount(cells)
    np.testing.assert_allclose(fitted.predict(X), price[cells], rtol=1e-6)
    for errors in map(np.asarray, found):
        assert np.isnan(errors[-1]) and np.isfinite(errors[:-1]).all()
