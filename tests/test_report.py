"""``report()`` on both model classes: its misses, ranges, answers, and the page it writes."""

import dataclasses
import functools
import html
import json
import logging
import re
import threading
import warnings
from types import SimpleNamespace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import pytest

import superglm as sg
import superglm.inference.report as built
from superglm.distributional.residuals import _MAX_REPLICATION_ROWS
from superglm.editor import EditorSession
from superglm.inference.checks import glm_residual_rows
from superglm.inference.ranges import Ranges
from superglm.inference.report import EITHER, OVER, WITHIN
from superglm.plotting.editor_style import matplotlib_context, off_screen
from tests._lss_editor_fixtures import EXAMPLE_FAMILIES, scalar_family_case
from tests.test_editor_every_family import GLM_EXAMPLES

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
RNG = np.random.default_rng(5)
N = 1_200
X = pd.DataFrame(
    {
        "hour": RNG.integers(0, 24, N).astype(float),
        "day": RNG.choice(["working", "off"], N, p=[0.7, 0.3]),
        "date": np.arange(N) // 12,
    }
)
MEAN = np.exp(1.5 + 0.8 * np.sin(X["hour"] / 24 * 2 * np.pi) + 0.3 * (X["day"] == "off")).to_numpy()
COUNT = RNG.poisson(MEAN).astype(float)
OPEN = RNG.uniform(0.3, 3.0, N)
TOTAL = RNG.poisson(OPEN * MEAN).astype(float)
NOISE = RNG.normal(0.0, 1.0, N)
OLD, NEW = np.arange(N) < N // 2, np.arange(N) >= N // 2
TERMS = [sg.s("hour", k=6), sg.cat("day")]
#: Size, low end and high end of the third of nine groups: averages, differences and a share.
PINNED = [
    [0.759736489320574, 0.3908440828659405, 1.476802537146584],
    [-0.46623658344816094, -1.410104097265948, 0.47763093036962617],
    [0.08421052631578947, 0.01854315552647447, 0.22045928787743513],
]
LIMITS = {"average_limit": 0.05, "chance_limit": 0.02}


@pytest.fixture
def no_pictures(monkeypatch):
    monkeypatch.setattr("superglm.plotting.report.pictures", lambda *_: [])


@functools.cache
def glm():
    return sg.SuperGLM(family="poisson", terms=TERMS).fit_reml(X[OLD], COUNT[OLD])


@functools.cache
def lss():
    return sg.SuperLSS(sg.PoissonLS(), mean=TERMS).fit_reml(X[OLD], COUNT[OLD])


@functools.cache
def no_terms():
    return sg.SuperGLM(family="poisson", terms=[]).fit(X[OLD], COUNT[OLD])


@functools.cache
def flat(family="gaussian"):
    """A model of one average, so that its rows' laws are known."""
    start = {"gaussian": NOISE, "binomial": (NOISE > 2.0) * 1.0, "poisson": COUNT}[family]
    return sg.SuperGLM(family=family, terms=[sg.cat("day")]).fit(X, start)


def line(report, check):
    return report.findings.set_index("check").loc[check]


def group(report, check, name):
    groups = report.groups[report.groups["check"] == check]
    return groups.set_index((groups["input"] + " " + groups["group"]).str.strip()).loc[name]


# The ranges


def test_the_ranges_are_those_that_were_tested():
    """Pinned from the prototype that passed the coverage test, on these rows."""
    rng = np.random.default_rng(0)
    n = 300
    codes = [np.zeros(n, int), rng.integers(0, 3, n), np.arange(n) % 5]
    cluster, mean = rng.integers(0, 60, n), rng.uniform(1, 3, n)
    weight = rng.uniform(0.5, 2.0, n)
    y = rng.poisson(mean * rng.gamma(4, 0.25, 60)[cluster]).astype(float)
    ranges = Ranges(codes, cluster)
    found = [
        ranges.averages(weight * y, weight * mean, never_below_zero=True),
        ranges.averages(weight * (y - 2.0), weight, never_below_zero=False),
        ranges.shares((y > 3) * 1.0),
    ]
    np.testing.assert_allclose([[end[2] for end in one] for one in found], PINNED, rtol=1e-9)


def test_differences_that_happen_to_be_positive_are_not_read_as_amounts():
    rows, cluster = [np.zeros(40, int)], np.arange(40)
    gap = np.abs(NOISE[:40])
    size, low, high = Ranges(rows, cluster).averages(gap, np.ones(40), never_below_zero=False)
    assert size - low == pytest.approx(high - size)


def test_copies_of_a_row_within_a_larger_cluster_do_not_narrow_a_share():
    """Three copies of a row say no more than one, though most rows of its cluster are not copies."""
    rng, n = np.random.default_rng(1), 900
    codes, cluster = [np.zeros(n, int), rng.integers(0, 20, n)], rng.integers(0, 30, n)
    hit, copies = rng.integers(0, 2, n) * 1.0, np.repeat(np.arange(n), 3)
    _, low, high = Ranges(codes, cluster).shares(hit)
    _, its_low, its_high = Ranges([c[copies] for c in codes], cluster[copies]).shares(hit[copies])
    assert np.all((its_high - its_low)[1:] > 0.9 * (high - low)[1:])


def test_five_equal_rows_have_a_range_however_they_are_counted():
    """Their degrees of freedom are exactly 4, which sums to 4 or to a rounding less."""
    y, mean = np.r_[1.0, 2.0, NOISE[:60]], np.r_[3.0, 3.0, np.ones(60)]
    code, copies = np.r_[0, 0, np.ones(60, int)], np.r_[2, 3, np.ones(60, int)]
    at = np.repeat(np.arange(62), copies)
    its = {"never_below_zero": False}
    counted = Ranges([code], copies=copies).averages(copies * (y - mean), copies * 1.0, **its)
    written = Ranges([code[at]]).averages((y - mean)[at], np.ones(len(at)), **its)
    np.testing.assert_allclose(counted, written, rtol=1e-10)
    assert np.isfinite(counted).all()


@pytest.mark.parametrize("related", [False, True])
def test_copies_counted_give_the_ranges_of_rows_written_out(related):
    rng, n = np.random.default_rng(4), 300
    codes, copies = [np.zeros(n, int), rng.integers(0, 5, n)], rng.integers(1, 6, n)
    cluster, at = rng.integers(0, 40, n) if related else None, np.repeat(np.arange(n), copies)
    mean = rng.uniform(1.0, 3.0, n)
    y = rng.poisson(mean).astype(float)
    counted = Ranges(codes, cluster, copies)
    written = Ranges([code[at] for code in codes], cluster[at] if related else None)
    np.testing.assert_array_equal(counted.rows, written.rows)
    for ours, theirs in (
        *(
            (
                counted.averages(copies * y, copies * mean, never_below_zero=positive),
                written.averages(y[at], mean[at], never_below_zero=positive),
            )
            for positive in (True, False)
        ),
        (counted.shares(copies * (y > 2)), written.shares((y > 2)[at] * 1.0)),
    ):
        np.testing.assert_allclose(ours, theirs, rtol=1e-10)


def test_a_range_has_two_finite_ends_or_none():
    """One absurd outcome leaves no range; a nearly exact fit has the usual limits."""
    rng, n = np.random.default_rng(9), 1_000
    many, y = [rng.integers(0, 100, n), np.zeros(n, int)], rng.gamma(2.0, 5.0, n)
    y[0] = 1e8
    unrelated = np.arange(n)
    _, low, high = Ranges(many, unrelated).averages(y, np.full(n, 10.0), never_below_zero=True)
    assert np.isnan(high[-1]) and np.array_equal(np.isnan(low), ~np.isfinite(high))
    ten, groups = np.full(n, 10.0), [np.arange(n) % 50]
    near = ten + rng.normal(0.0, 1e-5, n)
    few = Ranges(groups, np.arange(n) // 50 % 8)
    size, low, high = few.averages(near, ten, never_below_zero=True)
    miss, its_low, its_high = few.averages(near - ten, ten, never_below_zero=False)
    ours, usual = [low - size, high - size], [its_low - miss, its_high - miss]
    np.testing.assert_allclose(ours, usual, rtol=1e-3)


# What a line says


def test_wrongs_that_cancel_over_all_rows_are_over_in_the_groups(no_pictures):
    """Spread 20% too wide on one half and 18% too narrow on the other."""
    n = 40_000
    rows = pd.DataFrame({"half": np.repeat(["a", "b"], n // 2)})
    rng = np.random.default_rng(3)
    model = sg.SuperGLM(family="gaussian", terms=[sg.cat("half")]).fit(rows, rng.normal(size=n))
    y = rng.normal(size=n) * np.where(rows["half"] == "a", 1 / 1.20, 1 / 0.82)
    report = model.report(rows, y, clusters=False, chance_limit=0.02)
    whole = group(report, "Spread", "All rows")
    assert -2.0 < whole["low"] and whole["high"] < 2.0
    assert line(report, "Spread")["answer"] == OVER
    assert (
        group(report, "Spread", "half a")["low"]
        > 2.0
        > -2.0
        > group(report, "Spread", "half b")["high"]
    )


def test_an_answer_reads_the_whole_range(no_pictures):
    read = functools.partial(glm().report, X[NEW], clusters=False)
    assert line(read(COUNT[NEW], average_limit=0.9), "Averages")["answer"] == WITHIN
    assert line(read(COUNT[NEW], average_limit=0.01), "Averages")["answer"] == EITHER
    off = read(COUNT[NEW] * 2.0, average_limit=0.05)
    assert line(off, "Averages")["answer"] == OVER
    assert off.findings["answer"].iloc[0] == OVER
    assert line(off, "Averages")["size"] == pytest.approx(100.0, abs=30.0)


def test_no_answer_until_the_report_knows_which_rows_belong_together(no_pictures):
    shared = np.random.default_rng(1).gamma(3.0, 1 / 3.0, N)[X["date"]]
    y = np.random.default_rng(2).poisson(MEAN * shared)[NEW].astype(float)
    alone, told = (glm().report(X[NEW], y, clusters=c, **LIMITS) for c in (None, "date"))
    assert set(alone.findings["answer"]) == {""} and alone.findings["limit"].isna().all()
    assert "clusters=False" in alone.notes[0] and "clusters=" not in "".join(told.notes)
    assert (told.findings["answer"] != "").all()
    wide = [
        group(r, "Averages", "All rows").pipe(lambda g: g["high"] - g["low"]) for r in (alone, told)
    ]
    assert wide[1] > 1.5 * wide[0]


@pytest.mark.parametrize(
    "clusters, said",
    [(None, "not stated"), (False, "none"), ("date", "date"), (X["date"][NEW], "labels given")],
    ids=["none given", "false", "column", "labels"],
)
def test_the_report_says_which_rows_belong_together(no_pictures, clusters, said):
    report = glm().report(X[NEW], COUNT[NEW], clusters=clusters)
    assert report.about["about"]["Rows that belong together"] == said
    assert ("treat rows as unrelated" in " ".join(report.notes)) is (clusters is None)


def test_one_cluster_gives_sizes_and_nothing_to_judge_them_by(no_pictures):
    y = COUNT[NEW].copy()
    y[:3] = 5e3, 9e3, 2e4  # A few rows carry the comparison, which has no range to be too narrow.
    read = functools.partial(glm().report, X[NEW], y, clusters=np.zeros(NEW.sum()))
    report = read(against=flat("poisson"), average_limit=0.05, chance_limit=0.6)
    assert report.about["luck"] == "" and "dominate" not in " ".join(report.notes)
    assert report.groups["low"].isna().all() and report.groups["size"].notna().all()
    assert report.findings.empty
    gap = report.about["against"]
    assert gap["gap"] != 0.0 and gap["give_or_take"] is None
    assert "±" not in report.about["lead"] and "luck could" not in report.about["lead"]
    assert set(report.groups["check"]) | {"Against the current model"} <= set(
        report.not_checked["check"]
    )
    json.dumps(report.to_json(), allow_nan=False)


def test_rates_alike_but_for_rounding_share_a_bin(no_pictures):
    """Two days have two rates, which ``y / exp(log(e))`` splits in the last digits."""
    log_open = np.log(OPEN)
    rows, terms = X.assign(log_open=log_open), [sg.cat("day")]
    beside = sg.SuperGLM(family="poisson", terms=terms).fit(rows, TOTAL, offset=log_open)
    column = sg.SuperLSS(sg.PoissonLS(), mean=[*terms, sg.offset("log_open")]).fit(rows, TOTAL)
    for model, given in ((beside, {"offset": log_open}), (column, {})):
        groups = model.report(rows, TOTAL, exposure=OPEN, clusters=False, **given).groups
        assert (groups["check"] == "By prediction").sum() == 2


def test_a_rate_is_not_split_wherever_its_rounding_falls():
    """A rate halfway between two numbers of 40 bits, some of whose rows lie just above it."""
    rate = 1.0 + 2.0**-40
    mean = np.r_[np.full(200, 3.0), np.full(100, rate), np.full(100, np.nextafter(rate, 2.0))]
    asked = SimpleNamespace(frame=None, copies=np.ones(400), parameters=[])
    names, (_, codes) = built._cuts(asked, mean)
    assert (names["kind"] == "prediction").sum() == 2
    np.testing.assert_array_equal(codes, mean > 2.0)


def test_bins_close_together_have_names_of_their_own(no_pictures):
    rows = pd.DataFrame({"x": np.linspace(100.01, 100.09, N)})
    y = RNG.poisson(100.0 + 20.0 * (rows["x"] - 100.05)).astype(float)
    report = sg.SuperGLM(family="poisson", terms=[sg.s("x", k=5)]).fit(rows, y).report(rows, y)
    for check, kind in (("Averages", "input"), ("By prediction", "prediction")):
        its = report.groups[(report.groups["check"] == check) & (report.groups["kind"] == kind)]
        assert len(its) == 10 and its["group"].is_unique


def test_both_ways_of_fitting_a_rate_read_the_same(no_pictures):
    """A Poisson count and its rate have one law, so spread, surprises and zeros agree too."""
    fit = functools.partial(sg.SuperGLM(family="poisson", terms=TERMS).fit_reml, X[OLD])
    counts = fit(TOTAL[OLD], offset=np.log(OPEN[OLD]))
    rates = sg.SuperGLM(family="poisson", terms=TERMS).fit_reml(
        X[OLD], (TOTAL / OPEN)[OLD], sample_weight=OPEN[OLD]
    )
    rows = X[NEW].assign(open=OPEN[NEW])
    offset = {"offset": np.log(OPEN[NEW])}
    one = counts.report(rows, TOTAL[NEW], exposure="open", clusters="date", **offset, **LIMITS)
    two = rates.report(
        rows, (TOTAL / OPEN)[NEW], sample_weight=OPEN[NEW], clusters="date", **LIMITS
    )
    assert "Zeros" in set(one.groups["check"])
    pd.testing.assert_frame_equal(one.groups, two.groups, rtol=1e-6)
    pd.testing.assert_frame_equal(one.findings, two.findings, rtol=1e-6)
    by_count = counts.report(rows, TOTAL[NEW], clusters="date", **offset)
    assert (
        group(by_count, "Averages", "All rows")["due"]
        > 1.2 * group(one, "Averages", "All rows")["due"]
    )
    with pytest.raises(ValueError, match="exposure must be positive"):
        counts.report(rows, TOTAL[NEW], exposure=np.zeros(NEW.sum()), **offset)


def test_both_ways_give_the_same_averages_where_only_the_mean_is_shared(no_pictures):
    """A negative binomial rate has another spread than its count, so only averages agree."""
    theta = {"family": sg.NegativeBinomial(theta=5.0), "terms": [sg.cat("day")]}
    model = sg.SuperGLM(**theta).fit(X, TOTAL, offset=np.log(OPEN))
    one = model.report(X, TOTAL, offset=np.log(OPEN), exposure=OPEN, clusters=False)
    mean = model.predict(X, offset=np.zeros(N))
    whole = group(one, "Averages", "All rows")
    assert whole["found"] == pytest.approx(TOTAL.sum() / OPEN.sum())
    assert whole["due"] == pytest.approx(np.average(mean, weights=OPEN))


# Parts held by choice


@functools.cache
def held():
    rising = sg.s("hour", k=6, constraint=sg.Constraint.fit.increasing)
    return sg.SuperGLM(family="poisson", terms=[rising, sg.cat("day")]).fit_reml(
        X, TOTAL, offset=np.log(OPEN)
    )


def test_a_part_held_by_choice_has_a_size_and_no_answer(no_pictures):
    report = held().report(X, TOTAL, offset=np.log(OPEN), clusters=False, **LIMITS)
    assert set(report.held["part"]) == {"hour", "Offset"} and "answer" not in report.held
    rule = report.held.set_index(["part", "check"]).loc[("hour", "Averages")]
    assert rule["clear"] and abs(rule["size"]) > 30.0 and "hour" in rule["finding"]
    slope = sg.offset_check(held(), X, TOTAL, offset=np.log(OPEN))
    offset = report.held.set_index("part").loc["Offset"]
    assert offset["size"] == pytest.approx(slope.slope - 1.0)
    assert offset["high"] - offset["size"] == pytest.approx(1.96 * slope.slope_se, rel=1e-3)
    averages = line(report, "Averages")
    assert averages["answer"] != OVER and not averages["clear"]
    assert "apart from any under Held by choice" in averages["finding"]
    judged = line(report, "By prediction")
    assert "Held" not in judged["finding"]


def test_a_hand_edit_is_held(no_pictures):
    session = EditorSession.from_model(glm(), train_data=(X[OLD], COUNT[OLD]))
    session.select_levels("day", ["off"])
    session.shift("day", 2.0)
    report = session.to_model().report(X[NEW], COUNT[NEW], clusters=False, **LIMITS)
    assert set(report.held["reason"]) == {"edited by hand"}
    assert not report.findings["finding"].str.startswith("day ").any()
    assert line(report, "By prediction")["answer"] == OVER


def test_a_shape_rule_on_the_offsets_own_curve_is_not_a_plain_offset(no_pictures):
    bent = sg.offset_smooth(k=6, constraint=sg.Constraint.postfit.increasing)
    log_open = np.log(OPEN)
    model = sg.SuperGLM(family="poisson", terms=[sg.cat("day"), bent])
    model = model.fit_reml(X, TOTAL, offset=log_open)
    y = np.random.default_rng(2).poisson(4.0 * OPEN**1.6).astype(float)
    report = model.report(X, y, offset=log_open, clusters=False, **LIMITS)
    assert set(report.held["part"]) == {"Offset"} and set(report.held["reason"]) == {"shape rule"}
    assert "Averages" in set(report.held["check"])
    assert not report.held["finding"].str.contains("slope").any()
    assert not report.findings["finding"].str.startswith("Offset").any()


def test_a_rule_on_the_spread_leaves_the_averages_to_be_judged(no_pictures):
    rising = sg.s("hour", k=6, constraint=sg.Constraint.fit.increasing)
    model = sg.SuperLSS(sg.NegativeBinomialLS(), mean=TERMS, theta=[rising]).fit_reml(X, COUNT)
    y = np.random.default_rng(2).poisson(model.predict(X) * np.where(X["hour"] < 12, 0.5, 1.5))
    report = model.report(X, y.astype(float), clusters=False, **LIMITS)
    assert set(report.held["part"]) == {"hour"}
    assert set(report.held["check"]) == {"Spread", "Surprises"}
    averages = line(report, "Averages")
    assert averages["answer"] == OVER and averages["finding"].startswith("hour ")
    assert not line(report, "Spread")["finding"].startswith("hour ")


def test_an_offset_alike_on_every_row_has_no_slope(no_pictures):
    column = sg.SuperLSS(sg.PoissonLS(), mean=[sg.cat("day"), sg.offset("log_open")])
    column = column.fit(X.assign(log_open=np.log(OPEN)), TOTAL)
    for model, given in ((held(), {"offset": np.zeros(N)}), (column, {})):
        report = model.report(X.assign(log_open=0.0), COUNT, clusters=False, **given)
        assert report.held.set_index("reason").loc["offset", "finding"] == ""
        assert report.not_checked.set_index("check").loc["The offset's slope", "why"]
        assert "nan" not in report._repr_html_()


# Ordinary awkward tables


@pytest.mark.parametrize("make", [held, lss])
def test_a_row_of_weight_zero_is_as_if_it_were_not_given(no_pictures, make):
    """Whatever it holds: blanks, a level that the fit never saw, an offset of minus infinity."""
    rows, labels = X[NEW].reset_index(drop=True), X["date"][NEW].to_numpy(float)
    y, per, offset = COUNT[NEW].copy(), OPEN[NEW].copy(), np.log(OPEN[NEW])
    known = offset if make is held else None
    current = make().predict(rows, **({} if known is None else {"offset": known})) * 1.1
    rows.loc[0, "hour"], rows.loc[0, "day"] = np.nan, "never"
    y[0] = per[0] = labels[0] = current[0] = np.nan
    offset[0], weight = -np.inf, np.r_[0.0, np.ones(len(y) - 1)]

    def read(keep, **given):
        given |= {} if known is None else {"offset": offset[keep]}
        its = {"sample_weight": weight[keep], "exposure": per[keep], "clusters": labels[keep]}
        its |= {"against": current[keep], **LIMITS}
        return make().report(rows[keep], y[keep], **its, **given)

    one, two = read(weight >= 0.0, rows=[0, 3]), read(weight > 0.0)
    pd.testing.assert_frame_equal(one.groups, two.groups)
    pd.testing.assert_frame_equal(one.findings, two.findings)
    assert one.about["against"] == two.about["against"] != None  # noqa: E711
    assert one.about["about"]["Checked on"].startswith("599 rows of 600 (with weight above 0)")
    assert list(one.not_checked["check"]) == [*two.not_checked["check"], "Row 0"]


@functools.cache
def bent():
    """A model that reads its offset as an input too."""
    terms = [sg.cat("day"), sg.offset_smooth(k=5)]
    return sg.SuperGLM(family="poisson", terms=terms).fit_reml(X, TOTAL, offset=np.log(OPEN))


@functools.cache
def beside():
    """A model with an array as its average's offset."""
    terms = [sg.cat("day"), sg.offset(np.log(OPEN))]
    return sg.SuperLSS(sg.PoissonLS(), mean=terms).fit(X, TOTAL)


def as_given(make, offset):
    return {"offsets": {"mean": offset}} if make is beside else {"offset": offset}


@pytest.mark.parametrize("make", [held, bent, beside])
def test_a_row_of_weight_zero_may_lack_an_exposure(no_pictures, make):
    rows, offset, weight = X.assign(open=OPEN), np.log(OPEN), np.r_[0.0, np.ones(N - 1)]
    rows.loc[0, "open"], offset[0] = np.nan, -np.inf
    its = {"exposure": "open", "clusters": False}
    one = make().report(rows, TOTAL, sample_weight=weight, **as_given(make, offset), **its)
    two = make().report(rows[1:], TOTAL[1:], **as_given(make, offset[1:]), **its)
    pd.testing.assert_frame_equal(one.groups, two.groups)


@pytest.mark.parametrize("make", [held, beside])
def test_an_array_for_only_the_rows_that_count_is_refused(make):
    """Nothing says which rows it holds, nor do labels that differ on a row left out."""
    offset, weight = pd.Series(np.log(OPEN)), np.r_[0.0, np.ones(N - 1)]
    read = functools.partial(make().report, X, TOTAL, sample_weight=weight, clusters=False)
    with pytest.raises(ValueError, match=f"offset for 'mean' .* length {N}"):
        read(**as_given(make, offset.to_numpy()[1:]))
    with pytest.raises(ValueError, match="offset for 'mean' index"):
        read(**as_given(make, offset.rename({0: -1})))


def test_a_blank_of_weight_zero_leaves_a_yes_no_outcome_yes_or_no(no_pictures):
    y, weight = (NOISE > 1.0) * 1.0, np.ones(N)
    y[0], weight[0] = np.nan, 0.0
    report = flat("binomial").report(X, y, sample_weight=weight, clusters=False)
    assert set(report.groups["check"]) == {"Averages", "By prediction"}


def test_a_report_without_what_explain_cannot_draw(monkeypatch):
    """A blank column where blanks have a level: the checks need no explanation."""
    rows = X.assign(gap=np.where(np.arange(N) % 5 == 0, np.nan, X["hour"]))
    terms = [sg.cat("day"), sg.s("gap", k=5, missing="level")]
    model = sg.SuperGLM(family="poisson", terms=terms).fit(rows, COUNT)

    def refuse(*_, **__):
        raise ValueError("no row to start from")

    monkeypatch.setattr(sg.SuperGLM, "explain", refuse)
    report = model.report(rows.assign(gap=np.nan), COUNT, clusters=False, rows=[7])
    assert group(report, "Averages", "gap blank")["rows"] == N
    assert {"What moves the predictions", "Row 7"} <= set(report.not_checked["check"])
    assert "Each input's effect" in [title for title, *_ in report._pictures]


def test_awkward_columns(no_pictures):
    rng = np.random.default_rng(8)
    rows = X.assign(
        one="only",
        level=pd.Categorical(X["day"], ["working", "off", "never"]),
        many=rng.choice([f"s{i}" for i in range(500)], N),
        gap=np.where(rng.random(N) < 0.1, np.nan, X["hour"]),
    )
    terms = [sg.re("many"), sg.cat("level"), sg.s("gap", k=5, missing="level"), sg.re("one")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperGLM(family="poisson", terms=terms).fit_reml(rows[OLD], COUNT[OLD])
    y = COUNT[NEW].copy()
    y[0] = 1e6
    report = model.report(rows[NEW], y, clusters=False, average_limit=9.0)
    names = report.groups[report.groups["check"] == "Averages"].groupby("input")["group"]
    assert names.size()["many"] > 300 and list(names.get_group("one")) == ["only"]
    assert list(names.get_group("level")) == ["off", "working"]
    assert list(names.get_group("gap"))[-1] == "blank"
    assert line(report, "Averages")["answer"] == EITHER  # Most levels have no range.
    why = report.not_checked.set_index("check").loc["Averages", "why"]
    assert re.match(r"No range for \d+ of \d+ groups", why)
    page = report._repr_html_()
    assert "nan" not in page and ">None<" not in page
    small = model.report(rows[:50], COUNT[:50], clusters=False, **LIMITS)
    assert set(small.findings["answer"]) <= {EITHER, OVER}
    with pytest.raises(ValueError, match="weight"):
        model.report(rows[NEW], y, sample_weight=np.zeros(NEW.sum()))


def test_a_yes_no_outcome(no_pictures):
    draw = np.random.default_rng(6).random(N)
    y = (draw < np.where(X["day"] == "off", 0.02, 0.01)).astype(float)
    y[X["date"] == 3] = 1.0
    rows = X.assign(block=np.where(X["date"] == 3, "all yes", "rest"))
    model = sg.SuperGLM(family="binomial", terms=[*TERMS, sg.re("block")]).fit_reml(rows, y)
    report = model.report(rows, y, clusters=False, average_limit=0.05)
    assert set(report.groups["check"]) == {"Averages", "By prediction"}
    assert "yes/no" in report.not_checked.set_index("check").loc["Spread and surprises", "why"]
    assert np.isnan(group(report, "Averages", "block all yes")["low"])
    wide = model.report(rows, y, clusters=False, average_limit=1_000.0)
    assert line(wide, "Averages")["answer"] == EITHER  # One group has no range.
    groups = report.groups.dropna(subset="high")
    assert (groups["due"] * (1.0 + groups["high"] / 100.0) <= 1.0 + 1e-12).all()


def test_a_prediction_near_zero_is_read_in_the_outcomes_own_units(no_pictures):
    rows = pd.DataFrame({"g": np.repeat(["a", "b"], N // 2)})
    y = np.where(rows["g"] == "a", COUNT, 0.0)
    y[0] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperGLM(family="poisson", terms=[sg.cat("g")], selection_penalty=0.0).fit(
            rows, y
        )
    came = np.where(rows["g"] == "a", COUNT, (np.arange(N) % 10 == 0) * 1.0)
    report = model.report(rows, came, clusters=False, average_limit=0.05)
    near = line(report, "Averages, predicted near 0")
    assert (
        near["unit"] == "" and near["answer"] == "" and near["size"] == pytest.approx(0.1, rel=0.01)
    )
    assert line(report, "Averages")["unit"] == "%" and "near 0" in " ".join(report.notes)


def test_a_group_predicted_exactly_zero_has_a_range_and_leaves_the_rest_in_percent(no_pictures):
    rows = pd.DataFrame({"g": np.repeat(["big", "zero"], N // 2)})
    big = (rows["g"] == "big").to_numpy()
    term = sg.cat("g", base="zero")
    model = sg.SuperGLM(family="gaussian", terms=[term], selection_penalty=0.0).fit(rows, 10 * big)
    report = model.report(rows, np.abs(10 * big + NOISE), clusters=False, average_limit=0.5)
    whole, zero = (
        group(report, "Averages", "All rows"),
        group(report, "Averages, predicted near 0", "g zero"),
    )
    assert whole["unit"] == "%" and line(report, "Averages")["answer"] == WITHIN
    assert abs(zero["due"]) < 1e-9 and zero["unit"] == ""  # Fitted as 0 but for rounding.
    assert 0.6 < zero["low"] < zero["size"] < zero["high"] < 1.0


@pytest.mark.parametrize("low, unit", [(-4e-4, ""), (-1e-10, "%")])
def test_a_prediction_below_zero_is_rounding_only_if_it_is_tiny(low, unit):
    """Beside an average of 1, in one of two groups whose own averages are 1."""
    names = pd.DataFrame({"kind": "input", "input": "g", "group": list("ab")})
    y, mean = np.abs(NOISE), np.full(N, 1.0)
    mean[0] = low
    ranges = Ranges([np.arange(N) % 2])
    found = built._averages(names, ranges, y, mean, np.ones(N), False)
    assert set(found["unit"]) == {unit}


def test_predictions_that_are_all_zero_have_ranges():
    names = pd.DataFrame([("all", "", "All rows")], columns=["kind", "input", "group"])
    ranges, y = Ranges([np.zeros(N, int)], np.arange(N)), np.tile([1.0, 2.0], N // 2)
    found = built._averages(names, ranges, y, np.zeros(N), np.ones(N), False).iloc[0]
    assert found["size"] == pytest.approx(1.5) and found["unit"] == ""
    half = 1.96 * 0.5 / np.sqrt(N)
    assert found["high"] - 1.5 == pytest.approx(1.5 - found["low"]) == pytest.approx(half, rel=0.01)


def test_one_absurd_outcome_leaves_the_averages_in_percent(no_pictures):
    y = COUNT[NEW].copy()
    y[0] = 1e8
    whole = group(glm().report(X[NEW], y, clusters=False), "Averages", "All rows")
    assert whole["unit"] == "%"


def test_outcomes_below_zero_are_read_in_their_own_units(no_pictures):
    report = flat().report(X, NOISE + 0.5, clusters=False, **LIMITS)
    averages = line(report, "Averages")
    assert averages["unit"] == "" and averages["answer"] == ""
    assert averages["size"] == pytest.approx(0.5, abs=0.1) and "below 0" in " ".join(report.notes)


# Zeros


@pytest.mark.parametrize("share, drawn", [(0.3, True), (5 / N, False)])
def test_zeros_of_an_outcome_that_can_be_negative(no_pictures, share, drawn):
    """The chance of exactly 0 is none, though half the law lies at 0 or below."""
    y = np.where(np.arange(N) < share * N, 0.0, NOISE)
    report = flat().report(X, y, clusters=False)
    assert ("Zeros" in set(report.groups["check"])) is drawn
    if drawn:
        whole = group(report, "Zeros", "All rows")
        assert whole["due"] == 0.0 and whole["found"] == pytest.approx(30.0)


def test_rounded_numbers_have_no_zeros_line(no_pictures):
    assert "Zeros" not in set(flat().report(X, NOISE.round(), clusters=False).groups["check"])


def test_zeros_due_are_the_laws(no_pictures):
    whole = group(glm().report(X[NEW], COUNT[NEW], clusters=False), "Zeros", "All rows")
    assert whole["due"] == pytest.approx(100.0 * np.exp(-glm().predict(X[NEW])).mean())
    assert whole["found"] == pytest.approx(100.0 * (COUNT[NEW] == 0.0).mean())


# Weights


@functools.cache
def counted():
    """Counts of about 15, among which the law expects no zeros."""
    return sg.SuperGLM(family="poisson", terms=TERMS, weight_semantics="frequency").fit_reml(
        X[OLD], COUNT[OLD] + 10.0
    )


@pytest.mark.parametrize("clusters", [False, "date"])
def test_a_whole_frequency_weight_is_that_many_rows(no_pictures, clusters):
    """In averages, zeros and the share that moved. One row of 100 copies is the only zero."""
    n, y = NEW.sum(), COUNT[NEW] + 10.0
    weight = np.arange(n) % 4
    y[0], weight[0] = 0.0, 100
    at = np.repeat(np.arange(n), weight)
    current = counted().predict(X[NEW]) * (1.0 + 0.02 * (np.arange(n) % 4))
    its = functools.partial(sg.Forecast.from_arrays, weight_semantics="frequency")
    read = functools.partial(counted().report, clusters=clusters)
    its_weight = {"sample_weight": weight.astype(float)}
    one = read(X[NEW], y, against=its(current, y, **its_weight), **its_weight)
    two = read(X[NEW].iloc[at], y[at], against=its(current[at], y[at]))
    fixed = [r.groups[~r.groups["check"].isin(["Spread", "Surprises"])] for r in (one, two)]
    assert "Zeros" in set(fixed[0]["check"])
    pd.testing.assert_frame_equal(*(f.reset_index(drop=True) for f in fixed), rtol=1e-9)
    ours, theirs = one.about["against"], two.about["against"]
    assert 0.3 < ours["moved_over_5_percent"] < 0.6
    for name in ("gap", "moved_over_5_percent", "median_move"):
        assert ours[name] == pytest.approx(theirs[name])
    move = np.abs(counted().predict(X[NEW]) - current)
    assert ours["median_move"] == pytest.approx(np.median(move[at]))
    assert f"{NEW.sum() - 149} rows of {n}" in one.about["about"]["Checked on"]
    assert f", standing for {len(at):,}," in one.about["about"]["Checked on"]


def test_predictions_given_as_an_array_are_read_with_this_models_weights(no_pictures):
    weight, current = 1.0 + 2.0 * (np.arange(NEW.sum()) % 2), counted().predict(X[NEW]) * 1.1
    y, its = COUNT[NEW] + 10.0, {"sample_weight": weight}
    stored = sg.Forecast.from_arrays(current, y, weight_semantics="frequency", **its)
    one, two = (
        counted().report(X[NEW], y, against=other, clusters=False, **its).about["against"]
        for other in (current, stored)
    )
    assert one == two and one["gap"] < 0.0


def test_twelve_million_copies_are_counted_and_not_thinned(no_pictures):
    """Ranges narrow with the root of the copies; only spread and surprises read a sample."""
    y = np.where(np.arange(NEW.sum()) < 60, 0.0, COUNT[NEW] + 10.0)
    some, many = (
        counted().report(X[NEW], y, sample_weight=np.full(NEW.sum(), copies), clusters=False)
        for copies in (200.0, 20_000.0)
    )
    for check in ("Averages", "Zeros"):
        few, all_ = group(some, check, "All rows"), group(many, check, "All rows")
        assert all_["rows"] == 12_000_000 and all_["found"] == pytest.approx(few["found"])
        assert few["high"] - few["low"] == pytest.approx(
            10 * (all_["high"] - all_["low"]), rel=0.02
        )
    assert all_["found"] == pytest.approx(10.0)
    assert group(many, "Spread", "All rows")["rows"] == _MAX_REPLICATION_ROWS
    assert "100,000 of the 12,000,000 rows" in " ".join(many.notes)


def test_a_group_that_the_sample_of_copies_misses_is_listed_without_a_range(no_pictures):
    rows, seen = pd.DataFrame({"team": ["rare", *"ab" * 600][:N]}), np.resize(["a", "b", "rare"], N)
    model = sg.SuperGLM(family="poisson", terms=[sg.cat("team")], weight_semantics="frequency")
    model.fit(pd.DataFrame({"team": seen}), COUNT)
    weight = np.r_[1.0, np.full(N - 1, 250.0)]
    its = {"sample_weight": weight}
    missed = (0 not in glm_residual_rows(model, rows, COUNT, seed=s, **its).index for s in range(9))
    seed = next(s for s, out in enumerate(missed) if out)
    report = model.report(rows, COUNT, clusters=False, chance_limit=0.6, seed=seed, **its)
    rare = group(report, "Spread", "team rare")
    assert rare["rows"] == 0 and np.isnan(rare["low"])
    assert line(report, "Spread")["answer"] == EITHER


def test_fractional_frequency_weights_have_no_zeros_line_and_say_why(no_pictures):
    weight = np.where(COUNT[NEW] < 3.0, 5.5, 0.5)
    y = np.where(COUNT[NEW] < 3.0, 0.0, COUNT[NEW])
    report = counted().report(X[NEW], y, sample_weight=weight, clusters=False)
    assert "Zeros" not in set(report.groups["check"])
    assert "not whole numbers" in report.not_checked.set_index("check").loc["Zeros", "why"]
    whole = group(report, "Averages", "All rows")
    assert whole["found"] == pytest.approx(np.average(y, weights=weight))


# The current model, the training rows, the fit


def test_the_current_model_gets_the_offset_only_if_it_was_fitted_with_one(no_pictures):
    offset, rows = np.log(OPEN), X.assign(log_open=np.log(OPEN))
    new = sg.SuperGLM(family="poisson", terms=TERMS).fit_reml(rows, TOTAL, offset=offset)
    without = sg.SuperGLM(family="poisson", terms=TERMS).fit_reml(rows, TOTAL)
    column = sg.SuperLSS(sg.PoissonLS(), mean=[*TERMS, sg.offset("log_open")]).fit_reml(rows, TOTAL)
    array = sg.SuperLSS(sg.PoissonLS(), mean=[*TERMS, sg.offset(offset)]).fit_reml(rows, TOTAL)
    stored = new.predict(rows, offset=offset)

    def gap(model, other, **given):
        return model.report(rows, TOTAL, against=other, clusters=False, **given).about["against"]

    expected = new.compare(without, rows, TOTAL, a_offset=offset, murphy="mean").overall[
        "mean_diff"
    ]
    assert gap(new, without, offset=offset)["gap"] == pytest.approx(expected)
    for model, other, given in (
        (new, stored, {"offset": offset}),
        (new, array, {"offset": offset}),
        (new, column, {"offset": offset}),
        (column, new, {}),
        (column, array, {}),
        (array, new, {"offsets": {"mean": offset}}),
        (array, array, {"offsets": {"mean": offset}}),
    ):
        same = gap(model, other, **given)
        assert abs(same["gap"]) < 1e-3 and same["moved_over_5_percent"] == 0.0


def test_a_current_model_whose_offset_is_not_known_is_not_compared(no_pictures):
    offset = np.log(OPEN)
    fit = {"family": "poisson", "terms": [sg.cat("day")]}
    current = sg.SuperGLM(**fit).fit(X, TOTAL, offset=offset)
    array = sg.SuperLSS(sg.PoissonLS(), mean=[sg.cat("day"), sg.offset(offset)]).fit(X, TOTAL)
    law = sg.LogNormalLS(parametrisation="location")
    spread = sg.SuperLSS(law, location=[sg.cat("day")], scale=[sg.offset(np.zeros(N))])
    spread = spread.fit(X, np.exp(NOISE))
    alone = sg.SuperLSS(sg.PoissonLS(), mean=[sg.cat("day")]).fit(X, TOTAL)
    for model, other, given in (
        (sg.SuperGLM(**fit).fit(X, TOTAL), current, {}),
        (alone, array, {}),
        (current, spread, {"offset": offset}),  # Its offset is the average's, not the spread's.
    ):
        report = model.report(X, TOTAL + 1.0, against=other, clusters=False, **given)
        why = report.not_checked.set_index("check").loc["Against the current model", "why"]
        assert (
            report.about["against"] is None and "needs an offset that cannot be worked out" in why
        )
    zeros = current.report(X, TOTAL, offset=np.zeros(N), against=array, clusters=False)
    assert zeros.about["against"]["gap"] == pytest.approx(0.0, abs=1e-3)


def test_an_offset_held_partly_in_a_column_is_split_as_it_was_fitted(no_pictures):
    """One array is the same part for both models, or the whole that one of them splits."""
    hours, other = np.log(OPEN), 0.2 * NOISE
    rows = X.assign(hours=hours)
    y = np.random.default_rng(3).poisson(MEAN * np.exp(hours + other)).astype(float)

    def fit(*offsets, keep=slice(None)):
        given = [one if isinstance(one, str) else one[keep] for one in offsets]
        model = sg.SuperLSS(sg.PoissonLS(), mean=[sg.cat("day"), *map(sg.offset, given)])
        return model.fit(rows[keep], y[keep])

    def gap(model, current, offset):
        given = {"offset": offset} if model is whole else {"offsets": {"mean": offset}}
        return model.report(rows, y, against=current, clusters=False, **given)

    part, both, total = fit(other), fit("hours", other), fit(hours + other)
    whole = sg.SuperGLM(family="poisson", terms=[sg.cat("day")]).fit(rows, y, offset=hours + other)
    its = {f"{side}_offsets": {"mean": other} for side in "ab"}
    for model, current in ((part, both), (both, part)):
        expected = model.compare(current, rows, y, **its).overall["mean_diff"]
        assert gap(model, current, other).about["against"]["gap"] == pytest.approx(expected)
    for model in (total, whole):
        same = gap(model, both, hours + other).about["against"]
        assert abs(same["gap"]) < 1e-3 and same["moved_over_5_percent"] == 0.0
    unsure = gap(part, fit("hours", other, keep=OLD), other)
    assert unsure.about["against"] is None
    assert "Pass the current model's predictions" in " ".join(unsure.not_checked["why"])


def test_a_forecast_made_on_other_rows_is_not_compared(no_pictures):
    """Each leaves one row out, both with the outcome 0: nothing in the rows kept tells."""
    y, weight, current = COUNT.copy(), np.ones(N), lss().predict(X) * 1.1
    y[:2], weight[0] = 0.0, 0.0
    its = functools.partial(sg.Forecast.from_arrays, current, y)
    read = functools.partial(glm().report, X, y, sample_weight=weight, clusters=False)
    assert read(against=its(sample_weight=weight)).about["against"]["gap"] != 0.0
    report = read(against=its(sample_weight=np.r_[1.0, 0.0, np.ones(N - 2)]))
    assert report.about["against"] is None
    why = report.not_checked.set_index("check").loc["Against the current model", "why"]
    assert why == "The forecast given as against= does not match the rows this report reads."


def test_a_comparison_that_a_few_rows_carry_is_said_in_the_reports_words(no_pictures):
    y = COUNT[NEW].copy()
    y[:3] = 5e3, 9e3, 2e4
    other = sg.SuperLSS(sg.PoissonLS(), mean=[sg.cat("day")]).fit(X[OLD], COUNT[OLD])
    for model in (glm(), lss()):  # By the predicted averages, and by the whole laws.
        assert "heavy tail" in " ".join(model.compare(other, X[NEW], y).notes)
        notes = " ".join(model.report(X[NEW], y, against=other, clusters=False).notes)
        assert (
            "a few rows dominate the score differences, so the ± range may be too narrow" in notes
        )
        assert "heavy tail" not in notes


def test_a_comparison_without_an_average(no_pictures):
    case = scalar_family_case("BoxCoxTLSS", compact=True)
    report = case.model.report(case.X, case.y, against=case.model, clusters=False)
    assert report.about["against"]["gap"] == 0.0
    assert set(report.findings["check"]) == {"Spread", "Surprises"}


@pytest.mark.parametrize("make", [glm, lss])
def test_training_rows_are_recognised_and_not_by_outcomes_alone(no_pictures, make):
    rows, y = X[OLD], COUNT[OLD]
    used = make().report(rows, y, clusters=False)
    assert "the rows of the fit" in used.about["about"]["Checked on"]
    assert "used in the fit" in used.notes[-1]
    for frame, outcome, given in (
        (rows.assign(hour=rows["hour"].to_numpy()[::-1]), y, {}),
        (X[NEW], COUNT[NEW], {}),
        (rows[:400], y[:400], {"held_out": False}),
    ):
        said = make().report(frame, outcome, clusters=False, **given)
        stated = "used in the fit, as stated" if given else "held out of the fit, as stated"
        assert stated in said.about["about"]["Checked on"]
        assert bool(said.notes) is bool(given)


def test_training_rows_of_classes_and_of_an_offset_column(no_pictures):
    kind = np.random.default_rng(1).choice(list("abc"), N)
    family = sg.MultinomialLSS(("a", "b", "c"), reference="a")
    classes = sg.SuperLSS(family, *family.all_odds(sg.cat("day"))).fit(X, kind)
    said = classes.report(X, kind, clusters=False).about["about"]
    assert "the rows of the fit" in said["Checked on"]
    rows = X.assign(log_open=np.log(OPEN))
    column = sg.SuperLSS(sg.PoissonLS(), mean=[sg.cat("day"), sg.offset("log_open")])
    column.fit(rows, TOTAL)
    one, two = (
        column.report(r, TOTAL, clusters=False).about["about"]
        for r in (rows, rows.assign(log_open=0.0))
    )
    assert "the rows of the fit" in one["Checked on"] and "held out" in two["Checked on"]
    assert one["Rows fingerprint"] != two["Rows fingerprint"]


def test_a_fit_with_limits_has_one_note_in_the_reports_words(no_pictures):
    y = np.exp(NOISE)
    model = sg.SuperLSS(sg.GammaLS(), mean=[sg.cat("day")])
    model.fit(X, np.minimum(y, 2.0), censored=y > 2.0)
    notes = model.report(X, y, clusters=False).notes
    assert len(notes) == 1 and "every row as complete" in notes[0]


def test_a_fit_that_did_not_converge_is_said_first(no_pictures):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperGLM(family="poisson", terms=TERMS, max_iter=1).fit(X, COUNT)
    assert not model.training_telemetry()["fit"]["converged"]
    report = model.report(X, COUNT, **LIMITS)
    assert report.notes[0].startswith("The fit did not converge")


@pytest.mark.parametrize("change", ["hand edit", "shape rule"])
def test_curves_changed_after_a_converged_fit_raise_no_alarm(no_pictures, change):
    if change == "hand edit":
        session = EditorSession.from_model(glm(), train_data=(X[OLD], COUNT[OLD]))
        session.select_levels("day", ["off"])
        session.shift("day", 0.1)
        model = session.to_model()
    else:
        falling = sg.s("hour", k=6, constraint=sg.Constraint.postfit.decreasing)
        model = sg.SuperGLM(family="poisson", terms=[falling]).fit(X[OLD], COUNT[OLD])
        model.apply_shape_postfit(X[OLD])
    assert not model.result.converged
    report = model.report(X[NEW], COUNT[NEW], clusters=False, **LIMITS)
    assert not any("converge" in note for note in report.notes)
    assert report.about["about"]["Fit converged"].startswith("not known")


# Every family


@pytest.mark.parametrize("name", GLM_EXAMPLES)
def test_every_glm_family(no_pictures, name):
    example, rng = GLM_EXAMPLES[name], np.random.default_rng(3)
    y = np.asarray(example.sample(rng, np.full(N, example.mean)), dtype=float)
    model = sg.SuperGLM(family=example.make(), terms=[sg.cat("day")]).fit(X, y)
    report = model.report(X, y, clusters=False, **LIMITS)
    shares = {"Spread", "Surprises"} if name != "Binomial" else set()
    assert set(report.groups["check"]) >= {"Averages", "By prediction"} | shares
    json.dumps(report.to_json(), allow_nan=False)


@pytest.mark.parametrize("name", EXAMPLE_FAMILIES)
def test_every_lss_family(no_pictures, name):
    case = scalar_family_case(name, compact=True)
    report = case.model.report(case.X, case.y, clusters=False, **LIMITS)
    mean = {"Averages", "By prediction"} if name != "BoxCoxTLSS" else set()
    assert set(report.groups["check"]) >= mean | {"Spread", "Surprises"}
    assert ("median" in "".join(report.not_checked["why"])) is (name == "BoxCoxTLSS")
    json.dumps(report.to_json(), allow_nan=False)


def test_a_model_of_classes_gives_a_report_without_lines():
    kind = np.random.default_rng(1).choice(list("abc"), N)
    family = sg.MultinomialLSS(("a", "b", "c"), reference="a")
    model = sg.SuperLSS(family, *family.all_odds(sg.cat("day"))).fit_reml(X, kind)
    report = model.report(X, kind, clusters=False, **LIMITS)
    assert report.findings.empty and "classes" in report.not_checked["why"].iloc[0]
    assert "What moves the predictions" in [title for title, *_ in report._pictures]


def test_a_splice_is_refused_by_name():
    with pytest.raises(NotImplementedError, match="splice.body_.report"):
        sg.Splice.report(None, X, COUNT)


# The page


def _numbers(text):
    """Every number written in ``text``, as a float and the digits it is rounded to."""
    found = re.findall(r"(?<![\w.#&])\d[\d,]*\.?\d*(?:e[+-]?\d+)?", text)
    return {one.rstrip(",.") for one in found}


@pytest.fixture(scope="module")
def whole(tmp_path_factory):
    rows = X[NEW].reset_index(drop=True).assign(secret=[f"id-{i}" for i in range(NEW.sum())])
    offset = np.log(OPEN[NEW])
    report = held().report(
        rows,
        TOTAL[NEW],
        offset=offset,
        exposure=OPEN[NEW],
        against=held(),
        clusters="date",
        rows=[3],
        **LIMITS,
    )
    path = report.save(tmp_path_factory.mktemp("report") / "report.html", title="A <new> model")
    return report, path


def test_every_number_on_the_page_is_in_the_json(whole):
    report, path = whole
    page, block = path.read_text(encoding="utf-8").split('<script type="application/json"')
    numbers = json.loads(block.split(">", 1)[1].split("</script>")[0])
    assert numbers == json.loads(json.dumps(report.to_json(), allow_nan=False))
    body = re.sub(r"<style>.*?</style>|<svg.*?</svg>|<summary>.*?</summary>", "", page, flags=re.S)
    seen = _numbers(html.unescape(re.sub(r"<[^>]*>", " ", body)).replace("−", "-"))
    values, texts = [], []

    def walk(one):
        if isinstance(one, dict | list):
            for each in one.values() if isinstance(one, dict) else one:
                walk(each)
        elif isinstance(one, str):
            texts.append(one.replace("−", "-"))
        elif one is not None:
            values.append(abs(float(one)))

    walk(numbers)
    written, held_values = _numbers(" ".join(texts)), np.array(values)
    for one in seen - written - {"95", "1,000"}:  # The range's own level, and "over +1,000".
        value = float(one.replace(",", ""))
        digits = len(one.split("e")[0].split(".")[1]) if "." in one else 0
        half = 0.5 * 10.0**-digits * 10.0 ** (int(one.split("e")[1]) if "e" in one else 0)
        assert np.abs(held_values - value).min() <= half * (1 + 1e-9), one


def test_the_page_needs_nothing_else_and_names_nobody(whole):
    report, path = whole
    page = path.read_text(encoding="utf-8")
    assert page.count("<script") == 1 and "id-" not in page and str(path.parent) not in page
    assert not re.search(
        r"(?:https?:)?//(?!www\.w3\.org)[a-z]+\.", re.sub(r'src="data[^"]*"', "", page)
    )
    assert "<title>A &lt;new&gt; model</title>" in page and "<new>" not in page
    assert "<h2>Row 3</h2>" in page and report.to_json()["sections"]["Row 3"]["rows"]
    titles = re.findall(r"<h2>([^<]*)</h2>", page)
    assert titles[:3] == ["Held by choice", "What this report is about", "Every group"]
    assert "Spread and shape" in titles and "Against the current model" in titles
    assert report._repr_html_().count("<svg") == len(report.findings)
    assert len(repr(report)) < 20_000


def test_without_limits_there_is_no_bar_and_no_answer(no_pictures):
    page = glm().report(X[NEW], COUNT[NEW], clusters=False)._repr_html_()
    assert "<svg" not in page and "Against your limit" not in page


def test_the_page_keeps_the_hundred_groups_furthest_off(no_pictures, tmp_path):
    rows = X.assign(many=[f"s{i % 150:03d}" for i in range(N)])
    model = sg.SuperGLM(family="poisson", terms=[sg.re("many")]).fit_reml(rows, COUNT)
    report = model.report(rows, COUNT, clusters=False)
    page = report.save(tmp_path / "report.html").read_text(encoding="utf-8")
    spread = page.split("<details>")[3]
    assert "the 100 furthest off of 161 groups" in spread and spread.count("<tr>") == 101
    kept = re.findall(r"many (s\d+)", spread)
    assert kept == sorted(kept)


def test_over_a_hundred_groups_the_page_keeps_wide_misses_before_tight_ones(no_pictures, tmp_path):
    report = glm().report(X[NEW], COUNT[NEW], clusters=False)
    low = np.r_[1.0, np.full(119, -2.0), np.full(20, -30.0), np.nan]
    high = np.r_[9.0, np.full(119, 2.0), np.full(20, 90.0), np.nan]
    names = [f"g{i}" for i in range(len(low))]
    groups = pd.DataFrame({"group": names, "low": low, "high": high})
    groups = groups.assign(kind="input", input="", check="Averages", rows=1, unit="%")
    groups = groups.assign(found=1.0, due=1.0, size=(low + high) / 2, low_side=np.nan)
    report = dataclasses.replace(report, groups=groups)
    table = report.save(tmp_path / "report.html").read_text(encoding="utf-8").split("<details>")[1]
    kept = re.findall(r"</i>g(\d+)<", table)
    assert len(kept) == 100 and {"0", *map(str, range(120, 140))} <= set(kept)


def test_a_group_without_a_range_has_no_dot(no_pictures, tmp_path):
    report = glm().report(X[NEW], COUNT[NEW], clusters=np.zeros(NEW.sum()))
    page = report.save(tmp_path / "report.html").read_text(encoding="utf-8")
    assert page.count("no range") == page.count('<i class="none">') == len(report.groups)


def test_the_page_says_how_often_a_right_model_has_a_filled_dot(no_pictures, tmp_path):
    """One 5% for averages over all rows, inputs and predictions, and one for each chance."""
    for terms in (TERMS, []):
        model = sg.SuperGLM(family="poisson", terms=terms).fit(X, COUNT)
        report = model.report(X, COUNT, clusters=False)
        counts = report.groups["check"].value_counts()
        averages, checks = counts["Averages"] + counts["By prediction"], len(counts) - 1
        assert f"shared by {averages} groups" in report.about["luck"]
        assert f"at most about {5 * checks} reports in 100" in report.about["luck"]
    page = report.save(tmp_path / "report.html").read_text(encoding="utf-8")
    assert report.about["luck"] in page and "Averages: 1 group<" in page


def test_the_page_counts_the_groups_that_share_the_averages_five_percent(no_pictures):
    """A group of too few rows has no range, so it takes no share; a chance check divides by all."""
    rows = X.assign(team=np.r_[list("aabbcc"), np.resize(["d", "e"], N - 6)])
    yes = np.r_[[0.0, 1.0] * 3, NOISE[6:] > 0.5]
    for y, family, said in ((yes, "binomial", "{} groups"), (COUNT, "poisson", "{} to {} groups")):
        model = sg.SuperGLM(family=family, terms=[sg.cat("team")], selection_penalty=0.0)
        report = model.fit(rows, y).report(rows, y, clusters=False)
        averages = report.groups[report.groups["unit"] != "in 100"]
        with_range = averages["low"].notna().sum()
        assert 0 < with_range < len(averages)
        assert f"shared by {said.format(with_range, len(averages))}," in report.about["luck"]


@pytest.mark.parametrize("make", [glm, lss, no_terms])
def test_the_pictures_are_drawn_without_pyplot(make, monkeypatch):
    """pyplot's current figure and windows are shared with whoever plots on another thread."""

    def refuse(*_, **__):
        raise RuntimeError("pyplot was asked for a figure")

    monkeypatch.setattr(plt, "figure", refuse)
    monkeypatch.setattr(plt, "subplots", refuse)
    model = make()
    report = model.report(X[NEW], COUNT[NEW], against=flat("poisson"), clusters="date", rows=[3])
    assert report.not_checked.empty
    drawn = [title for title, _, body, _ in report._pictures if "<img" in body]
    assert drawn == [
        "Spread and shape",
        "What moves the predictions",
        "Each input's effect",
        "Against the current model",
        "Row 3",
    ]
    with pytest.raises(RuntimeError, match="pyplot was asked"):  # Outside a report it still is.
        model.plot()


def test_a_report_is_drawn_while_nobody_else_changes_matplotlibs_settings():
    """Two that overlap draw each other's fonts, and can leave them set for good."""
    styled = threading.Event()

    def style():
        with matplotlib_context():
            styled.set()

    other = threading.Thread(target=style)
    with off_screen():
        other.start()
        assert not styled.wait(0.3)
    assert styled.wait(60)
    other.join()


def test_a_table_that_draws_no_html_is_written_as_text(monkeypatch):
    monkeypatch.setattr("superglm.inference.summary.ModelSummary._repr_html_", lambda self: None)
    page = {title: body for title, _, body, _ in glm().report(X[NEW], COUNT[NEW])._pictures}
    assert page["Table of terms"].startswith("<pre>") and "hour" in page["Table of terms"]


def test_what_moves_the_predictions_is_drawn_from_some_rows_of_a_large_table(monkeypatch):
    monkeypatch.setattr(built, "_MOST_DRAWN", 50)
    report = glm().report(X[NEW], COUNT[NEW], clusters=False)
    notes = {title: note for title, note, _, _ in report._pictures}
    assert notes["What moves the predictions"] == "50 of the 600 rows, drawn at random."
    assert group(report, "Averages", "All rows")["rows"] == NEW.sum()


def test_rows_and_limits_that_mean_nothing_are_refused():
    with pytest.raises(ValueError, match="positions in X, 0 to 599"):
        glm().report(X[NEW], COUNT[NEW], rows=[600])
    with pytest.raises(ValueError, match="above 0"):
        glm().report(X[NEW], COUNT[NEW], average_limit=0.0)
    with pytest.raises(ValueError, match="required columns: .'missing'"):
        glm().report(X[NEW], COUNT[NEW], exposure="missing")
    for model, given in ((glm(), {"offset": 0.5}), (lss(), {"offsets": {"mean": None}})):
        with pytest.raises(ValueError, match="offset"):
            model.report(X[NEW], COUNT[NEW], **given)


def test_polars_rows_give_the_same_report(no_pictures):
    one = glm().report(X[NEW], COUNT[NEW], clusters="date", **LIMITS)
    two = glm().report(pl.from_pandas(X[NEW]), COUNT[NEW], clusters="date", **LIMITS)
    pd.testing.assert_frame_equal(one.groups, two.groups)
    assert one.about["about"] == two.about["about"]
