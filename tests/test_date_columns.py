"""Date columns under numeric terms read as seconds since 1970-01-01 across storage formats, views, and saved models (reference: plain seconds)."""

import dataclasses
import lzma
import pickle
from functools import cache, partial
from itertools import product
from numbers import Real
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest

import superglm as sg
import superglm.editor as ed
from superglm.distributional import NegativeBinomialLS
from superglm.editor.checks import check_body
from superglm.editor.evaluation import default_metrics_dataset
from superglm.editor.explain import Inputs, glm_payload, risk_row
from superglm.editor.interaction_view import interaction_views
from superglm.editor.lss.panel import distribution_panel_payload
from superglm.editor.lss.risk import risk_payload
from superglm.editor.payloads import session_payload
from superglm.editor.splice import panel as splice_panel
from superglm.editor.splice import risk as splice_risk
from superglm.plotting.comparison import _build_term_comparison_data

from .test_missing_level import in_turn, model, warned

N, ENGINES = 300, ("glm", "lss")
_R = np.random.default_rng(7)
START, BORN = (
    pd.Series(pd.Timestamp(first) + pd.to_timedelta(_R.integers(0, days, N), unit="D"))
    for first, days in (("2015-01-01", 3650), ("1950-01-01", 18250))
)
REST = pd.DataFrame({"age": _R.uniform(18, 80, N), "area": _R.choice(list("abc"), N)})
_T = (START - START.min()).dt.days.to_numpy() / 1000
_LOG = 0.4 + 0.6 * np.sin(2 * _T) + 0.01 * (REST.age.to_numpy() - 50)
Y = _R.poisson(np.exp(_LOG) * _R.gamma(2.0, 0.5, N)).astype(float)
AMOUNT = np.exp(6 + _LOG + _R.normal(0, 1, N))
HELD = {
    "numbers": lambda day: day.astype("datetime64[s]").astype("int64").astype(float),
    **{
        unit: lambda day, to=f"datetime64[{unit}]": day.astype(to)
        for unit in ("s", "ms", "us", "ns")
    },
    "date objects": lambda day: day.dt.date,
    "Timestamps": lambda day: day.astype(object),
    "Arrow days": lambda day: day.dt.date.astype(pd.ArrowDtype(pa.date32())),
    "Arrow ns": lambda day: day.astype("datetime64[ns]").astype(pd.ArrowDtype(pa.timestamp("ns"))),
    "Polars days": lambda day: pl.from_pandas(day).cast(pl.Date),
    "Polars ms": lambda day: pl.from_pandas(day).cast(pl.Datetime("ms")),
}
COUNTS = {"counts": lambda day: day.astype("datetime64[us]").astype("int64").astype(float)}


def rows(how, **days):
    """Return the synthetic book with ``start`` and ``born`` stored as ``how``; keyword arguments override columns."""
    hold = (HELD | COUNTS)[how]
    dates = {name: hold(day) for name, day in ({"start": START, "born": BORN} | days).items()}
    if how.startswith("Polars"):
        return pl.from_pandas(REST).with_columns(**dates)
    return REST.assign(**dates)


CAP = partial(sg.Constraint.fit.cap, 0.98, 1.02)
RULE = sg.Constraint.fit.increasing.with_interactions
MENDED = sg.Constraint.postfit.increasing


def terms(kind):
    start, born, age = sg.s("start", k=5), sg.term("born", sg.Numeric()), sg.s("age", k=5)
    ruled, slope = sg.s("start", k=5, constraint=RULE), sg.term("age", sg.Numeric())
    area = sg.cat("area")
    smooth = sg.FactorSmooth("start", group="area", k=5, unseen="population")
    return {
        "curve by area": [start, born, area, sg.interaction(start, area)],
        "slope along a curve": [age, born, sg.interaction(age, born)],
        "broken line": [sg.term("start", sg.Piecewise(2)), sg.term("born", sg.Polynomial(2))],
        "smooth by area": [born, sg.interaction(smooth)],
        "one curve": [start, born, area],
        "a rule on a pair": [ruled, slope, sg.interaction(ruled, slope)],
        "a repair": [sg.s("start", k=5, constraint=MENDED), area],
        "one slope": [born],
    }[kind]


KINDS = "curve by area", "slope along a curve", "broken line", "smooth by area"


def built(engine, declared, **options):
    if engine == "glm":
        return model(*declared, **options)
    if engine == "splice":
        return sg.Splice(sg.GammaLS(), threshold=float(np.median(AMOUNT)), terms=declared)
    family = NegativeBinomialLS()
    return sg.SuperLSS(family, family.mean(*declared), family.theta(), **options)


@cache
def fitted(engine, kind, how, discrete=False):
    declared = built(engine, terms(kind), **({"discrete": True} if discrete else {}))
    return declared.fit_reml(rows(how), AMOUNT if engine == "splice" else Y)


def close(ours, hand):
    np.testing.assert_allclose(np.asarray(ours), np.asarray(hand), rtol=1e-9)


@in_turn(
    "kind, engine, discrete, how", product(KINDS, ENGINES), [True, False], ["ns", "Polars days"]
)
def test_a_day_is_one_number_whatever_holds_it(kind, engine, discrete, how):
    """Fitting or predicting on dates in any supported container or unit matches plain seconds, otherwise changing file format silently changes predictions."""
    hand = fitted(engine, kind, "numbers", discrete).predict(rows("numbers"))
    close(fitted(engine, kind, how, discrete).predict(rows("us")), hand)
    reopened = pickle.loads(pickle.dumps(fitted(engine, kind, "us", discrete)))
    for held in HELD:
        close(reopened.predict(rows(held)), hand)


@pytest.mark.pins_behaviour
@in_turn("engine, how", ENGINES, ["date objects", "us"])
def test_a_factor_of_dates_crossed_with_a_curve_keeps_them_as_labels(engine, how):
    """Pins that date columns used as categorical labels keep their level encoding rather than converting to seconds (reference: string labels)."""
    days = REST.area.map({"a": START[0], "b": START[1], "c": START[2]})

    def priced(labels):
        X = REST.assign(area=labels)
        age, area = sg.s("age", k=5), sg.cat("area", base="first")
        return built(engine, [age, area, sg.interaction(age, area)]).fit_reml(X, Y).predict(X)

    close(priced(HELD[how](days)), priced(days.rank(method="dense").astype(str)))


ENDS = [pd.Timestamp(day) for day in ("2014-01-01", "2018-03-01", "2021-09-01", "2030-01-01")]


@pytest.mark.parametrize("typed", ["knots", "breaks", "ends of a slope"])
def test_a_date_typed_on_a_term_is_its_place_on_the_axis(typed):
    """Explicit date knots, piecewise breaks, and numeric boundaries match their timestamps in seconds, otherwise declared knots sit at the wrong dates."""

    def priced(how, places):
        lo, *inner, hi = places
        ruled = sg.s("age", k=5, constraint=RULE)
        slope = sg.term("start", sg.Numeric(boundary=(lo, hi)))
        declared = {
            "knots": [sg.s("start", knots=inner, boundary=(lo, hi))],
            "breaks": [sg.term("start", sg.Piecewise(inner, lower=lo, upper=hi))],
            "ends of a slope": [ruled, slope, sg.interaction(ruled, slope)],
        }[typed]
        return model(*declared).fit_reml(rows(how), Y).predict(rows("s"))

    close(priced("us", ENDS), priced("s", [end.timestamp() for end in ENDS]))


@pytest.mark.parametrize("engine, how", [("glm", "us"), ("lss", "date objects")])
def test_a_break_the_fit_finds_is_the_same_day(engine, how):
    """Automatic change-point search on a date column finds the same break as plain seconds, otherwise learned piecewise breaks shift silently."""

    def priced(how):
        found = sg.term("start", sg.Piecewise([sg.change_point()]))
        book = rows(how, start=START.dt.to_period("Q").dt.start_time)  # Fewer break candidates.
        return built(engine, [found]).fit_reml(book, Y).predict(book)

    close(priced(how), priced("numbers"))


@pytest.mark.parametrize(
    "given", ["knots", "ends of a slope", "quote", "smooth's quote", "against"]
)
def test_a_count_of_another_unit_is_refused_by_the_columns_name(given):
    """Raw millisecond, microsecond, or nanosecond counts passed as numeric knots, boundaries, predictions, or cap comparators raise ``ValueError`` naming the column instead of silently shifting curves."""
    X = rows("us")
    counts = X.astype({"start": "int64"})
    lo, mid, hi = counts.start.quantile([0.0, 0.5, 1.0])

    def fit(term):
        return model(term).fit_reml(X, Y)

    asked = {
        "knots": lambda: fit(sg.s("start", knots=[mid], boundary=(lo, hi))),
        "ends of a slope": lambda: fit(sg.term("start", sg.Numeric(boundary=(lo, hi)))),
        "quote": lambda: fitted("lss", "curve by area", "us").predict(counts),
        "smooth's quote": lambda: fitted("glm", "smooth by area", "us").predict(counts),
        "against": lambda: fit(sg.s("start", constraint=CAP(against=saved()["lss"]["model"]))),
    }
    with pytest.raises(ValueError, match="'start' holds dates.*past the year 9999"):
        asked[given]()


@pytest.mark.parametrize("against", ["a model", "bands"])
def test_a_cap_against_dates_in_another_unit_is_the_same_cap(against):
    """A relativity cap against a model or interval table in another date unit produces the same constrained predictions as seconds."""

    def capped(how, its):
        if against == "a model":
            given = fitted("glm", "one curve", its)
        else:
            ends = pd.DatetimeIndex(["2015-01-01", "2018-01-01", "2025-01-01"]).as_unit(its)
            breaks = ends if how == "us" else ends.asi8
            given = pd.Series([0.99, 1.01], index=pd.IntervalIndex.from_breaks(breaks))
        fit = model(sg.s("start", k=5, constraint=CAP(against=given))).fit_reml(rows(how), Y)
        return fit.predict(rows("s"))

    close(capped("us", "ns"), capped("s", "s"))


@cache
def saved():
    path = Path(__file__).parent / "fixtures" / "saved_v0_45_0" / "dates.pkl.xz"
    with lzma.open(path, "rb") as handle:
        return pickle.load(handle)


@pytest.mark.parametrize("name", ["kept", "released", "lss"])
def test_a_model_saved_by_0_45_0_reads_its_own_unit(name):
    """A v0.45.0 ``SuperGLM`` with its retained training frame converts predictions from any date format to its fitted unit; saves without a frame warn and refuse unitless date objects."""
    fit, X, price = saved()[name]["model"], saved()["frame"], saved()[name]["prediction"]
    found, said, _ = warned(lambda: fit.predict(X))
    close(found, price)
    days = X.assign(start=X.start.dt.date, born=X.born.dt.date)
    if name == "kept":
        assert not said
        for quote in (days, *(X.astype({"start": to, "born": to}) for to in ("M8[s]", "M8[ns]"))):
            close(fit.predict(quote), price)
    else:
        assert any("'start'" in text and "no record of the unit" in text for text in said)
        with pytest.raises(ValueError, match="X column 'start'.*no record of the unit"):
            fit.predict(days)


def session(m, how):
    y = AMOUNT if isinstance(m, sg.Splice) else Y
    return ed.edit(m, train_data=(rows(how), y), with_se=False)


def edited(m, how):
    """Return the editor session offset after shifting the upper half of ``start``."""
    opened = session(m, how)
    opened.select_indices("start", list(range(100, 200)))
    opened.shift("start", 0.2)
    return opened.edited_offset()


def refitted(m, how, op, change):
    """Return ``start``'s term inference and exported Python after one staged structural refit."""
    opened = session(m, how)
    opened.stage_structural(op, "start", change)
    opened.refit_pending()
    return opened.model.term_inference("start"), opened.export_python()


def straight(m):
    """Return a linear-stretch specification over the middle of ``start`` on its fitted axis."""
    lo, hi = m._specs["start"]._lo, m._specs["start"]._hi
    return {"lo": 0.7 * lo + 0.3 * hi, "hi": 0.3 * lo + 0.7 * hi, "degree": 1}


def checked(m, how):
    opened = session(m, how)
    rows_of, both = default_metrics_dataset(opened), ["start", "born"]
    asked = (
        ("check_ae", ()),
        ("check_residuals", ()),
        ("check_residual_map", both),
        ("check_worm", ["start"]),
    )
    return [
        check_body(name, opened.model, rows_of, inputs=both, graph_inputs=at) for name, at in asked
    ]


def one_risk(m, how, row, payload):
    opened = session(m, how)
    return payload(opened, [row(opened, 3)["values"]], edited=opened.model)


def explained_risk(m, how, payload):
    """One risk from the same reference whatever the storage: the reference date is a training
    date, and the reference number is halfway between two."""
    opened = session(m, how)
    Inputs.of(opened).reference = rows(how).iloc[[5]].reset_index(drop=True)
    return payload(opened, [risk_row(opened, 3)["values"]], edited=opened.model)


_LO, _HI = (end.timestamp() for end in ENDS[1:3])


@pytest.mark.parametrize("name, term", [("released", "start"), ("lss", "mean:start")])
def test_a_saved_model_with_no_unit_takes_a_change_on_the_axis_it_is_drawn_on(name, term):
    """An editor structural change on a v0.45.0 model without a recorded unit uses the drawn raw-count axis and matches the same change in seconds on a fresh fit."""
    X, y = saved()["frame"], saved()["kept"]["model"]._fit_y_ref

    def reshaped(m, per_second):
        opened = ed.edit(m, train_data=(X, y), with_se=False)
        ends = {"lo": _LO * per_second, "hi": _HI * per_second}
        opened.stage_structural("shape", term, {**ends, "degree": 1})
        opened.refit_pending()
        return getattr(opened.model, "lss", opened.model).predict(X)

    fresh = built("lss" if name == "lss" else "glm", terms("one curve")).fit_reml(X, y)
    ours, hand = reshaped(saved()[name]["model"], 10**6), reshaped(fresh, 1)
    np.testing.assert_allclose(ours, hand, rtol=1e-6)


PAIR, SLOPE, LINE, SMOOTH = KINDS
SHOWN = {
    "terms": ("glm", PAIR, lambda m, X: [m.term_inference(n) for n in ("start", "start:area")]),
    "tables": ("glm", PAIR, lambda m, X: m.rating_table_payload(X, Y)),
    "exact tables": (
        "glm",
        PAIR,
        lambda m, X: m.rating_table_payload(X, Y, continuous_kind="ppform"),
    ),
    "slope tables": ("glm", SLOPE, lambda m, X: m.rating_table_payload(X, Y)),
    "slope plot": ("glm", SLOPE, lambda m, X: m.plot_data("age:born", X=X)),
    "plots": ("glm", PAIR, lambda m, X: m.plot_data(X=X, sample_weight=np.ones(N))),
    "two models": (
        "glm",
        PAIR,
        lambda m, X: _build_term_comparison_data(models={"a": m, "b": m}, terms=None, X=X),
    ),
    "bins": ("glm", PAIR, lambda m, X: m.discretization_impact(X, Y)),
    "knots": ("glm", PAIR, lambda m, X: m.spline_redundancy(X)),
    "new area": ("glm", SMOOTH, lambda m, X: m.predict_link(X[:5].assign(area="new"), se_fit=True)),
    "repair": ("glm", "a repair", lambda m, X: m.apply_shape_postfit(X).predict(X)),
    "law terms": (
        "lss",
        LINE,
        lambda m, X: [m.term_inference("mean", n, X_train=X) for n in ("start", "born")],
    ),
    "law plot": ("lss", SLOPE, lambda m, X: m.plot_data("term", parameter="mean", term="born")),
    "law tables": ("lss", "one curve", lambda m, X: m.rating_table_payload(X)),
    "law along age": (
        "lss",
        SLOPE,
        lambda m, X: m.risk_curves({}, "age", X_train=X, n_points=3, n_draws=20),
    ),
}
EDITED = {
    "terms": ("glm", "a rule on a pair", lambda m, how: session_payload(session(m, how))),
    "pairs": ("glm", SLOPE, lambda m, how: interaction_views(session(m, how))),
    "an edit": ("glm", "one curve", edited),
    "new knots": (
        "glm",
        "one curve",
        lambda m, how: refitted(m, how, "knots", {"count": 4, "strategy": "quantile_rows"}),
    ),
    "new shape": (
        "glm",
        "one curve",
        lambda m, how: refitted(m, how, "shape", straight(m)),
    ),
    "law terms": ("lss", "a rule on a pair", lambda m, how: session_payload(session(m, how))),
    "law panel": (
        "lss",
        PAIR,
        lambda m, how: distribution_panel_payload(
            s := session(m, how), "mean:start", edited=s.model
        ),
    ),
    "law checks": ("lss", PAIR, checked),
    "law risk": ("lss", SLOPE, lambda m, how: explained_risk(m, how, risk_payload)),
    "mean risk": ("glm", SLOPE, lambda m, how: explained_risk(m, how, glm_payload)),
    "splice panel": (
        "splice",
        "one slope",
        lambda m, how: splice_panel.panel_payload(session(m, how), "body.mean:born"),
    ),
    "splice risk": (
        "splice",
        "one slope",
        lambda m, how: one_risk(m, how, splice_risk.risk_row, splice_risk.risk_payload),
    ),
}


def said_in(value):
    """Collect every scalar number and string inside a nested payload, in traversal order."""
    if dataclasses.is_dataclass(value):
        value = [getattr(value, part.name) for part in dataclasses.fields(value)]
    elif isinstance(value, pd.DataFrame):
        value = value.reset_index().to_dict("list")
    if isinstance(value, dict):
        value = list(value.values())
    if isinstance(value, np.ndarray | list | tuple):
        return [each for part in value for each in said_in(part)]
    return [value] if isinstance(value, Real | str) else []


def both_ways(shown):
    """Pair each view with seconds and raw-count baselines, skipping views incompatible with raw-count fits."""
    left = "two models", "repair", "splice panel", "splice risk"
    pairs = product(shown, ["numbers", "counts"])
    return [(name, read) for name, read in pairs if read == "numbers" or name not in left]


def same(engine, kind, show, read):
    """Verify a view on dates matches its plain-number baseline; uses ``date`` objects on seconds fits so any skipped conversion fails."""
    dated = ("date objects",) * 2 if read == "numbers" else ("counts", "us")
    ours, hand = (
        said_in(show(fitted(engine, kind, fit), how)) for fit, how in (dated, (read, read))
    )
    texts, its_texts = ([each for each in said if isinstance(each, str)] for said in (ours, hand))
    assert texts == its_texts
    ours, hand = ([each for each in said if not isinstance(each, str)] for said in (ours, hand))
    assert len(hand) > 4
    close(ours, hand)


@pytest.mark.parametrize("shown, read", both_ways(SHOWN))
def test_a_table_or_plot_has_a_date_at_its_number(shown, read):
    """Tables, plots, term inference, and diagnostics place dates at the same axis numbers as plain seconds or raw counts."""
    engine, kind, show = SHOWN[shown]
    same(engine, kind, lambda m, how: show(m, rows(how)), read)


@pytest.mark.parametrize("shown, read", both_ways(EDITED))
def test_the_editor_has_a_date_at_its_number(shown, read):
    """Every editor panel, check, and staged refit reads date columns on the term's numeric axis."""
    same(*EDITED[shown], read)


@in_turn("kind, engine, how", KINDS, ENGINES, ["us", "date objects", "Polars ms"])
def test_a_blank_date_is_refused_by_name_and_count(kind, engine, how):
    """Blank dates without ``missing=`` raise ``ValueError`` naming the column and blank count at fit and prediction instead of reading ``-2**63`` or the minimum date."""
    column, day = ("born", BORN) if kind == SLOPE else ("start", START)
    X = rows(how, **{column: day.where(np.arange(N) % 10 > 0)})
    fit = fitted(engine, kind, "us")
    for call in (
        lambda: built(engine, terms(kind)).fit_reml(X, Y),
        lambda: fit.predict(X),
        lambda: fit.predict_link(X),
    ):
        with pytest.raises(ValueError, match=f"X column '{column}'.* 30 of 300 rows"):
            call()


WEEKS = np.array(["2024-01-01", "2024-01-08", "NaT"], dtype="datetime64[ns]")
CLAIMS = np.array([[10, 40, 12], [10, 20, 18]])  # of 100 policies each, by group and week


def weekly(third=WEEKS[2]):
    """Return 600 rows across three weeks and two groups, with ``third`` in the last week (blank by default)."""
    X = pd.DataFrame(
        {
            "week": np.tile(np.where(np.isnat(WEEKS), third, WEEKS), 200),
            "group": np.repeat(["a", "b"], 300),
        }
    )
    claims = [np.arange(100)[:, None] < by_week for by_week in CLAIMS]
    return X, np.concatenate(claims).ravel().astype(float)


@pytest.mark.parametrize("blanks", [True, False])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_nanosecond_week_is_one_label_wherever_it_is_read(engine, blanks):
    """Treat nanosecond dates as the same categorical labels across fitting, scoring, pickling and rating tables.

    If this fails, a known week is treated as unseen when scored without blanks, an interaction on
    a complete nanosecond column silently reads as zero, or rating-table weights drop to zero.
    """
    X, y = weekly() if blanks else weekly(np.datetime64("2024-01-15"))
    opted = {"missing": "level"} if blanks else {}
    week, group = sg.cat("week", base="first", **opted), sg.cat("group")
    m = built(engine, [week, group, sg.interaction(week, group)]).fit(X, y)
    m = pickle.loads(pickle.dumps(m))
    one_of_each = X.iloc[[0, 1, 2, 300, 301, 302]]
    for held in ("M8[ns]", "M8[us]", object):
        quote = one_of_each.astype({"week": held})
        np.testing.assert_allclose(m.predict(quote), CLAIMS.ravel() / 100, rtol=1e-5)
        np.testing.assert_allclose(m.predict(quote.iloc[:2]), CLAIMS[0, :2] / 100, rtol=1e-5)
    payload = m.rating_table_payload(X, y) if engine == "glm" else m.rating_table_payload(X)
    block = (payload if engine == "glm" else payload.parameters[0]).main_effects[0]
    assert [str(level)[:10] for level in block.table["week"][:2]] == ["2024-01-01", "2024-01-08"]
    assert block.table["Weight"].tolist() == [200.0, 200.0, 200.0]


def test_a_grouped_nanosecond_week_reads_the_groupings_text():
    """Match nanosecond dates against ``collapse_levels()`` groups whether or not the scored batch has blanks.

    If this fails, grouped nanosecond dates are misclassified or rejected when blanks are absent.
    """
    X, y = weekly()
    groups = {"early": ["2024-01-01"], "next": ["2024-01-08"]}
    week = sg.cat("week", grouping=sg.collapse_levels(X["week"], groups=groups), missing="level")
    m = sg.SuperGLM(terms=[week]).fit(X, y)
    np.testing.assert_allclose(m.predict(X.iloc[:3]), CLAIMS.sum(axis=0) / 200, rtol=1e-6)
    np.testing.assert_allclose(m.predict(X.iloc[:2]), CLAIMS.sum(axis=0)[:2] / 200, rtol=1e-6)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("missing", ["error", "level"])
@pytest.mark.parametrize("engine", ENGINES)
def test_a_grouping_of_closing_instants_reads_their_nanoseconds(engine, missing):
    """Pin that a grouping matches nanosecond timestamps as given during fitting and scoring.

    If this fails, month-end instants miss their group when truncated to microseconds, refusing
    the fit or routing saved-model predictions to the base level.
    """
    ends = pd.date_range("2025-02-01", periods=4, freq="MS", unit="ns") - pd.Timedelta(1, unit="ns")
    X, claims = pd.DataFrame({"month": ends.repeat(100)}), [12, 8, 28, 32]
    y = np.concatenate([np.arange(100) < n for n in claims]).astype(float)
    groups = {"early": [*map(str, ends[:2])], "late": [*map(str, ends[2:])]}
    grouping = sg.collapse_levels(X["month"], groups=groups)
    month = sg.cat("month", base="early", unseen="base", grouping=grouping, missing=missing)
    m = pickle.loads(pickle.dumps(built(engine, [month]).fit(X, y)))
    np.testing.assert_allclose(m.predict(X.iloc[::100]), [0.1, 0.1, 0.3, 0.3], rtol=1e-6)


def test_a_model_saved_with_integer_weeks_still_scores():
    """Score nanosecond date columns on saved models whose fitted levels were stored as integer counts.

    If this fails, loading an older saved model and scoring new nanosecond dates rejects known levels.
    """
    X, y = weekly()
    m = sg.SuperGLM(terms=[sg.cat("week", missing="level", base="first")]).fit(X, y)
    spec = m._specs["week"]
    older = dict(zip(spec._levels, [*WEEKS[:2].astype(np.int64).tolist(), spec._levels[-1]]))
    spec._levels = [older[level] for level in spec._levels]
    spec._non_base = [older[level] for level in spec._non_base]
    spec._base_level = older[spec._base_level]
    m = pickle.loads(pickle.dumps(m))
    for quote in (X.iloc[:3], X.iloc[:2]):
        wanted = CLAIMS.sum(axis=0)[: len(quote)] / 200
        np.testing.assert_allclose(m.predict(quote), wanted, rtol=1e-6)


@pytest.mark.parametrize("engine", ENGINES)
def test_a_nanosecond_random_effect_shrinks_each_week_by_its_own_claims(engine):
    """Keep each nanosecond week's shrunk random effect when scoring after pickle.

    If this fails, known nanosecond weeks fall back to the population effect instead of solving
    their own score equations ``claims - 200 exp(a + b) = 4 b`` with ``sum(b) = 0``.
    """
    X, y = weekly(np.datetime64("2024-01-15"))
    week = sg.re("week", lambda_policy=sg.LambdaPolicy.fixed(4.0))
    m = pickle.loads(pickle.dumps(built(engine, [week]).fit_reml(X, y)))
    price = m.predict(X.iloc[:3])
    effect = (CLAIMS.sum(axis=0) - 200 * price) / 4
    np.testing.assert_allclose(effect.sum(), 0.0, atol=1e-4)
    np.testing.assert_allclose(np.diff(np.log(price)), np.diff(effect), atol=1e-4)
