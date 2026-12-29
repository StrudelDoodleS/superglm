"""Regression tests for closed splines across model copies, reports, plots, and rating tables."""

import copy
import dataclasses
import functools
import importlib.util
import inspect
import pickle
import re
from collections.abc import Mapping

import matplotlib
import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import Constraint, Spline, Structure, SuperGLM
from superglm.features._spline_ranges import PolynomialRange
from superglm.features.interaction import TensorInteraction
from superglm.features.rebuild import rebased_spline, respaced_spline, shaped_spline
from superglm.types import LambdaPolicy
from tests.test_periodic_spline import N, _book, _said
from tests.test_rating_table_prediction_equivalence import _predict_from_payload

matplotlib.use("Agg")

C = Constraint.fit
WEIGHT = 0.5 + np.arange(N) % 4 / 4
PLOTLY = importlib.util.find_spec("plotly") is not None


@functools.cache
def _rows(n=None):
    """Synthetic rows (or first ``n``) with binary-fraction hours for rounding-free turn shifts."""
    X, claims, offset = _book()
    rng = np.random.default_rng(6)
    X = X[["month"]].assign(
        hour=rng.integers(1, 24 * 64 + 1, N) / 64,
        age=rng.uniform(18.0, 80.0, N),
        region=rng.choice(["North", "South", "West"], N),
    )
    X.loc[::11, "hour"] = 24.0
    amounts = rng.gamma(4.0, 0.25 * (1.5 + np.cos(np.pi * X["month"] / 6)))
    return X.iloc[:n], claims[:n], offset[:n], amounts[:n]


# -- Copies --------------------------------------------------------------------------

STORED = {
    "knots": "_explicit_knots",
    "boundary": "_explicit_boundary",
    "m": "_m_orders",
    "lambda_policy": "_lambda_policy",
    "constraint": "constraint_rules",
}


def _settings(spline):
    """Return every constructor setting stored on ``spline``."""
    held = {
        name: getattr(spline, STORED.get(name, name))
        for name in inspect.signature(type(spline)).parameters
    }
    return {name: v.tolist() if isinstance(v, np.ndarray) else v for name, v in held.items()}


def _source(**changes):
    """Return a closed spline with every option moved away from its default."""
    settings = {
        "period": 12,
        "boundary": (3, 15),
        "n_knots": 7,
        "knot_strategy": "quantile_tempered",
        "knot_alpha": 0.3,
        "penalty": "none",
        "discrete": True,
        "n_bins": 60,
        "extrapolation": "wrap",
        "constraint": C.cap(0.4, 2.5) & C.flat.within(5, 7),
        "m": (1, 2),
        "lambda_policy": {"d1": LambdaPolicy.fixed(2.0), "d2": LambdaPolicy.estimate()},
    }
    return Spline(**settings | changes)


def _model(spline):
    X, claims, _, _ = _rows(500)
    return SuperGLM(family="poisson", terms=[sg.term("month", spline)]), X[["month"]], claims


def _fitted(spline):
    model, X, claims = _model(spline)
    return model.fit_reml(X, claims)


@functools.cache
def _fitted_default():
    return _fitted(_source())


def _from_text(spline):
    _, X, claims = _model(spline)
    fitted = _fitted_default() if _settings(spline) == _settings(_source()) else _fitted(spline)
    run = {"X": X, "y": claims, "sample_weight": None, "offset": None}
    exec(fitted.to_python(), run)
    return run["model"]._specs["month"]


def _from_lss_text(spline):
    X, _, _, amounts = _rows(500)
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(sg.term("month", spline)), family.scale())
    run = {"X": X, "y": amounts, "sample_weight": None}
    exec(model.fit_reml(X, amounts).to_python(), run)
    return run["model"]._predictors[0].features["month"]


SUMMER = PolynomialRange(6, 9, 2)
COPIES = {
    "deepcopy": (copy.deepcopy, {}, set()),
    "a term": (
        lambda spline: SuperGLM(terms=[sg.term("month", spline)])._specs["month"],
        {},
        set(),
    ),
    "pickle": (
        lambda spline: pickle.loads(pickle.dumps(_fitted_default()))._specs["month"],
        {},
        set(),
    ),
    "clone": (lambda spline: _fitted_default().clone_unfitted()._specs["month"], {}, set()),
    "to_python": (_from_text, {}, set()),
    "to_python of a SuperLSS": (_from_lss_text, {}, set()),
    "rebased": (lambda spline: rebased_spline(spline, kind="cr", select=False), {}, set()),
    "respaced": (lambda spline: respaced_spline(spline, n_knots=9), {}, {"n_knots"}),
    "shaped": (
        lambda spline: shaped_spline(
            spline, [SUMMER], knots=None, boundary=spline._explicit_boundary
        ),
        {"constraint": None},
        {"polynomial_ranges"},
    ),
    "structure file": (
        lambda spline: (
            Structure.from_model(
                _fitted(
                    shaped_spline(spline, [SUMMER], knots=None, boundary=spline._explicit_boundary)
                )
            )
            .apply(_model(spline)[0])
            ._specs["month"]
        ),
        {"constraint": None},
        {"polynomial_ranges"},
    ),
    "a crossing's margin": (
        lambda spline: TensorInteraction._marginal_spec(
            _fitted(spline)._specs["month"], _rows()[0]["month"].to_numpy(), 9
        )[0],
        {"m": 2, "lambda_policy": LambdaPolicy.fixed(2.0)},
        {"n_knots", "discrete", "n_bins", "constraint", "lambda_policy"},
    ),
}


@pytest.mark.parametrize("way", list(COPIES))
def test_every_copy_keeps_every_setting(way):
    make, changes, differs = COPIES[way]
    source = _source(**changes)
    before, after = _settings(source), _settings(make(source))
    assert before["period"] == 12.0
    assert {k: v for k, v in after.items() if k not in differs} == {
        k: v for k, v in before.items() if k not in differs
    }
    for name in differs:
        assert after[name] != before[name]


# -- Reports -------------------------------------------------------------------------


def _same(a, b, at="it"):
    """Assert ``a`` and ``b`` match in text and agree within ``1e-9`` relative on floats."""
    if isinstance(b, pd.DataFrame):
        assert list(a.columns) == list(b.columns) and list(a.index) == list(b.index), at
        for column in b.columns:
            _same(a[column].to_numpy(), b[column].to_numpy(), f"{at}[{column!r}]")
    elif isinstance(b, pd.Series):
        _same(a.to_frame(), b.to_frame(), at)
    elif isinstance(b, np.ndarray) and b.dtype.kind == "f":
        size = np.nanmax(np.abs(np.where(np.isfinite(b), b, 0.0)), initial=1.0)
        np.testing.assert_allclose(a, b, rtol=1e-9, atol=1e-9 * size, err_msg=at)
    elif isinstance(b, np.ndarray | list | tuple):
        assert len(a) == len(b), at
        for i, (one, other) in enumerate(zip(a, b)):
            _same(one, other, f"{at}[{i}]")
    elif isinstance(b, Mapping):
        assert list(a) == list(b), at
        for key in b:
            _same(a[key], b[key], f"{at}[{key!r}]")
    elif dataclasses.is_dataclass(b):
        for field in dataclasses.fields(b):
            _same(getattr(a, field.name), getattr(b, field.name), f"{at}.{field.name}")
    elif isinstance(b, float):
        assert a == pytest.approx(b, rel=1e-9, abs=1e-9, nan_ok=True), at
    else:
        assert a == b, at


def _drawn(figure):
    """Extract plotted coordinates and labels from a matplotlib/plotly figure or mapping of figures."""
    if isinstance(figure, Mapping):
        return {name: _drawn(each) for name, each in figure.items()}
    if hasattr(figure, "to_plotly_json"):
        held = ("name", "x", "y", "text", "customdata")
        return [
            [np.asarray(getattr(trace, name, None)).ravel() for name in held]
            for trace in figure.data
        ]
    return [
        {
            "lines": [np.asarray(line.get_xydata(), dtype=float) for line in ax.lines],
            "areas": [path.vertices for c in ax.collections for path in c.get_paths()],
            "words": [text.get_text() for text in ax.texts] + [ax.get_title(), ax.get_xlabel()],
        }
        for ax in figure.axes
    ]


def _workbook(write, X, path):
    write(path, X)
    return pd.read_excel(path, sheet_name=None, header=None)


def _glm_reports(model, X, path):
    """Return callables producing every SuperGLM report, table, and plot on ``X``."""
    (_, y, offset, _), weight = _rows(len(X)), WEIGHT[: len(X)]
    given = {"sample_weight": weight, "offset": offset}
    terms = ("month", "hour", "age")
    metrics = model.metrics(X, y, **given)
    tables = functools.partial(model.export_rating_tables, y=y, n_bins=30, **given)
    return {
        "predict": lambda: model.predict(X, offset=offset),
        "metrics": lambda: {
            name: getattr(metrics, name)
            for name in ("deviance", "aic", "bic", "effective_df", "leverage", "cooks_distance")
        },
        "feature_se": lambda: {name: metrics.feature_se(name) for name in terms},
        "summary": lambda: str(model.summary()),
        "relativities": lambda: model.relativities(with_se=True),
        "term_inference": lambda: {
            name: model.term_inference(name, simultaneous=True) for name in terms
        },
        "reconstruct_feature": lambda: {name: model.reconstruct_feature(name) for name in terms},
        "knot_summary": model.knot_summary,
        "design_summary": model.design_summary,
        "drop1": lambda: model.drop1(X, y, **given),
        "refit_unpenalised": lambda: model.refit_unpenalised(X, y, **given).predict(X),
        "diagnostics_data": lambda: model.diagnostics_data("actual_expected", X, y, **given),
        "term_importance": lambda: model.term_importance(X, **given),
        "term_drop_diagnostics": lambda: model.term_drop_diagnostics(X, y, **given),
        "spline_redundancy": lambda: model.spline_redundancy(X, **given),
        "discretization_impact": lambda: model.discretization_impact(X, y, n_bins=30, **given),
        "discretization_impact, exact": lambda: model.discretization_impact(
            X, y, n_bins=30, bin_strategy="exact", **given
        ),
        "rating_table_payload": lambda: model.rating_table_payload(X, y, n_bins=30, **given),
        "rating_table_payload, exact": lambda: model.rating_table_payload(
            X, y, continuous_kind="ppform", **given
        ),
        "export_rating_tables": lambda: _workbook(tables, X, path),
        "export_rating_tables, exact": lambda: _workbook(
            functools.partial(tables, continuous_kind="ppform"), X, path
        ),
        "plot_data": lambda: model.plot_data(
            X=X, sample_weight=weight, show_knots=True, show_bases=True
        ),
        "plot": lambda: _drawn(model.plot(X=X, sample_weight=weight, show_knots=True)),
        "plot, one term": lambda: _drawn(
            model.plot("month", X=X, sample_weight=weight, show_knots=True)
        ),
        "plot_diagnostics": lambda: _drawn(model.plot_diagnostics(X, y, n_sim=2, **given)),
        "plot, plotly": lambda: (
            not PLOTLY or _drawn(model.plot(X=X, sample_weight=weight, engine="plotly"))
        ),
    }


def _lss_reports(model, X, path):
    """Return callables producing every SuperLSS report, table, and plot on ``X``."""
    y, weight = _rows(len(X))[3], WEIGHT[: len(X)]
    terms = [("mean", "month"), ("mean", "age"), ("scale", "hour")]
    return {
        "predict_parameters": lambda: model.predict_parameters(X),
        "predict_quantile": lambda: model.predict_quantile(X, 0.9),
        "residuals": lambda: model.residuals(X, y, sample_weight=weight),
        "summary": lambda: model.summary(X_train=X),
        "term_inference": lambda: [model.term_inference(*term, X_train=X) for term in terms],
        "term_test": lambda: [model.term_test(*term, X_train=X) for term in terms],
        "rating_table_payload": lambda: model.rating_table_payload(X, sample_weight=weight),
        "export_rating_tables": lambda: _workbook(
            functools.partial(model.export_rating_tables, sample_weight=weight), X, path
        ),
        "plot": lambda: _drawn(model.plot(X_train=X)),
        "plot, plotly": lambda: not PLOTLY or _drawn(model.plot(engine="plotly", X_train=X)),
    }


def _glm(X, day, discrete):
    _, y, offset, _ = _rows(len(X))
    terms = [sg.s("month", period=12, extrapolation="wrap"), sg.term("hour", day), sg.s("age")]
    model = SuperGLM(family="poisson", terms=[*terms, sg.cat("region")], discrete=discrete)
    return model.fit_reml(X, y, sample_weight=WEIGHT[: len(X)], offset=offset)


def _lss(X, day, discrete):
    family = sg.GammaLS()
    month = sg.s("month", period=12, extrapolation="wrap")
    model = sg.SuperLSS(
        family,
        family.mean(month, sg.s("age"), sg.cat("region")),
        family.scale(sg.term("hour", day)),
        discrete=discrete,
    )
    return model.fit_reml(X, _rows(len(X))[3], sample_weight=WEIGHT[: len(X)])


def _counted_on(X):
    turn = np.random.default_rng(7).integers(-3, 10, (2, len(X)))
    return X.assign(month=X["month"] + 12.0 * turn[0], hour=X["hour"] + 24.0 * turn[1])


# Reports that refit, search or plot; run on unbinned (discrete=False) fits only.
RENDERED_ONCE = {
    *("drop1", "refit_unpenalised", "term_drop_diagnostics", "spline_redundancy"),
    *("discretization_impact, exact", "export_rating_tables", "export_rating_tables, exact"),
    *("plot", "plot, one term", "plot_diagnostics", "plot, plotly"),
}
MONTHS_ON = _counted_on, {}, lambda X: X
DAY_CUT = (
    lambda X: X,
    {"boundary": (6, 30)},
    lambda X: X.assign(hour=np.where(X["hour"] < 6, X["hour"] + 24, X["hour"])),
)


@pytest.mark.parametrize(
    "other, day, first, fit, reports, discrete",
    [
        (*MONTHS_ON, _glm, _glm_reports, False),
        (*DAY_CUT, _glm, _glm_reports, True),
        (*DAY_CUT, _lss, _lss_reports, False),
        (*MONTHS_ON, _lss, _lss_reports, True),
    ],
    ids=[
        "months 1 to 120-glm-exact",
        "a day cut at 6-glm-discrete",
        "a day cut at 6-lss-exact",
        "months 1 to 120-lss-discrete",
    ],
)
def test_every_report_reads_the_column_round_the_circle(
    other, day, first, fit, reports, discrete, tmp_path
):
    """Every summary, diagnostic, table, and plot agrees whether inputs lie inside one turn or span several."""
    day = Spline(period=24, extrapolation="wrap", **day)
    X = _rows(250)[0]
    beyond, inside = (
        reports(fit(rows, copy.deepcopy(day), discrete), rows, tmp_path / f"{i}.xlsx")
        for i, rows in enumerate((other(X), first(X)))
    )
    wrong = {}
    for name in [name for name in inside if not (discrete and name in RENDERED_ONCE)]:
        try:
            expected = inside[name]()
            assert expected is not None
            _same(beyond[name](), expected)
        except Exception as error:
            wrong[name] = f"{type(error).__name__}: {error}"[:300]
    assert not wrong, "\n".join(f"{name}: {why}" for name, why in wrong.items())


# -- Tables --------------------------------------------------------------------------


@functools.cache
def _months_by_region():
    """Return a fitted Poisson model on multi-year months (-36..120) and regions with its data."""
    X, y, _, _ = _rows()
    X = _counted_on(X)[["month", "region"]]
    month = sg.s("month", period=12, extrapolation="wrap")
    model = SuperGLM(family="poisson", terms=[month, sg.cat("region")])
    return model.fit_reml(X, y, sample_weight=WEIGHT), X, y


@pytest.mark.parametrize("kind", ["binned", "ppform"])
def test_a_table_rated_by_hand_is_the_prediction(kind, tmp_path):
    """Rating from binned or ppform tables after wrapping by whole turns matches ``predict()`` and sums weights."""
    model, X, y = _months_by_region()
    given = {"y": y, "sample_weight": WEIGHT, "continuous_kind": kind}
    payload = model.rating_table_payload(X, **given)
    month = X["month"] - 12 * np.ceil(X["month"] / 12 - 1)
    rated = _predict_from_payload(payload, X.assign(month=month))
    np.testing.assert_allclose(rated, model.predict(X), rtol=1e-12)

    table = payload.main_effects[0].table
    by_month = np.bincount(month.astype(int), WEIGHT)[1:]
    if kind == "binned":
        assert list(table["month"]) == [f"[{m}.0, {m + 1}.0)" for m in range(1, 13)]
        np.testing.assert_allclose(table["Weight"], by_month, rtol=1e-12)
    else:  # Each integer month is a knot, so every row holds the month it starts at.
        assert list(table["month"]) == [f"[{m}.0, {m + 1}.0)" for m in range(13)]
        np.testing.assert_allclose(table["Weight"], [0, *by_month], rtol=1e-12)
    model.export_rating_tables(tmp_path / "book.xlsx", X, **given)
    sheets = pd.read_excel(tmp_path / "book.xlsx", sheet_name=None, header=None)
    words = " ".join(str(v) for sheet in sheets.values() for v in sheet.to_numpy().ravel())
    assert re.search(r"bring month (inside the rows )?by whole turns", words)


def test_the_pieces_of_the_exact_table_meet_at_the_join():
    """The final ppform row repeats piece 0 one turn on, matching value, slope, and curvature across the join."""
    model, X, y = _months_by_region()
    table = model.rating_table_payload(X, y, continuous_kind="ppform").main_effects[0].table
    a, b, c, d = table[["a", "b", "c", "d"]].to_numpy().T
    np.testing.assert_array_equal([a[-1], b[-1], c[-1], d[-1]], [a[0], b[0], c[0], d[0]])
    for end, start, size in (
        (a[-2] + b[-2] + c[-2] + d[-2], a[0], np.abs(a).max()),
        (b[-2] + 2 * c[-2] + 3 * d[-2], b[0], np.abs(b).max()),
        (2 * c[-2] + 6 * d[-2], 2 * c[0], 2 * np.abs(c).max()),
    ):
        assert abs(end - start) < 1e-9 * size


def _bands(keys):
    """Parse ``[lower, upper)`` band keys into arrays of lower and upper bounds."""
    ends = [re.fullmatch(r"\[(\S+), (\S+)\)", key).groups() for key in keys]
    return np.array(ends, dtype=float).T


@pytest.mark.parametrize(
    "period, first, extrapolation",
    [(12, 1, "clip"), (12, 1, "error"), (12, 0, "error")]
    + [(7, 1, "clip"), (7, 0, "error"), (24, 0, "clip")],
)
def test_each_whole_number_has_the_row_that_starts_at_it(period, first, extrapolation):
    """Whole-number cyclic columns starting at 0 or 1 get an exact step row per integer in both table kinds."""
    n = 600
    y = _rows(n)[1]
    x = np.random.default_rng(1).integers(first, first + period, n).astype(float)
    X = pd.DataFrame({"x": x})
    curve = Spline(period=period, k=period, extrapolation=extrapolation)
    model = SuperGLM(family="poisson", features={"x": curve}).fit_reml(X, y)
    each = np.arange(first, first + period)
    predicted = model.predict(pd.DataFrame({"x": each.astype(float)}))
    for kind in ("binned", "ppform"):
        payload = model.rating_table_payload(X, y, continuous_kind=kind)
        block = payload.main_effects[0]
        lower, upper = _bands(block.table["x"])
        assert ("error" in block.note) == (extrapolation == "error")
        at = np.searchsorted(lower, each, side="right") - 1
        np.testing.assert_array_equal(lower[at], each)
        np.testing.assert_allclose(
            payload.base_relativity * block.table["Relativity"].to_numpy()[at],
            predicted,
            rtol=1e-12,
        )
        np.testing.assert_array_equal(
            block.table["Weight"].to_numpy()[at], np.bincount(x.astype(int))[first:]
        )
        np.testing.assert_array_equal(upper[:-1], lower[1:])


@functools.cache
def _join_band_model(period, rounding):
    X, y, _, _ = _rows()
    X, y = X.iloc[:600], y[:600]
    x = period * (
        1.0 - X["age"].rank(pct=True).to_numpy()
    )  # Values from 0 up to just below one turn.
    x = np.ceil(x) if rounding else x
    X = pd.DataFrame({"x": x + (x == 0) * period if rounding else x})
    model = SuperGLM(family="poisson", features={"x": Spline(period=period)}).fit_reml(X, y)
    return model, X, y


@pytest.mark.parametrize("strategy", ["exposure_quantile", "uniform", "winsorized", "exact"])
@pytest.mark.parametrize("period, rounding", [(24, 0.0), (366, 1.0)], ids=["hours", "days"])
def test_the_join_takes_no_band_of_its_own(period, rounding, strategy):
    """When distinct values exceed ``n_bins``, no empty join-only band is emitted and bands span exactly one turn."""
    model, X, y = _join_band_model(period, rounding)
    payload = model.rating_table_payload(X, y, n_bins=12, bin_strategy=strategy)
    table = payload.main_effects[0].table
    lower, upper = _bands(table["x"])
    assert len(table) <= 12 and table["Weight"].min() > 0.0
    assert upper[-1] == lower[0] + period
    np.testing.assert_array_equal(upper[:-1], lower[1:])


@functools.cache
def _unobserved_month_model(seen):
    X, y, offset, _ = _rows()
    X, y, offset = X.iloc[:1200], y[:1200], offset[:1200]
    rows = X["month"].isin(seen).to_numpy()
    X, y = X.loc[rows, ["month", "region"]], y[rows]
    month, region = sg.s("month", period=12), sg.cat("region")
    model = SuperGLM(family="poisson", terms=[month, region, sg.interaction(month, region)])
    model.fit_reml(X, y, offset=offset[rows])
    return model, X, y


@pytest.mark.parametrize("strategy", ["exposure_quantile", "exact"])
@pytest.mark.parametrize(
    "seen", [(1, 2, 3, 4, 5, 6), (2, 3, 5, 6, 7, 9, 10, 11)], ids=["half a year", "with gaps"]
)
def test_a_month_without_rows_has_the_curves_own_factor(seen, strategy):
    """Unobserved months still get their own main and interaction rating rows using the fitted curve's value."""
    model, X, y = _unobserved_month_model(seen)
    payload = model.rating_table_payload(X, y, bin_strategy=strategy, band_se=1e-6)
    assert list(payload.main_effects[0].table["month"]) == [
        f"[{m}.0, {m + 1}.0)" for m in range(1, 13)
    ]
    every = pd.DataFrame(
        {"month": np.repeat(np.arange(1.0, 13.0), 3), "region": ["North", "South", "West"] * 12}
    )
    by_hand = _predict_from_payload(
        payload, every, per_unit_offsets={"Offset Multiplier": np.ones(len(every))}
    )
    np.testing.assert_allclose(by_hand, model.predict(every), rtol=1e-12)


def test_exact_bands_share_months_that_are_alike():
    model, X, y = _months_by_region()
    given = {"sample_weight": WEIGHT, "bin_strategy": "exact"}
    apart, shared = (
        model.rating_table_payload(X, y, **given, band_se=100.0, band_max_error=error)
        for error in (1e-9, 0.1)
    )
    assert len(apart.main_effects[0].table) == 12
    assert 2 < len(shared.main_effects[0].table) < 10


def test_a_part_of_the_day_without_rows_is_named_beside_the_bands():
    X, y, _, _ = _rows()
    X, y = X.iloc[:600], y[:600]
    open_hours = 8.0 + X["hour"] / 24.0 * 10.0
    region = sg.cat("region")
    for hour, said in (("hour", "bring hour"), ("open", "between 18 and 32.0")):
        curve = sg.s(hour, period=24)
        model = SuperGLM(family="poisson", terms=[curve, region, sg.interaction(curve, region)])
        rows = X.assign(open=open_hours)
        payload = model.fit_reml(rows, y).rating_table_payload(rows, y, n_bins=20)
        for note in (payload.main_effects[0].note, payload.interactions[0].note):
            assert said in note and ("no row" in note) == (hour == "open")


def test_a_day_cut_at_6_is_drawn_and_weighed_from_6_to_30():
    """With ``boundary=(6, 30)``, hours 0..6 map to 24..30 in plots and tables while hour 6 stays at 6."""
    X, y, offset, _ = _rows()
    model = SuperGLM(family="poisson", terms=[sg.s("hour", period=24, boundary=(6, 30))])
    model.fit_reml(X, y, sample_weight=WEIGHT, offset=offset)
    early = (X["hour"] < 6) | (X["hour"] == 24)
    drawn = model.plot_data(X=X, sample_weight=WEIGHT)["terms"][0]
    x = drawn["effect"]["x"].to_numpy()
    assert (x[0], x[-1]) == (6.0, 30.0)
    for kind in ("binned", "ppform"):
        payload = model.rating_table_payload(X, y, sample_weight=WEIGHT, continuous_kind=kind)
        table = payload.main_effects[0].table
        low = np.array([float(re.match(r"\[([^,]+),", key)[1]) for key in table["hour"]])
        assert low.min() == 6.0
        assert table["Weight"].sum() == pytest.approx(WEIGHT.sum(), rel=1e-12)
        night = table["Weight"][low >= 24.0].sum()
        assert night <= WEIGHT[early].sum() * (1 + 1e-12)
        if kind == "ppform":
            assert night == pytest.approx(WEIGHT[early].sum(), rel=1e-12)


def test_the_exposure_strip_has_one_height_at_the_join():
    """Uniformly distributed hours produce matching exposure density at both ends of the plot strip without edge dip."""
    X, y, offset, _ = _rows()
    model = SuperGLM(family="poisson", terms=[sg.s("hour", period=24)])
    model.fit_reml(X, y, sample_weight=WEIGHT, offset=offset)
    given = {"X": X, "sample_weight": WEIGHT}
    strips = [model.plot_data(**given)["terms"][0]["density"]["density"]]
    figure = model.plot("hour", **given)
    strips.append(getattr(figure, "figure", figure).axes[1].lines[0].get_ydata())
    if PLOTLY:
        traces = model.plot(engine="plotly", **given).data
        strips.append(next(t.y for t in traces if t.name == "Exposure density"))
    for strip in map(np.asarray, strips):
        assert strip[0] == pytest.approx(strip[-1], rel=1e-12)
        assert strip[0] > 0.9 * np.median(strip)


def test_the_summary_shows_the_period():
    model, X, _ = _months_by_region()
    assert "period 12" in str(model.summary())
    assert "period 12" in model.summary()._repr_html_()
    plain = SuperGLM(family="poisson", terms=[sg.s("month")])
    _said(lambda: plain.fit(X.assign(month=X["month"] % 12), _rows()[1]))
    assert "period" not in str(plain.summary())
