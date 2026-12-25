"""Tests for blank covariate values in diagnostic checks that group rows by a column.

Reference: the same check on non-blank rows alongside manual totals on the blank rows.
"""

import numpy as np
import pytest
import scipy.spatial  # noqa: F401  (entered before scipy.stats: tests/test_import_compat.py)
from scipy import stats

import superglm as sg
from superglm.distributional import GammaLS

from .test_missing_level import NUMBER, book, model
from .test_missing_level_lss import severity
from .test_missing_level_reports import LEVEL

BLANK = pytest.mark.parametrize("column", ["age", "area"])


@pytest.fixture(scope="module")
def counts():
    X, y, _ = book()
    X["area"] = X.area.where(np.arange(len(X)) % 9 != 0, None)
    terms = NUMBER["cr"](missing="level"), sg.cat("area", missing="level")
    return model(*terms).fit_reml(X, y), X, y


@pytest.fixture(scope="module")
def amounts():
    X, _, _ = book()
    X["area"] = X.area.where(np.arange(len(X)) % 9 != 0, None)
    y, family = severity(X), GammaLS()
    area = sg.cat("area", missing="level")
    terms = NUMBER["cr"](missing="level"), area
    return sg.SuperLSS(family, family.mean(*terms), family.scale(area)).fit_reml(X, y), X, y


def test_a_check_by_a_number_column_names_its_bins_and_the_blank_rows(counts):
    """Grouping ``actual_expected_table`` or ``residual_bins`` by a column places blank rows last.

    Non-blank rating-band ratios match filtering blanks out, and the final ``(missing)`` group
    reports blank-row actual and expected totals instead of failing.
    """
    fitted, X, y = counts
    gap = X.age.isna().to_numpy()
    table = sg.actual_expected_table(fitted, X, y, X.age, n_bins=6)
    some = sg.actual_expected_table(fitted, X[~gap], y[~gap], X.age[~gap], n_bins=6)
    ends = [f"{low:g} to {high:g}" for low, high in zip(some.lo, some.hi, strict=True)]
    assert table.label == [*ends, LEVEL] and table.lo is None and table.hi is None
    np.testing.assert_allclose(table.ratio[:-1], some.ratio, rtol=1e-12)
    assert table.actual[-1] == pytest.approx(y[gap].sum())
    assert table.expected[-1] == pytest.approx(fitted.predict(X)[gap].sum())
    rows = sg.glm_residual_rows(fitted, X, y)
    bins = sg.residual_bins(rows, X.age.to_numpy()[rows.index], name="age", n_bins=6)
    assert bins.label[-1] == LEVEL and bins.n[-1] == gap.sum()
    # Label columns also place ``(missing)`` last, matching SuperLSS.
    table = sg.actual_expected_table(fitted, X, y, X.area)
    assert table.label == ["A", "B", "C", LEVEL] and table.n[-1] == X.area.isna().sum()


@BLANK
def test_a_check_of_a_superlss_by_a_column_has_the_blank_rows_last(amounts, column):
    fitted, X, y = amounts
    gap = X[column].isna().to_numpy()
    check = fitted.actual_expected(X, y, column)
    assert check.levels[-1] == LEVEL and check.n[-1] == gap.sum()
    price = fitted.predict(X)
    assert check.ratio[-1] == pytest.approx(y[gap].sum() / price[gap].sum())


@BLANK
def test_the_rows_above_an_amount_are_counted_on_the_blank_rows_too(counts, amounts, column):
    """Threshold exceedance checks (``above=``) include blank rows as the final ``(missing)`` group.

    Observed counts and summed exceedance probabilities agree with SciPy and ``predict_cdf`` in
    both ``SuperGLM`` and ``SuperLSS``.
    """
    (glm, X, claims), (lss, _, losses) = counts, amounts
    gap = X[column].isna().to_numpy()
    first = sg.actual_expected_table(glm, X, claims, X[column], above=1)
    second = lss.actual_expected(X, losses, column, above=1.5)
    for table, above, chance in (
        (first, claims > 1, stats.poisson.sf(1, glm.predict(X))),
        (second, losses > 1.5, 1.0 - lss.predict_cdf(X, 1.5)),
    ):
        assert table.n[-1] == gap.sum() and table.n.sum() == len(X)
        assert table.actual[-1] == above[gap].sum() and table.actual.sum() == above.sum()
        assert table.expected[-1] == pytest.approx(chance[gap].sum(), rel=1e-9)
    assert first.label[-1] == second.levels[-1] == LEVEL


@BLANK
def test_a_worm_by_a_column_has_a_panel_of_the_blank_rows(amounts, column):
    fitted, X, y = amounts
    gap = X[column].isna().to_numpy()
    panels = fitted.plot_data("worm", X=X, y=y, covariate=column)["panels"]
    assert panels[-1]["label"] == LEVEL and panels[-1]["interval"] is None
    assert panels[-1]["n"] == gap.sum() and sum(panel["n"] for panel in panels) == len(X)


@BLANK
def test_a_comparison_by_a_column_has_the_blank_rows_as_a_segment(counts, column):
    fitted, X, y = counts
    frame = X.assign(area2=X.area.fillna("Z"))
    other = model(sg.cat("area2")).fit(frame, y)
    segments = sg.compare(fitted, other, frame, y, by=column).by_segment
    assert segments.index[-1] == LEVEL
    assert segments.n.iloc[-1] == X[column].isna().sum() and segments.n.sum() == len(X)
    with pytest.raises(ValueError, match="clusters labels must not be missing"):
        sg.compare(fitted, other, frame, y, clusters=column)


def test_a_comparison_names_the_model_that_takes_no_blank(counts):
    fitted, X, y = counts
    seen = X.area.notna()
    old = model(sg.cat("area")).fit(X[seen], y[seen])
    for which in (None, "log"):
        for pair, name in (((fitted, old), "b"), ((old, fitted), "a")):
            with pytest.raises(ValueError, match=f"^model {name}: X column 'area' contains"):
                sg.compare(*pair, X, y, which=which)


def test_a_comparison_by_scores_or_clusters_has_the_blank_rows_too(counts, amounts):
    glm, X, y = counts
    lss, _, losses = amounts
    policy = np.arange(len(X)) // 2
    for compared in (
        sg.compare(glm, glm, X, y, which="log", by="age"),
        lss.compare(lss, X, losses, by="age", clusters=policy),
    ):
        segments = compared.by_segment
        assert segments.index[-1] == LEVEL and segments.n.sum() == len(X)


def test_a_portfolio_by_a_column_sums_its_blank_rows(amounts):
    fitted, X, _ = amounts
    segments = fitted.portfolio(X, by="area", n_draws=50).by_segment
    assert segments.segment.iloc[-1] == LEVEL and segments.n.iloc[-1] == X.area.isna().sum()


def test_a_columns_ends_and_middle_are_those_of_its_values(amounts):
    """``risk_curves`` sweeps the range of non-blank covariate values and produces finite curves.

    Blanks in the swept column do not distort evaluation endpoints or yield NaN predictions.
    """
    fitted, X, _ = amounts
    swept = fitted.risk_curves({"area": "A"}, "age", X_train=X, n_points=5, n_draws=20)
    assert (swept.x.min(), swept.x.max()) == (X.age.min(), X.age.max())
    assert np.isfinite(swept.values).all()


def test_the_spline_check_reads_the_curve_on_the_rows_with_a_value(counts):
    fitted, X, y = counts
    seen = X.age.notna()
    report = fitted.spline_redundancy(X)["age"]
    alone = fitted.spline_redundancy(X[seen])["age"]
    for name in ("support_mass", "adjacent_basis_corr", "coef_energy_penalized"):
        np.testing.assert_allclose(getattr(report, name), getattr(alone, name), rtol=1e-10)
    assert report.effective_rank == alone.effective_rank and np.sum(report.support_mass) > 0.5
    # Adjacent basis correlations cover only spline basis columns, excluding the blank level.
    assert len(report.adjacent_basis_corr) == len(report.coef_energy_penalized) - 1
