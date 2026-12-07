"""Residuals by input, the residual map and the worm plot, and the ``/report`` inputs that pick
them, against independent references: SciPy's laws, the planted truth and direct simulation."""

from __future__ import annotations

import dataclasses
import functools
import json
import threading
import urllib.error
import urllib.request
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from superglm import GammaLS, GaussianLS, SuperLSS, cat, s
from superglm.editor import checks
from superglm.editor import widget as widget_module
from superglm.editor.checks import (
    CHECK_ALPHA,
    GRAPH_ARGUMENTS,
    MAP_BINS,
    WORM_DISPLAY_POINTS,
    check_body,
    check_input_kinds,
    null_replicates,
)
from superglm.editor.errors import EditorValueError
from superglm.editor.evaluation import EvaluationDataset
from superglm.stats import (
    band_at_level,
    equal_local_levels_band,
    normal_moment_bands,
    normal_moment_levels,
    order_statistic_level,
)
from tests.test_editor_checks import (
    LAMBDA,
    SEED,
    Case,
    _ask,
    _calm_case,
    _close_widgets,
    _gamma_spec,
    _rows,
    _session,
    _validation,
)

INPUTS = ["x", "g"]


@pytest.fixture(scope="module")
def calm() -> Case:
    return _calm_case()


@pytest.fixture(scope="module")
def calm_frequency() -> tuple[Case, Case]:
    """A fit under frequency weights, read on a weighted split and on its rows repeated."""
    rng = np.random.default_rng(SEED)
    X, mean, cv = _rows(800, rng)
    y = rng.gamma(1.0 / cv**2, mean * cv**2)
    counts = rng.integers(1, 4, 800).astype(np.float64)
    lss = _gamma_spec(weight_semantics="frequency").fit(
        X.iloc[:600], y[:600], sample_weight=counts[:600], lambdas={"mean:x#wiggle": LAMBDA}
    )
    held, held_y, held_counts = X.iloc[600:].reset_index(drop=True), y[600:], counts[600:]
    repeat = np.repeat(np.arange(200), held_counts.astype(int))
    weighted = Case(lss, _validation(held, held_y, held_counts))
    duplicated = Case(lss, _validation(held.iloc[repeat].reset_index(drop=True), held_y[repeat]))
    return weighted, duplicated


def _fit_rows(X: pd.DataFrame, y: np.ndarray) -> EvaluationDataset:
    """``X`` and ``y`` as the rows the model was fitted on, whose bands keep the known level."""
    return EvaluationDataset(name="train", label="Train", X=X, y=y, source="retained_fit_data")


def _gamma_z(lss, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    """Each row's quantile residual under the fitted Gamma law, read through SciPy."""
    theta = lss.predict_parameters(X)
    mean, cv = theta["mean"].to_numpy(), theta["scale"].to_numpy()
    u = stats.gamma.cdf(y, a=1 / cv**2, scale=mean * cv**2)
    return special.ndtri(np.clip(u, 1e-12, 1 - 1e-12))


def _q_reference(values: np.ndarray) -> list[float]:
    """A group's Q-statistics read through SciPy's nulls: the mean's ``sqrt(n) mean``, the
    variance's chi-square tail on ``n - 1`` degrees as a normal score, and D'Agostino's and
    Anscombe and Glynn's tests from the rows each is stated for, 8 and 20."""
    n = len(values)
    q = (n - 1) * np.var(values, ddof=1)
    lower, upper = stats.chi2.cdf(q, n - 1), stats.chi2.sf(q, n - 1)
    variance = stats.norm.ppf(lower) if lower < upper else stats.norm.isf(upper)
    skew = stats.skewtest(values).statistic if n >= 8 else np.nan
    kurtosis = stats.kurtosistest(values).statistic if n >= 20 else np.nan
    return [np.sqrt(n) * values.mean(), variance, skew, kurtosis]


def _moment_rows(body: dict[str, Any]) -> dict[str, dict[str, int]]:
    """For each panel, how many bins each moment reads and how many of them leave the band."""
    rows = {}
    for panel in body["panels"]:
        n = np.asarray(panel["n"])
        rows[panel["name"]] = {
            "bins": int(np.count_nonzero(n >= 8)),
            **{moment: len(cells) for moment, cells in panel["outside"].items()},
        }
    return rows


# Residuals by input.


def test_residuals_flag_the_wrong_family():
    """A Gamma fitted to amounts whose tail is generalised Pareto, read on its 4,000 fitted
    rows: the skewness leaves its band in most bins of every panel, and the mean nowhere."""
    rng = np.random.default_rng(SEED)
    X, mean, _ = _rows(4_000, rng)
    shape = 0.35
    y = mean * stats.genpareto.rvs(shape, scale=1 - shape, size=4_000, random_state=rng)
    family = GammaLS()
    lss = SuperLSS(family, family.mean(s("x", k=6), cat("g")), family.scale()).fit(
        X, y, lambdas={"mean:x#wiggle": LAMBDA}
    )
    body = check_body("check_residuals", lss, _fit_rows(X, y), inputs=INPUTS)
    rows = _moment_rows(body)
    assert [panel["name"] for panel in body["panels"]] == ["predicted Mean", "x", "g"]
    for name, row in rows.items():
        assert row["skew"] > row["bins"] / 2, name
        assert row["mean"] == 0, name
    assert body["worst"] == "skew" and body["flagged"]
    json.dumps(body, allow_nan=False)


def test_residuals_flag_a_missing_scale_input():
    """The CV rises from 0.3 to 0.6 across ``x``, and the fit holds it constant: ``x``'s SD row
    leaves its band at both ends, below 1 on the left and above it on the right, and no mean
    leaves. Mutation check: an SD band scaled about the observed SD, a confidence band, holds
    every SD, and the test fails."""
    rng = np.random.default_rng(SEED + 1)
    X, mean, _ = _rows(4_000, rng)
    cv = 0.3 + 0.3 * X["x"].to_numpy()
    y = rng.gamma(1 / cv**2, mean * cv**2)
    family = GammaLS()
    lss = SuperLSS(family, family.mean(s("x", k=6), cat("g")), family.scale()).fit(
        X, y, lambdas={"mean:x#wiggle": LAMBDA}
    )
    body = check_body("check_residuals", lss, _fit_rows(X, y), inputs=INPUTS)
    x_panel = next(panel for panel in body["panels"] if panel["name"] == "x")
    outside = x_panel["outside"]["sd"]
    sd = np.asarray(x_panel["sd"])
    assert 0 in outside and 9 in outside
    assert sd[0] < x_panel["sd_lower"][0] and sd[9] > x_panel["sd_upper"][9]
    assert all(len(panel["outside"]["mean"]) == 0 for panel in body["panels"])
    # Each moment is the residuals' own, read from SciPy over the bin's rows.
    z = _gamma_z(lss, X, y)
    codes = np.searchsorted(np.asarray(x_panel["edges"])[1:-1], X["x"], side="right")
    for b in range(10):
        rows = z[codes == b]
        assert x_panel["n"][b] == len(rows)
        assert x_panel["mean"][b] == pytest.approx(rows.mean(), abs=1e-9)
        assert x_panel["sd"][b] == pytest.approx(rows.std(ddof=1), rel=1e-9)
        assert x_panel["skew"][b] == pytest.approx(stats.skew(rows), rel=1e-7, abs=1e-9)


def test_the_bands_are_the_known_moment_bands_at_bonferronis_cut(calm):
    """On the fitted rows each band is ``normal_moment_bands`` at ``CHECK_ALPHA / (2 cells)``,
    the cells every mean, SD and skewness read."""
    body = check_body("check_residuals", calm.lss, calm.train, inputs=INPUTS)
    cells = sum(
        int(
            np.count_nonzero(np.asarray(p["n"]) >= 1)
            + 2 * np.count_nonzero(np.asarray(p["n"]) >= 8)
        )
        for p in body["panels"]
    )
    assert body["cells"] == cells and body["local_level"] == CHECK_ALPHA / (2 * cells)
    assert body["level_source"] == "known"
    for panel in body["panels"]:
        band = normal_moment_bands(panel["n"], cut=body["local_level"])
        np.testing.assert_array_equal(panel["mean_half"], band.mean_half)
        np.testing.assert_array_equal(panel["skew_half"], band.skew_half)


# The residual map.


def test_map_finds_a_planted_interaction():
    """The Mean is 2.7 times higher where both ``x`` and ``w`` exceed 0.75, which an additive
    fit cannot follow: the map's four corner cells leave the band above zero, the four
    largest ``z`` of the map."""
    rng = np.random.default_rng(SEED + 2)
    n = 4_000
    X = pd.DataFrame({"x": rng.uniform(size=n), "w": rng.uniform(size=n)})
    corner = (X["x"] > 0.75) & (X["w"] > 0.75)
    mean = np.exp(1.0 + 0.6 * X["x"] + 0.6 * X["w"] + 1.0 * corner).to_numpy()
    y = rng.gamma(16.0, mean / 16.0)
    family = GammaLS()
    lss = SuperLSS(family, family.mean(s("x", k=6), s("w", k=6)), family.scale()).fit(
        X, y, lambdas={"mean:x#wiggle": LAMBDA, "mean:w#wiggle": LAMBDA}
    )
    body = check_body(
        "check_residual_map", lss, _fit_rows(X, y), inputs=["x", "w"], graph_inputs=("x", "w")
    )
    z, band = np.asarray(body["z"], dtype=np.float64), body["z_band"]
    assert band == pytest.approx(stats.norm.isf(CHECK_ALPHA / (2 * body["cells"])))
    for i in (6, 7):
        for j in (6, 7):
            assert z[i, j] > band
    largest = {divmod(int(k), z.shape[1]) for k in np.argsort(z, axis=None)[-4:]}
    assert largest == {(6, 6), (6, 7), (7, 6), (7, 7)}
    assert largest <= {tuple(cell) for cell in body["outside_cells"]}
    assert body["outside"] == len(body["outside_cells"])


def test_map_categorical_axis(calm):
    """Across ``x`` in equal-count bins, up ``g`` by level: each cell's count and mean are a
    pandas ``groupby`` of SciPy's residuals, and its ``z`` is the mean times root ``n``."""
    split = calm.train
    body = check_body("check_residual_map", calm.lss, split, inputs=INPUTS, graph_inputs=("x", "g"))
    assert body["inputs"] == ["x", "g"]
    assert body["y_edges"] is None and body["y_levels"] == ["a", "b", "c"]
    assert body["x_levels"] is None
    x = split.X["x"].to_numpy()
    np.testing.assert_allclose(
        body["x_edges"], np.quantile(x, np.linspace(0, 1, MAP_BINS[0] + 1)), rtol=1e-15
    )
    frame = pd.DataFrame(
        {
            "i": np.searchsorted(np.asarray(body["x_edges"])[1:-1], x, side="right"),
            "g": split.X["g"].to_numpy(),
            "z": _gamma_z(calm.lss, split.X, split.y),
        }
    )
    grouped = frame.groupby(["i", "g"])["z"].agg(["size", "mean"])
    for (i, level), row in grouped.iterrows():
        j = body["y_levels"].index(level)
        assert body["count"][i][j] == row["size"]
        assert body["mean"][i][j] == pytest.approx(row["mean"], abs=1e-9)
        assert body["z"][i][j] == pytest.approx(row["mean"] * np.sqrt(row["size"]), abs=1e-8)
    assert body["cells"] == len(grouped)


def test_a_map_past_its_cells_is_refused_before_its_grid_is_allocated(calm, monkeypatch):
    """``x`` in eight bins by ``g``'s three levels is 24 cells: at a bound of 24 the map
    answers, at 23 it is unavailable with a sentence naming its inputs and cells, and its
    cells are never counted. The bound is patched down, so no huge frame is built."""
    counted = []

    def cell_means(*args):
        counted.append(args)
        return cell_means_of(*args)

    cell_means_of = checks._cell_means
    monkeypatch.setattr(checks, "_cell_means", cell_means)
    ask = functools.partial(
        check_body,
        "check_residual_map",
        calm.lss,
        calm.train,
        inputs=INPUTS,
        graph_inputs=("x", "g"),
    )
    monkeypatch.setattr(checks, "MAP_MAX_CELLS", 24)
    assert ask()["available"] and len(counted) == 1
    monkeypatch.setattr(checks, "MAP_MAX_CELLS", 23)
    body = ask()
    assert not body["available"]
    assert body["reason"] == (
        "The residual map of x by g would have 24 cells, more than the 23 it can draw. "
        "Choose inputs with fewer levels."
    )
    assert len(counted) == 1


def test_a_worm_past_its_panels_is_refused_before_its_panels_are_cut(calm, monkeypatch):
    """``g``'s three levels are three panels: at a bound of three the worm answers, at two it is
    unavailable with a sentence naming its input and panels, and no panel's band is formed."""
    banded = []

    def normal_band(*args, **kwargs):
        banded.append(args)
        return normal_band_of(*args, **kwargs)

    normal_band_of = checks._normal_band
    monkeypatch.setattr(checks, "_normal_band", normal_band)
    ask = functools.partial(
        check_body, "check_worm", calm.lss, calm.train, inputs=INPUTS, graph_inputs=("g",)
    )
    monkeypatch.setattr(checks, "WORM_MAX_PANELS", 3)
    assert ask()["available"] and len(banded) == 3
    monkeypatch.setattr(checks, "WORM_MAX_PANELS", 2)
    body = ask()
    assert not body["available"]
    assert body["reason"] == (
        "The worm plot of g would have 3 panels, one per group, more than the 2 it can draw. "
        "Choose an input with fewer levels."
    )
    assert len(banded) == 3


# The worm plot.


def _simulated_fit_rows(lss, X: pd.DataFrame, rng: np.random.Generator) -> EvaluationDataset:
    """Responses drawn from the fitted Gamma law itself, read as rows of known parameters."""
    theta = lss.predict_parameters(X)
    mean, cv = theta["mean"].to_numpy(), theta["scale"].to_numpy()
    return _fit_rows(X, rng.gamma(1 / cv**2, mean * cv**2))


def test_worm_band_is_simultaneous(calm):
    """Four hundred splits of 600 rows drawn from the fitted law, each read as rows whose
    parameters are known, so every worm is a null: the share whose worm leaves its band
    anywhere lies in ``[0.02, 0.09]``. Mutation check: the library's pointwise band,
    ``1.96 sqrt(p (1 - p) / n) / phi(z)``, flags more than 0.3 of them."""
    rng = np.random.default_rng(SEED + 3)
    X = calm.train.X
    flagged = [
        check_body(
            "check_worm",
            calm.lss,
            _simulated_fit_rows(calm.lss, X, rng),
            inputs=INPUTS,
            graph_inputs=("x",),
        )["flagged"]
        for _ in range(400)
    ]
    assert 0.02 <= float(np.mean(flagged)) <= 0.09


def test_one_panel_keeps_the_exact_equal_local_levels_band():
    """One panel's band is the Q-Q plot's, at the exact local level; four panels share one
    seeded level, below one panel's own."""
    assert checks._worm_known_level((600,)) == equal_local_levels_band(600).local_level
    four = checks._worm_known_level((150, 150, 150, 150))
    assert four < equal_local_levels_band(150).local_level
    checks._worm_known_level.cache_clear()
    assert checks._worm_known_level((150, 150, 150, 150)) == four


def test_large_split_worm_sends_at_most_200_points_per_panel(calm):
    """Twenty thousand rows drawn from the fitted law, four panels of 5,000: such a null split
    sends at most 200 evenly spaced points and the 5 lowest and highest; amounts 1.4 times too
    large leave the band in every panel, and each panel still sends at most 200 of those beside
    the farthest, while its count reads every row against the band drawn at the body's level."""
    rng = np.random.default_rng(SEED + 4)
    X, _, _ = _rows(20_000, rng)
    calm_y = _simulated_fit_rows(calm.lss, X, rng).y
    calm_body = check_body(
        "check_worm", calm.lss, _fit_rows(X, calm_y), inputs=INPUTS, graph_inputs=("x",)
    )
    for panel in calm_body["panels"]:
        assert panel["n"] == 5_000
        assert len(panel["index"]) <= WORM_DISPLAY_POINTS + 2 * 5 + 2
    far = check_body(
        "check_worm", calm.lss, _fit_rows(X, 1.4 * calm_y), inputs=INPUTS, graph_inputs=("x",)
    )
    z = _gamma_z(calm.lss, X, 1.4 * calm_y)
    edges = np.quantile(X["x"], np.linspace(0, 1, 5))
    codes = np.searchsorted(edges[1:-1], X["x"], side="right")
    total = 0
    for p, panel in enumerate(far["panels"]):
        rows = np.sort(z[codes == p])
        band = band_at_level(len(rows), far["local_level"])
        leaves = (rows < special.ndtri(band.lower)) | (rows > special.ndtri(band.upper))
        assert panel["outside"] == np.count_nonzero(leaves) > WORM_DISPLAY_POINTS
        assert len(panel["index"]) <= 2 * WORM_DISPLAY_POINTS + 2 * 5 + 2
        total += panel["outside"]
    assert far["outside"] == total and far["cells"] == 20_000


def test_worm_q_statistics_read_each_moment_through_its_null(calm):
    """Each group's Q-statistics, and the overall row's, are its moments read through their
    nulls under iid N(0, 1), against SciPy (``_q_reference``), and a row is flagged when any of
    its four leaves the cut. Before, the variance, skewness and kurtosis were their asymptotic
    z, whose tails are several times too heavy at a table's cut."""
    body = check_body("check_worm", calm.lss, calm.train, inputs=INPUTS, graph_inputs=("g",))
    assert [panel["label"] for panel in body["panels"]] == ["a", "b", "c"]
    table = body["q_statistics"]
    assert [row["group"] for row in table] == ["a", "b", "c", "all"]
    z = _gamma_z(calm.lss, calm.train.X, calm.train.y)
    groups = calm.train.X["g"].to_numpy()
    for row, values in zip(table, [*(z[groups == g] for g in "abc"), z], strict=True):
        expected = _q_reference(values)
        assert row["n"] == len(values)
        np.testing.assert_allclose(
            [row[k] for k in ("mean_z", "variance_z", "skewness_z", "kurtosis_z")],
            expected,
            rtol=1e-9,
            atol=1e-8,
        )
        assert row["flagged"] == bool(np.any(np.abs(expected) > body["q_band"]))


def test_a_worm_kurtosis_past_the_pole_is_told_from_one_of_too_few_rows():
    """Two-humped residuals (a Gaussian fit that lacks an input worth 4.4 against noise 0.5)
    have a kurtosis past Anscombe and Glynn's pole in every group: the score there is -inf, so
    the page receives null, and the row names it extremely low. The row is flagged with every
    score it can show inside the cut. Before, nothing in the body told that null from one of a
    group too small to read."""
    rng = np.random.default_rng(SEED)
    n = 3_000
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n), "g": rng.choice(["a", "b", "c"], n)})
    humps = 4.4 * (rng.integers(0, 2, n) - 0.5)
    y = np.sin(2.0 * np.pi * X["x"].to_numpy()) + humps + 0.5 * rng.standard_normal(n)
    family = GaussianLS()
    lss = SuperLSS(family, family.location(s("x", k=6), cat("g")), family.scale()).fit(
        X, y, lambdas={"location:x#wiggle": LAMBDA}
    )
    body = check_body("check_worm", lss, _fit_rows(X, y), inputs=["x", "g"], graph_inputs=("g",))
    sent = json.loads(json.dumps(checks._json_clean(body)))
    shown = ("mean_z", "variance_z", "skewness_z")
    for row in sent["q_statistics"]:
        assert row["kurtosis_z"] is None and row["extreme"] == {"kurtosis_z": "low"}, row
        assert row["flagged"] and all(abs(row[k]) <= sent["q_band"] for k in shown), row


def test_a_worm_group_of_equal_residuals_names_its_variance_extreme():
    """A Validation group of 20 responses equal to their predicted location has residuals all
    zero: its variance's score is -inf, and its skewness and kurtosis are not read. JSON sends
    all three as null; the row names the variance alone extremely low, so the page puts the flag
    on the variance. Before, the page read the kurtosis's null as extremely low and the
    variance's as unread."""
    rng = np.random.default_rng(SEED)
    n = 300
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n), "g": rng.choice(["a", "b", "c"], n)})
    y = np.sin(2.0 * np.pi * X["x"].to_numpy()) + rng.standard_normal(n)
    family = GaussianLS()
    lss = SuperLSS(family, family.location(s("x", k=5), cat("g")), family.scale()).fit(
        X, y, lambdas={"location:x#wiggle": LAMBDA}
    )
    held = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 60), "g": np.repeat(["a", "b", "c"], 20)})
    location = lss.predict_parameters(held)["location"].to_numpy()
    held_y = location + rng.standard_normal(60)
    held_y[:20] = location[:20]
    body = check_body(
        "check_worm", lss, _validation(held, held_y), inputs=["x", "g"], graph_inputs=("g",)
    )
    still = json.loads(json.dumps(checks._json_clean(body)))["q_statistics"][0]
    assert still["group"] == "a" and still["n"] == 20 and still["flagged"]
    assert still["mean_z"] == 0.0
    assert [still[k] for k in ("variance_z", "skewness_z", "kurtosis_z")] == [None] * 3
    assert still["extreme"] == {"variance_z": "low"}


@pytest.mark.parametrize(("groups", "rows"), [(4, 100), (10, 100), (20, 50)])
def test_worm_q_statistics_flag_a_correct_model_in_one_split_in_twenty(groups, rows):
    """On a correct model, iid N(0, 1) residuals at the panels' sizes, some row of the worm's
    Q-statistics table is flagged in 5% of 4,000 simulated splits. The cut on the rows the model
    was fitted on is Barnard's over 999 replicates from one seed, whose level has a standard
    deviation of about 0.7% over seeds; with the simulation's own 0.34% the tolerance is three
    of their combined deviation. Before, each moment's asymptotic z against a Bonferroni cut
    flagged 6.3%, 9.5% and 13.2% of these splits (measured on 20,000 and 8,000)."""
    sizes = (rows,) * groups
    codes = np.repeat(np.arange(groups), rows)
    band = checks._q_known_band(sizes)
    draws = np.random.default_rng(SEED).standard_normal
    splits = 4_000

    def block(chosen: slice) -> np.ndarray:
        return draws((chosen.stop - chosen.start, groups * rows))

    rate = np.mean(checks._q_largest(block, splits, codes, groups) > band)
    spread = np.hypot(0.007, np.sqrt(CHECK_ALPHA * (1.0 - CHECK_ALPHA) / splits))
    assert abs(rate - CHECK_ALPHA) <= 3.0 * spread, rate


def test_worm_panels_whose_titles_agree_keep_a_row_each():
    """Panels whose edges agree to four significant figures, and a level named "all", keep a
    Q-statistics row each, of their own rows, before the overall row; interval titles carry the
    figures that tell their edges apart. Before, the rows were keyed by title: four panels
    titled "1013 to 1013" were one row of every point, and the level "all" joined the overall
    row."""
    rng = np.random.default_rng(SEED)
    n = 800
    X = pd.DataFrame(
        {
            "x": rng.uniform(0.0, 1.0, n),
            "p": 1013.0 + rng.uniform(0.0, 0.4, n),
            "h": rng.choice(["all", "other"], n),
        }
    )
    mean = np.exp(1.0 + 0.5 * np.sin(2.0 * np.pi * X["x"].to_numpy()))
    y = rng.gamma(1.0 / 0.09, mean * 0.09)
    family = GammaLS()
    lss = SuperLSS(family, family.mean(s("x", k=5), s("p", k=4), cat("h")), family.scale()).fit(
        X, y, lambdas={"mean:x#wiggle": LAMBDA, "mean:p#wiggle": LAMBDA}
    )
    by_p, by_h = (
        check_body("check_worm", lss, _fit_rows(X, y), inputs=["x", "p", "h"], graph_inputs=(name,))
        for name in ("p", "h")
    )
    for body in (by_p, by_h):
        assert [(row["group"], row["n"]) for row in body["q_statistics"]] == [
            *((panel["label"], panel["n"]) for panel in body["panels"]),
            ("all", n),
        ]
    assert [panel["label"] for panel in by_h["panels"]] == ["all", "other"]
    titles = [panel["label"] for panel in by_p["panels"]]
    assert len(set(titles)) == len(titles) == 4
    # Each printed edge is its edge correctly rounded to the figures it shows.
    for title, panel in zip(titles, by_p["panels"], strict=True):
        for printed, edge in zip(title.split(" to "), panel["interval"], strict=True):
            figures = len(printed.replace(".", "").lstrip("0"))
            assert printed == f"{edge:.{figures}g}"


def test_levels_that_print_alike_keep_an_identity_each():
    """An input holding the levels ``1`` and ``"1"`` titles both groups "1". Each worm panel and
    each residual map level carries an identity that tells them apart, and that names the same
    group's rows when the split's rows come in another order, so Compare pairs a group with the
    fit's own. Before, the worm paired panels by title and the map levels by text, so both "1"
    groups read the fit's first."""
    rng = np.random.default_rng(SEED)
    labels = np.array([1, "1", "a"], dtype=object)
    g = labels[np.repeat([0, 1, 2], [40, 60, 50])]
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, len(g)), "g": pd.Series(g, dtype=object)})
    y = rng.normal(np.where(g == "1", 1.0, 0.0), 1.0)
    family = GaussianLS()
    lss = SuperLSS(family, family.location(s("x", k=5), cat("g")), family.scale()).fit(
        X, y, lambdas={"location:x#wiggle": LAMBDA}
    )

    def read(order: np.ndarray) -> tuple[dict[str, Any], dict[str, Any]]:
        split = _fit_rows(X.iloc[order].reset_index(drop=True), y[order])
        return tuple(
            check_body(report, lss, split, inputs=["x", "g"], graph_inputs=graph)
            for report, graph in (("check_worm", ("g",)), ("check_residual_map", ("x", "g")))
        )

    reads = [read(order) for order in (np.arange(len(g)), np.arange(len(g))[::-1])]
    sizes = {"int:1": 40, "str:1": 60, "str:a": 50}
    for worm, grid in reads:
        assert sorted(panel["label"] for panel in worm["panels"]) == ["1", "1", "a"]
        assert {panel["key"]: panel["n"] for panel in worm["panels"]} == sizes
        assert sorted(grid["y_levels"]) == ["1", "1", "a"]
        assert grid["x_keys"] is None and sorted(grid["y_keys"]) == sorted(sizes)
        # Each level's identity names its own rows' count down the map.
        counts = np.asarray(grid["count"]).sum(axis=0)
        assert dict(zip(grid["y_keys"], counts.tolist(), strict=True)) == sizes


def test_an_input_named_predicted_mean_is_told_from_the_predicted_mean():
    """A GaussianLS with an input named ``predicted Mean`` has two residuals panels of that
    name: the predicted Mean's bins and the input's levels. Each says its role, so Compare pairs
    the input with the fit's input. Before, nothing in the body told them apart, and Compare
    drew the fit's predicted Mean bins on the input's panel."""
    rng = np.random.default_rng(SEED)
    n = 400
    name = "predicted Mean"
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, n), name: rng.choice(["A", "B"], n)})
    y = np.sin(2.0 * np.pi * X["x"].to_numpy()) + rng.standard_normal(n)
    family = GaussianLS()
    lss = SuperLSS(family, family.location(s("x", k=5), cat(name)), family.scale()).fit(
        X, y, lambdas={"location:x#wiggle": LAMBDA}
    )
    body = check_body("check_residuals", lss, _fit_rows(X, y), inputs=["x", name])
    panels = [(panel["role"], panel["name"]) for panel in body["panels"]]
    assert panels == [("prediction", name), ("input", "x"), ("input", name)]
    prediction, _, levelled = body["panels"]
    assert prediction["levels"] is None and prediction["edges"] is not None
    assert list(levelled["levels"]) == ["A", "B"] and levelled["edges"] is None


# Every body, on any rows.


def _bodies(case: Case, split: EvaluationDataset, **kwargs) -> dict[str, dict[str, Any]]:
    graphs = {"check_residuals": (), "check_residual_map": ("x", "g"), "check_worm": ("x",)}
    return {
        report: check_body(
            report, case.lss, split, inputs=INPUTS, graph_inputs=graph_inputs, **kwargs
        )
        for report, graph_inputs in graphs.items()
    }


def test_tiny_split_bodies_draw(calm):
    """Five held-out rows: every body draws, sends no NaN, and leaves a band ``None`` where
    its moment has too few rows."""
    five = dataclasses.replace(
        calm.validation, X=calm.validation.X.iloc[:5], y=calm.validation.y[:5]
    )
    bodies = _bodies(calm, five)
    json.dumps(bodies, allow_nan=False)
    assert all(body["available"] for body in bodies.values())
    for panel in bodies["check_residuals"]["panels"]:
        assert all(value is None for value in panel["sd_lower"] + panel["skew_half"])
        assert all(value is not None for value in panel["mean_half"])
    assert sum(panel["n"] for panel in bodies["check_worm"]["panels"]) == 5


def test_frequency_weights_read_as_repeated_rows(calm_frequency):
    """A weighted split and its rows repeated: residuals by ``g``, the map over ``x`` and
    ``g`` and the worm by ``x`` read the same occurrences, and the map and the worm, which cut
    the occurrences, the same levels and flags. Residuals by input cuts a number over physical
    rows, as actual over expected does, so only its levels' panel is compared."""
    weighted, duplicated = calm_frequency
    a, b = _bodies(weighted, weighted.validation), _bodies(duplicated, duplicated.validation)
    by_g = [
        next(p for p in body["check_residuals"]["panels"] if p["name"] == "g") for body in (a, b)
    ]
    total = int(np.sum(weighted.validation.sample_weight))
    assert by_g[0]["n"] == by_g[1]["n"] and sum(by_g[0]["n"]) == total
    for moment in ("mean", "sd", "skew"):
        np.testing.assert_allclose(by_g[0][moment], by_g[1][moment], rtol=1e-10)
    assert a["check_residual_map"]["count"] == b["check_residual_map"]["count"]
    assert sum(map(sum, a["check_residual_map"]["count"])) == total
    np.testing.assert_allclose(
        np.asarray(a["check_residual_map"]["z"], dtype=float),
        np.asarray(b["check_residual_map"]["z"], dtype=float),
        rtol=1e-10,
    )
    for report in ("check_residual_map", "check_worm"):
        assert a[report]["level_source"] == b[report]["level_source"] == "simulated"
        assert (a[report]["outside"], a[report]["flagged"]) == (
            b[report]["outside"],
            b[report]["flagged"],
        )
    assert a["check_residual_map"]["z_band"] == pytest.approx(
        b["check_residual_map"]["z_band"], rel=1e-9
    )
    assert a["check_worm"]["local_level"] == pytest.approx(b["check_worm"]["local_level"], rel=1e-9)
    assert [p["n"] for p in a["check_worm"]["panels"]] == [
        p["n"] for p in b["check_worm"]["panels"]
    ]


def test_unknown_input_is_unavailable_with_reason(calm):
    dropped = check_body(
        "check_worm", calm.lss, calm.train, inputs=INPUTS, graph_inputs=("bonus_malus",)
    )
    assert dropped["available"] is False and dropped["reason"] == (
        "This graph reads bonus_malus, which the model no longer uses. "
        "Add the input back to read it."
    )
    twice = check_body(
        "check_residual_map", calm.lss, calm.train, inputs=INPUTS, graph_inputs=("x", "x")
    )
    assert twice["reason"] == "This graph reads x twice. Choose two different inputs."
    none = check_body("check_worm", calm.lss, calm.train, inputs=[], graph_inputs=("x",))
    assert none["reason"] == (
        "This model has no input that reads one column, so it has no worm plot."
    )
    with pytest.raises(ValueError, match="reads 2 inputs"):
        check_body("check_residual_map", calm.lss, calm.train, inputs=INPUTS, graph_inputs=("x",))
    with pytest.raises(ValueError, match="reads 0 inputs"):
        check_body("check_residuals", calm.lss, calm.train, inputs=INPUTS, graph_inputs=("x",))


# Held-out levels.


def test_held_out_level_comes_from_replicates(calm):
    """Forced by the replicates given: residuals by input draws its bands at the level they
    name, and the map and the worm read Barnard's level from their transforms, recomputed here
    from SciPy and pandas. Each differs from its known-parameter level."""
    split = calm.validation
    forced = checks.NullReplicates(levels={"check_residuals": 1e-9}, n_draws=99, seed=42)
    body = check_body("check_residuals", calm.lss, split, inputs=INPUTS, replicates=forced)
    assert body["local_level"] == 1e-9 != CHECK_ALPHA / (2 * body["cells"])
    assert body["level_source"] == "simulated" and body["n_draws"] == 99
    for panel in body["panels"]:
        np.testing.assert_array_equal(
            panel["mean_half"], normal_moment_bands(panel["n"], cut=1e-9).mean_half
        )

    transforms = np.random.default_rng(5).uniform(size=(99, len(split.y)))
    given = checks.NullReplicates(levels={}, n_draws=99, seed=42, transforms=transforms)
    grid = check_body(
        "check_residual_map",
        calm.lss,
        split,
        inputs=INPUTS,
        graph_inputs=("x", "g"),
        replicates=given,
    )
    x = split.X["x"].to_numpy()
    i = np.searchsorted(np.asarray(grid["x_edges"])[1:-1], x, side="right")
    j = pd.Series(split.X["g"]).map({level: k for k, level in enumerate(grid["y_levels"])})
    largest = []
    for row in special.ndtri(transforms):
        cells = pd.DataFrame({"i": i, "j": j, "z": row}).groupby(["i", "j"])["z"]
        largest.append(np.max(np.abs(cells.mean()) * np.sqrt(cells.size())))
    assert grid["z_band"] == pytest.approx(np.sort(largest)[-5], rel=1e-12)
    assert grid["z_band"] != pytest.approx(stats.norm.isf(CHECK_ALPHA / (2 * grid["cells"])))

    worm = check_body(
        "check_worm", calm.lss, split, inputs=INPUTS, graph_inputs=("g",), replicates=given
    )
    groups = split.X["g"].to_numpy()
    least = [
        min(order_statistic_level(np.sort(row[groups == level])) for level in ("a", "b", "c"))
        for row in transforms
    ]
    eta = np.sort(least)[4]
    assert worm["local_level"] == pytest.approx(eta, rel=1e-12)
    assert worm["local_level"] != checks._worm_known_level(
        tuple(panel["n"] for panel in worm["panels"])
    )
    panel = worm["panels"][0]
    band = band_at_level(panel["n"], worm["local_level"])
    k = np.asarray(panel["index"])
    theoretical = special.ndtri(band.median[k])
    np.testing.assert_allclose(
        panel["band_lower"], special.ndtri(band.lower[k]) - theoretical, rtol=1e-12, atol=1e-12
    )


def test_a_replicate_reads_residuals_by_input_as_the_split_is_read(calm):
    """A replicate whose responses are the split's own has the split's statistic: the least log
    level over every cell of its body, read by ``normal_moment_levels``. The shared simulation's
    level is Barnard's 5th smallest of the 99. Mutation check: binning the replicates'
    transforms after Q-Q has sorted them fails the first."""
    own = np.asarray(calm.validation.y, dtype=np.float64)
    scored = checks._scored_replicates(
        calm.lss, calm.validation, inputs=INPUTS, responses=own[None, :]
    )
    body = check_body(
        "check_residuals",
        calm.lss,
        calm.validation,
        inputs=INPUTS,
        replicates=checks.NullReplicates(levels={"check_residuals": 1e-3}, n_draws=1, seed=42),
    )

    def nan(values):
        return np.array([np.nan if v is None else v for v in values], dtype=np.float64)

    least = min(
        float(
            np.min(
                normal_moment_levels(p["n"], nan(p["mean"]), nan(p["sd"]), nan(p["skew"]), log=True)
            )
        )
        for p in body["panels"]
    )
    assert scored.log_statistics["check_residuals"][0] == pytest.approx(least, rel=1e-9)
    replicates = null_replicates(calm.lss, calm.validation, inputs=INPUTS)
    statistics = checks._scored_replicates(calm.lss, calm.validation, inputs=INPUTS).statistics
    assert replicates.levels["check_residuals"] == np.sort(statistics["check_residuals"])[4]


def test_the_replicate_blocks_read_every_replicate(calm, monkeypatch):
    """Residuals by input's statistic, the map's largest ``|z|``, the worm plot's known level and
    its Q-statistics' largest score each read replicates in blocks (16, 16, 100 and 16 rows),
    with a ragged last block. Each is checked here against a reference formed one replicate at
    a time:
    - each of 99 replicates' least log level over every bin, from pandas group moments and
      ``normal_moment_levels``;
    - each of 99 replicates' largest ``|z|`` over the map's cells, from a pandas ``groupby``, as
      handed to the Monte Carlo level;
    - Barnard's level over 999 replicates for two panels, from the same uniform stream drawn
      whole and read by ``order_statistic_level``;
    - each of 99 replicates' largest Q-statistic over four groups, two too small for some
      moments, and every row, from SciPy (``_q_reference``), and the worm's cut on a held-out
      split, Barnard's level over its replicates' largest.

    Mutation check: a loop that stops before its last block leaves those replicates unread."""
    split = calm.validation
    transforms = np.random.default_rng(SEED + 8).uniform(size=(99, len(split.y)))
    handed, level = [], checks.monte_carlo_level

    def spy(values, *, alpha, larger_is_extreme=False):
        if larger_is_extreme:
            handed.append(np.array(values))
        return level(values, alpha=alpha, larger_is_extreme=larger_is_extreme)

    monkeypatch.setattr(checks, "monte_carlo_level", spy)
    given = checks.NullReplicates(levels={}, n_draws=99, seed=42, transforms=transforms)
    grid = check_body(
        "check_residual_map",
        calm.lss,
        split,
        inputs=INPUTS,
        graph_inputs=("x", "g"),
        replicates=given,
    )
    monkeypatch.undo()
    x = split.X["x"].to_numpy()
    i = np.searchsorted(np.asarray(grid["x_edges"])[1:-1], x, side="right")
    j = pd.Series(split.X["g"]).map({level: k for k, level in enumerate(grid["y_levels"])})
    largest = []
    for row in special.ndtri(transforms):
        cells = pd.DataFrame({"i": i, "j": j, "z": row}).groupby(["i", "j"])["z"]
        largest.append(np.max(np.abs(cells.mean()) * np.sqrt(cells.size())))
    assert len(handed) == 1
    np.testing.assert_allclose(handed[0], largest, rtol=1e-12)

    rng = np.random.default_rng(SEED + 9)
    transforms = rng.uniform(size=(99, 300))
    panels = [(rng.integers(0, 7, 300).astype(np.intp), 7), (rng.integers(0, 3, 300), 3)]
    least = []
    for row in special.ndtri(transforms):
        levels = []
        for codes, width in panels:
            grouped = (
                pd.Series(row)
                .groupby(codes)
                .agg(["size", "mean", "std", lambda z: stats.skew(z, bias=True)])
            )
            grouped = grouped.reindex(range(width))
            n = grouped["size"].fillna(0).to_numpy(dtype=np.float64)
            few = n < checks.MOMENT_MIN_ROWS
            sd = np.where(few, np.nan, grouped["std"].to_numpy(dtype=np.float64))
            skew = np.where(few, np.nan, grouped.iloc[:, 3].to_numpy(dtype=np.float64))
            mean = grouped["mean"].to_numpy(dtype=np.float64)
            levels.append(np.min(normal_moment_levels(n, mean, sd, skew, log=True)))
        least.append(min(levels))
    np.testing.assert_allclose(
        checks._residual_statistics(special.ndtri(transforms), panels), least, rtol=1e-9
    )

    sizes = (30, 47)
    stream = checks._residual_rng(checks.CHECK_SEED, checks._WORM_STREAM)
    drawn = [np.sort(stream.uniform(size=(999, n)), axis=1) for n in sizes]
    worst = [min(order_statistic_level(block[r]) for block in drawn) for r in range(999)]
    expected = checks.monte_carlo_level(worst, alpha=CHECK_ALPHA)
    assert checks._worm_known_level.__wrapped__(sizes) == pytest.approx(expected, rel=1e-12)

    codes = np.repeat(np.arange(4), (12, 7, 40, 241))
    z = special.ndtri(rng.uniform(size=(99, 300)))
    largest = [
        np.nanmax(np.abs([_q_reference(row[codes == g]) for g in range(4)] + [_q_reference(row)]))
        for row in z
    ]
    np.testing.assert_allclose(
        checks._q_largest(lambda rows: z[rows], 99, codes, 4), largest, rtol=1e-9
    )
    worm = check_body(
        "check_worm", calm.lss, split, inputs=INPUTS, graph_inputs=("g",), replicates=given
    )
    labels = split.X["g"].to_numpy()
    largest = [
        np.nanmax(np.abs([_q_reference(row[labels == g]) for g in "abc"] + [_q_reference(row)]))
        for row in special.ndtri(given.transforms)
    ]
    expected = checks.monte_carlo_level(largest, alpha=CHECK_ALPHA, larger_is_extreme=True)
    assert worm["q_band"] == pytest.approx(expected, rel=1e-9)


# ``/report``: the inputs, the keys and the snapshot.


@pytest.fixture
def calm_session(calm):
    session = _session(calm)
    yield session
    _close_widgets(session)


def test_report_inputs_round_trip(calm_session):
    """The reply names the inputs it read, and its body is the check's over them, for the model
    in force and, after an edit, the fitted model; each pair keeps its own fitted body."""
    widget = calm_session.widget()
    split = calm_session._evaluation_data["validation"]
    payload = _ask(widget, "check_residual_map", inputs=["x", "g"])
    assert payload["report"] == "check_residual_map" and payload["inputs"] == ["x", "g"]
    assert payload["models"]["edited"] == check_body(
        "check_residual_map", calm_session.model, split, inputs=INPUTS, graph_inputs=("x", "g")
    )
    worm = _ask(widget, "check_worm", inputs=["g"])
    assert worm["inputs"] == ["g"] and worm["models"]["edited"]["input"] == "g"
    curve = calm_session.terms["mean:x"].edited_log_effect
    calm_session.set_values("mean:x", np.arange(curve.size), 0.5 * curve)
    one, other = (
        _ask(widget, "check_residual_map", inputs=pair) for pair in (["x", "g"], ["g", "x"])
    )
    assert one["compares_edit"] and other["compares_edit"]
    assert one["models"]["original"]["inputs"] == ["x", "g"]
    assert other["models"]["original"]["inputs"] == ["g", "x"]
    assert one["models"]["original"] == payload["models"]["edited"]


def _post_report(widget, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    request = urllib.request.Request(
        f"{widget.url}/report",
        data=json.dumps(body).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json", "X-SuperGLM-Editor-Token": widget._token},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:
            return reply.status, json.loads(reply.read())
    except urllib.error.HTTPError as error:
        return error.code, json.loads(error.read())


def test_inputs_on_a_check_without_inputs_are_refused_with_a_reason(calm_session):
    widget = calm_session.widget()
    with pytest.raises(EditorValueError, match="check_pit report reads no inputs"):
        _ask(widget, "check_pit", inputs=["x"])
    with pytest.raises(EditorValueError, match="check_worm report reads 1 inputs"):
        _ask(widget, "check_worm", inputs=["x", "g"])
    status, reply = _post_report(widget, {"report": "check_qq", "inputs": ["x"]})
    assert status == 400 and reply["error"] == (
        "The check_qq report reads no inputs; the request named ['x']."
    )
    status, reply = _post_report(widget, {"report": "check_worm", "inputs": "x"})
    assert status == 400 and reply["error"] == "inputs must be a list of text."
    status, reply = _post_report(widget, {"report": "check_worm", "inputs": ["g"]})
    assert status == 200 and reply["inputs"] == ["g"]


def test_snapshot_lists_input_kinds(calm_session, poisson_glm_session):
    state = calm_session.widget()._state()
    assert state["check_inputs"] == [
        {"name": "x", "kind": "number"},
        {"name": "g", "kind": "levels"},
    ]
    assert (
        state["checks"][-5:]
        == list(GRAPH_ARGUMENTS)
        == [
            "check_residual_map",
            "check_worm",
            "check_exceedance",
            "check_compare",
            "check_threshold_calibration",
        ]
    )
    assert poisson_glm_session.widget()._state()["check_inputs"] == []
    assert check_input_kinds(calm_session.model, ["scale:g"]) == [{"name": "g", "kind": "levels"}]


@pytest.fixture
def poisson_glm_session():
    from superglm import Categorical, Spline, SuperGLM
    from superglm.editor import EditorSession

    rng = np.random.default_rng(SEED)
    X = pd.DataFrame({"x": rng.uniform(0.0, 1.0, 300), "g": rng.choice(["a", "b"], 300)})
    y = rng.poisson(np.exp(0.5 + np.sin(2.0 * np.pi * X["x"]))).astype(np.float64)
    features = {"x": Spline(n_knots=6), "g": Categorical(base="first")}
    glm = SuperGLM(family="poisson", selection_penalty=0.0, features=features).fit(X, y)
    session = EditorSession.from_model(glm)
    yield session
    _close_widgets(session)


@pytest.mark.pins_behaviour
def test_pr_a_reports_unchanged(calm_session):
    """Pins PR A's four check replies: they name no inputs, and carry the keys and bodies they
    did before graphs could be added. Their values on the frontend's fixture are pinned by
    ``test_the_assess_checks_fixture_is_current``."""
    widget = calm_session.widget()
    split = calm_session._evaluation_data["validation"]
    for report in ("check_pit", "check_ae", "check_calibration", "check_qq"):
        payload = _ask(widget, report)
        assert set(payload) == {
            "report",
            "available",
            "reason",
            "split",
            "compares_edit",
            "models",
            "model_revision",
            "request_sequence",
            "in_force",
        }
        assert payload["models"]["edited"] == check_body(
            report, calm_session.model, split, inputs=INPUTS
        )


def test_inputs_join_the_job_key(calm_session, monkeypatch):
    """Forced: the map over ``x`` and ``g`` is held running on the check lane while the map over
    ``g`` and ``x`` is asked. Each reply carries its own pair. Mutation check: a job key without
    the inputs hands the second request the first's running job, and its reply reads ``x``
    across."""
    real = widget_module.check_body
    started, release = threading.Event(), threading.Event()

    def held(report, *args, **kwargs):
        if tuple(kwargs.get("graph_inputs", ())) == ("x", "g"):
            started.set()
            assert release.wait(60)
        return real(report, *args, **kwargs)

    monkeypatch.setattr(widget_module, "check_body", held)
    widget = calm_session.widget()
    replies: dict[str, Any] = {}

    def ask(name, pair):
        replies[name] = _ask(widget, "check_residual_map", inputs=pair)

    first = threading.Thread(target=ask, args=("first", ["x", "g"]))
    first.start()
    assert started.wait(60)
    second = threading.Thread(target=ask, args=("second", ["g", "x"]))
    second.start()
    second.join(0.5)
    release.set()
    first.join(60)
    second.join(60)
    assert replies["first"]["models"]["edited"]["inputs"] == ["x", "g"]
    assert replies["second"]["models"]["edited"]["inputs"] == ["g", "x"]
    assert replies["second"]["inputs"] == ["g", "x"]
