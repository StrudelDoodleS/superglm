"""``binned_check_2d`` over two numeric axes, or with an axis read by level."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import special

from superglm.distributional.checks.binned import binned_check_2d
from superglm.distributional.residuals import ResidualSet, _sample_residuals

#: ``binned_check_2d(_dyadic_residuals(), x, y, names=("x", "y"), n_bins=(4, 3)).to_json()``
#: as master gave it, before an axis could be read by level.
FIXTURE = Path(__file__).parent / "fixtures" / "binned_2d_numeric_master.json"
ROWS = 96


def _dyadic_residuals(weights: np.ndarray | None = None) -> ResidualSet:
    """Residuals that are multiples of 1/8, so every cell's sum is exact on any machine."""
    i = np.arange(ROWS)
    quantile = ((i * 37) % 33 - 16) / 8.0
    frequency = weights is not None
    return ResidualSet(
        pit=special.ndtr(quantile),
        quantile=quantile,
        theta=np.zeros((ROWS, 1)),
        eta=np.zeros((ROWS, 1)),
        y=np.zeros(ROWS),
        weights=np.ones(ROWS) if weights is None else weights,
        prior_weights=np.ones(ROWS),
        clipped_rows=0,
        randomised_rows=0,
        weight_semantics="frequency" if frequency else "prior",
    )


def _axes() -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(ROWS)
    return (i % 13).astype(np.float64), ((i * 7) % 11).astype(np.float64)


@pytest.mark.pins_behaviour
def test_numeric_grid_unchanged():
    """Pins two numeric axes: the JSON is master's byte for byte, beside the two new keys, which
    are null."""
    x, y = _axes()
    payload = binned_check_2d(_dyadic_residuals(), x, y, names=("x", "y"), n_bins=(4, 3)).to_json()
    assert payload.pop("x_levels", None) is None and payload.pop("y_levels", None) is None
    assert json.dumps(payload) == FIXTURE.read_text(encoding="utf-8").strip()


def _replicated_frame(residuals: ResidualSet, **columns: np.ndarray) -> pd.DataFrame:
    """The residuals and covariates of the rows ``binned_check_2d`` reads, one per occurrence."""
    sample = _sample_residuals(residuals)
    frame = pd.DataFrame({name: values[sample.rows] for name, values in columns.items()})
    frame["r"] = sample.quantile
    return frame


def test_categorical_axis_matches_groupby():
    """Under frequency weights, which repeat rows: each cell's count and mean are a pandas
    ``groupby`` of the repeated residuals, by numeric bin across and by level up."""
    weights = (np.arange(ROWS) % 3 + 1).astype(np.float64)
    residuals = _dyadic_residuals(weights)
    x, _ = _axes()
    region = np.array(["north", "east", "south", "west"])[np.arange(ROWS) % 4]
    payload = binned_check_2d(residuals, x, region, names=("x", "region"), n_bins=(4, 9))
    assert payload.y_edges is None and payload.y_levels == ("east", "north", "south", "west")
    assert payload.x_levels is None and payload.x_edges is not None
    frame = _replicated_frame(residuals, x=x, region=region)
    frame["bin"] = np.searchsorted(payload.x_edges[1:-1], frame["x"], side="right")
    grouped = frame.groupby(["bin", "region"])["r"].agg(["size", "mean"])
    for (i, level), row in grouped.iterrows():
        j = payload.y_levels.index(level)
        assert payload.count[i, j] == row["size"]
        assert payload.mean[i, j] == pytest.approx(row["mean"], rel=1e-15)
    assert payload.count.sum() == weights.sum()
    json_payload = payload.to_json()
    assert json_payload["y_edges"] is None and json_payload["y_levels"] == list(payload.y_levels)


def test_two_categorical_axes():
    residuals = _dyadic_residuals()
    i = np.arange(ROWS)
    band = np.array(["low", "mid", "high"])[i % 3]
    group = (i % 5).astype(object)
    payload = binned_check_2d(residuals, band, group, names=("band", "group"))
    assert payload.x_edges is None and payload.y_edges is None
    assert payload.x_levels == ("high", "low", "mid")
    assert payload.y_levels == ("0", "1", "2", "3", "4")
    frame = _replicated_frame(residuals, band=band, group=group.astype(int))
    grouped = frame.groupby(["band", "group"])["r"].agg(["size", "mean"])
    expected = np.full((3, 5), np.nan)
    sizes = np.zeros((3, 5), dtype=np.int64)
    for (level, g), row in grouped.iterrows():
        expected[payload.x_levels.index(level), g] = row["mean"]
        sizes[payload.x_levels.index(level), g] = row["size"]
    np.testing.assert_array_equal(payload.count, sizes)
    np.testing.assert_allclose(payload.mean, expected, rtol=1e-15)
    # Two levels that never meet leave their cell empty: NaN beside a zero count.
    side, half = np.where(i < 48, "a", "b"), np.where(i < 48, "p", "q")
    apart = binned_check_2d(residuals, side, half, names=("side", "half"))
    assert apart.count.tolist() == [[48, 0], [0, 48]]
    assert apart.to_json()["mean"][0][1] is None and apart.to_json()["mean"][1][0] is None


@pytest.mark.pins_behaviour
def test_empty_cell_is_nan_beside_zero():
    """Pins an empty cell of two numeric axes as a NaN mean beside a zero count, sent as null: a
    zero would read as a cell that fits."""
    residuals = _dyadic_residuals()
    i = np.arange(ROWS)
    x = np.where(i < 48, i, i + 100).astype(np.float64)
    y = np.where(i < 48, i, i + 200).astype(np.float64)
    payload = binned_check_2d(residuals, x, y, names=("x", "y"), n_bins=(2, 2))
    assert payload.count.tolist() == [[48, 0], [0, 48]]
    assert np.isnan(payload.mean[0, 1]) and np.isnan(payload.mean[1, 0])
    assert payload.to_json()["mean"][0][1] is None


def test_an_axis_by_level_draws_in_both_plotting_backends():
    """Matplotlib draws unit cells about each level with the levels as ticks, and plotly labels
    each level's cell on its axis; before levels were read, both read the edges alone."""
    pytest.importorskip("matplotlib")
    from superglm.plotting.distributional import plot_binned_2d

    residuals = _dyadic_residuals()
    x, _ = _axes()
    region = np.array(["north", "east", "south"])[np.arange(ROWS) % 3]
    payload = binned_check_2d(residuals, x, region, names=("x", "region"), n_bins=(4, 3))
    fig = plot_binned_2d(payload)
    labels = [tick.get_text() for tick in fig.axes[0].get_yticklabels()]
    assert labels == ["east", "north", "south"]
    plotly = pytest.importorskip("plotly")
    del plotly
    from superglm.plotting.distributional_plotly import plotly_binned_2d

    figure = plotly_binned_2d(payload)
    (heatmap,) = figure.data
    assert list(heatmap.y) == [0.0, 1.0, 2.0]
    assert list(figure.layout.yaxis.ticktext) == ["east", "north", "south"]


def test_levels_that_read_as_numbers_keep_a_cell_each_in_plotly():
    """Levels ``01``, ``1`` and ``10`` across and ``2``, ``02`` up each sit at their own place
    on their axis, labelled with their text, so ``01`` and ``1`` keep a coordinate each; an
    inferred axis read them as numbers and drew ``01`` and ``1`` on one coordinate. A numeric
    axis keeps its inferred type."""
    pytest.importorskip("plotly")
    from superglm.plotting.distributional_plotly import plotly_binned_2d

    i = np.arange(ROWS)
    across = np.array(["01", "1", "10"], dtype=object)[i % 3]
    up = np.array(["2", "02"], dtype=object)[i % 2]
    payload = binned_check_2d(_dyadic_residuals(), across, up, names=("code", "band"))
    figure = plotly_binned_2d(payload)
    (heatmap,) = figure.data
    assert list(heatmap.x) == [0.0, 1.0, 2.0] and list(heatmap.y) == [0.0, 1.0]
    assert list(figure.layout.xaxis.ticktext) == list(payload.x_levels)
    assert list(figure.layout.yaxis.ticktext) == list(payload.y_levels)
    x, _ = _axes()
    numeric = plotly_binned_2d(binned_check_2d(_dyadic_residuals(), x, up, names=("x", "band")))
    assert numeric.layout.xaxis.type is None and numeric.layout.xaxis.ticktext is None


def test_levels_that_print_alike_keep_a_cell_each_in_plotly():
    """An input alternating ``1`` and ``"1"`` has two cells, both printed "1". Each sits at its
    own coordinate, labelled "1", with its own mean and count in the hover. Before, both cells'
    coordinate was "1", which plotly maps to one place even on a category axis."""
    pytest.importorskip("plotly")
    from superglm.plotting.distributional_plotly import plotly_binned_2d

    i = np.arange(ROWS)
    across = np.array([1, "1"], dtype=object)[i % 2]
    up = np.array(["p", "q"], dtype=object)[i // 48]
    payload = binned_check_2d(_dyadic_residuals(), across, up, names=("code", "half"))
    assert payload.x_levels == ("1", "1") and payload.count.sum(axis=1).tolist() == [48, 48]
    (heatmap,) = plotly_binned_2d(payload).data
    assert len(set(heatmap.x)) == 2
    np.testing.assert_array_equal(np.asarray(heatmap.z, dtype=np.float64), payload.mean.T)
    data = np.asarray(heatmap.customdata, dtype=object)
    assert data[..., 0].astype(np.float64).tolist() == payload.count.T.tolist()
    assert set(data[..., 1].ravel()) == {"1"} and data[:, 0, 2].tolist() == ["p", "q"]
