"""Contract tests for LSS surfaces, spread, portfolio and the ratio-of-sums helper."""

from __future__ import annotations

import dataclasses
import math
import pickle
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from superglm import Categorical, Spline
from superglm.distributional import Predictor
from superglm.distributional.checks._aggregate import grouped_ratio
from superglm.distributional.families.gamma import GammaLS
from superglm.distributional.families.gaussian import GaussianLS
from superglm.distributional.model import DenseDistributionalModel
from superglm.distributional.posterior import posterior_bounds, posterior_draws
from superglm.distributional.surfaces import (
    DensityFan,
    Histogram,
    Portfolio,
    RiskCurves,
    Spread,
    _clipped_density,
    _json_scalar,
    _Segmentation,
    _SegmentTotals,
    _WeightedTotal,
    density_fan,
    parameter_spread,
    portfolio,
    risk_curves,
)
from tests.bound_predictor_fixtures import model_from_templates

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _gaussian_sample(n: int = 1000, seed: int = 20260903) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, n)
    g = rng.choice(["a", "b", "c"], n)
    location = 0.6 * np.sin(2.4 * x) + np.where(g == "a", 0.3, np.where(g == "b", -0.2, 0.0))
    scale = np.exp(-1.0 + 0.5 * np.cos(1.8 * x))
    return pd.DataFrame({"x": x, "g": g}), location + scale * rng.standard_normal(n)


def _gamma_sample(n: int = 1000, seed: int = 20260904) -> tuple[pd.DataFrame, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 1.0, n)
    g = rng.choice(["a", "b"], n)
    mean = np.exp(1.0 + 0.8 * np.sin(3.0 * x) + np.where(g == "a", 0.2, -0.2))
    cv = np.exp(-0.5 + 0.3 * x)
    shape = 1.0 / (cv * cv)
    return pd.DataFrame({"x": x, "g": g}), rng.gamma(shape, mean / shape)


@pytest.fixture(scope="module")
def gaussian_case() -> tuple[DenseDistributionalModel, pd.DataFrame, np.ndarray]:
    X, y = _gaussian_sample()
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor("location", {"x": Spline("cr", k=8), "g": Categorical()}),
            Predictor("scale", {"x": Spline("cr", k=6)}),
        ],
    ).fit_reml(X, y)
    return model._require_fitted(), X, y


@pytest.fixture(scope="module")
def gamma_case() -> tuple[DenseDistributionalModel, pd.DataFrame, np.ndarray]:
    X, y = _gamma_sample()
    model = model_from_templates(
        family=GammaLS(),
        predictors=[
            Predictor("mean", {"x": Spline("cr", k=8), "g": Categorical()}),
            Predictor("scale", {"x": Spline("cr", k=5)}),
        ],
    ).fit_reml(X, y)
    return model._require_fitted(), X, y


def _assert_json_leaves(payload: object) -> None:
    """Every leaf of a payload's JSON is a float, int, bool, str or None."""
    if isinstance(payload, dict):
        for key, value in payload.items():
            assert isinstance(key, str)
            _assert_json_leaves(value)
        return
    if isinstance(payload, list):
        for value in payload:
            _assert_json_leaves(value)
        return
    assert payload is None or type(payload) in (float, int, bool, str), repr(payload)
    assert not (isinstance(payload, float) and math.isnan(payload))


@pytest.mark.parametrize("chunk_rows", [1, 2])
def test_task7_portfolio_rejects_overflowing_total(gaussian_case, chunk_rows):
    fitted, X, _ = gaussian_case
    with pytest.raises(ValueError, match="reduction.*non-finite"):
        portfolio(
            fitted,
            X.head(2),
            n_draws=2,
            parameter_uncertainty=False,
            offsets={"location": np.full(2, 1e308)},
            chunk_rows=chunk_rows,
        )


def test_task7_portfolio_rejects_overflowing_segments(gaussian_case):
    fitted, X, _ = gaussian_case
    with pytest.raises(ValueError, match="segment.*non-finite"):
        portfolio(
            fitted,
            X.head(4),
            n_draws=2,
            parameter_uncertainty=False,
            offsets={"location": np.array([1e308, -1e308, 1e308, -1e308])},
            by=np.array(["positive", "negative", "positive", "negative"]),
            chunk_rows=2,
        )


@pytest.mark.parametrize("segmented", [False, True])
def test_task7_portfolio_refuses_nonfinite_summary(gaussian_case, segmented):
    fitted, X, _ = gaussian_case
    with pytest.raises(ValueError, match="summary.*non-finite"):
        portfolio(
            fitted,
            X.head(1),
            n_draws=2,
            parameter_uncertainty=False,
            offsets={"location": np.array([1e308])},
            by=np.array(["a"]) if segmented else None,
        )


class _SpreadLaw:
    default_prediction_name = "mean"
    parameters = (SimpleNamespace(name="mean"), SimpleNamespace(name="tail"))

    def default_prediction(self, theta):
        return theta[:, 0]

    def cdf(self, y, theta):
        return 1.0 - theta[:, 1]

    def quantile(self, p, theta):
        return theta[:, 1]


def _spread_stub(semantics="frequency"):
    from superglm._frame import as_eager_frame
    from superglm.distributional.weights import WeightContract

    def predict(X, offsets=None):
        frame = as_eager_frame(X)
        values = np.column_stack([frame.column_array("mean"), frame.column_array("tail")])
        assert np.all(np.isfinite(values)), "excluded rows reached prediction"
        if offsets is not None:
            values[:, 0] += offsets["mean"]
        return values

    return SimpleNamespace(
        family=_SpreadLaw(),
        fit_state=SimpleNamespace(
            weight_contract=WeightContract(semantics),
            predictor_templates=(SimpleNamespace(name="mean"), SimpleNamespace(name="tail")),
        ),
        predict_parameters=predict,
        predict_eta=predict,
        parameters_from_eta=lambda eta: eta,
    )


def test_review_frequency_spread_hand_calculated_bins():
    """A row's five copies are one price, so they share a bin.

    The copies span 1 to 6 of 8, so their middle, 3.5 of 8, puts them in the first bin.
    """
    X = pd.DataFrame({"mean": [0.0, 10.0, 20.0, 30.0], "tail": [0.1, 0.2, 0.8, 0.9]})
    counts = np.array([1, 5, 1, 1])
    result = parameter_spread(_spread_stub(), X, threshold=1, n_bins=2, sample_weight=counts)
    table = result.identically_predicted
    np.testing.assert_array_equal(table["n"], [6, 2])
    # Percentiles of the replicated tails [0.1, 0.2 x 5] and [0.8, 0.9], linear interpolation.
    np.testing.assert_allclose(
        table[["weight", "mean_lo", "mean_hi", "mean", "p_lo", "p_hi"]],
        [[6, 0, 10, 50 / 6, 0.125, 0.2], [2, 20, 30, 25, 0.805, 0.895]],
    )
    assert table["n"].dtype == np.int64
    for histogram, values in [
        (result.parameters["mean"], X["mean"]),
        (result.tail_quantile, X["tail"]),
    ]:
        expected, edges = np.histogram(np.repeat(values, counts), bins=30)
        np.testing.assert_array_equal(histogram.counts, expected)
        np.testing.assert_array_equal(histogram.edges, edges)
        assert histogram.counts.dtype == np.int64


@pytest.mark.parametrize("semantics", ["frequency", "prior"])
def test_rows_of_one_price_share_a_bin_whatever_their_order(semantics):
    """One price, two tail risks (two fuels at one area rate), and a second price.

    Each price's rows sit whole in the bin holding the middle of its count, and the
    bin's percentiles are those of the price's pooled tail probabilities, in any
    row order.
    """
    tails = np.r_[np.full(60, 0.30), np.full(40, 0.36), np.full(25, 0.5)]
    X = pd.DataFrame({"mean": np.r_[np.full(100, 10.0), np.full(25, 20.0)], "tail": tails})
    rows = np.random.default_rng(7).permutation(len(X))
    for frame in (X, X.iloc[rows]):
        table = parameter_spread(
            _spread_stub(semantics), frame, threshold=1, n_bins=20
        ).identically_predicted
        np.testing.assert_array_equal(table["bin"], [7, 17])
        np.testing.assert_array_equal(table["n"], [100, 25])
        np.testing.assert_array_equal(table["mean"], [10.0, 20.0])
        np.testing.assert_allclose(
            table[["p_lo", "p_hi"]],
            [np.quantile(tails[:100], [0.05, 0.95]), [0.5, 0.5]],
            rtol=1e-15,
        )


@pytest.mark.parametrize("counts,bins", [([3, 2, 4], 4), ([1, 5, 1], 2)])
def test_review_frequency_spread_stable_ties_match_expansion(counts, bins):
    X = pd.DataFrame({"mean": [10.0, 10.0, 20.0], "tail": [0.1, 0.8, 0.9]})
    compact = parameter_spread(
        _spread_stub(), X, threshold=1, n_bins=bins, sample_weight=np.array(counts)
    )
    expanded = parameter_spread(
        _spread_stub(), X.iloc[np.repeat(np.arange(3), counts)], threshold=1, n_bins=bins
    )
    pd.testing.assert_frame_equal(compact.identically_predicted, expanded.identically_predicted)


def test_frequency_spread_bins_by_the_counts():
    """Ten copies at the cheapest price hold the first bin alone, as their literal rows do;
    binned by rows, the first two prices would share the first bin."""
    X = pd.DataFrame({"mean": [0.0, 10.0, 20.0], "tail": [0.1, 0.5, 0.9]})
    counts = np.array([10, 1, 1])
    compact = parameter_spread(_spread_stub(), X, threshold=1, n_bins=2, sample_weight=counts)
    expanded = parameter_spread(
        _spread_stub(), X.iloc[np.repeat(np.arange(3), counts)], threshold=1, n_bins=2
    )
    table = compact.identically_predicted
    pd.testing.assert_frame_equal(table, expanded.identically_predicted)
    np.testing.assert_array_equal(table["n"], [10, 2])
    np.testing.assert_array_equal(table["mean"], [0.0, 15.0])


def test_review_frequency_spread_huge_counts_stay_compact(monkeypatch):
    def no_repeat(*args, **kwargs):
        raise AssertionError("frequency spread must not expand rows")

    monkeypatch.setattr(np, "repeat", no_repeat)
    X = pd.DataFrame({"mean": [0.0, 10.0], "tail": [0.1, 0.9]})
    result = parameter_spread(
        _spread_stub(), X, threshold=1, n_bins=7, sample_weight=np.array([10**12, 10**12 + 3])
    )
    assert result.identically_predicted["n"].sum() == 2 * 10**12 + 3
    assert result.tail_quantile.counts.sum() == 2 * 10**12 + 3


def test_frequency_spread_bins_in_linear_space():
    """Two thousand weighted rows into 1,999 bins: the spread's peak memory stays linear in rows
    plus bins, while a rows-by-bins boolean indicator alone is twice the budget."""
    import tracemalloc

    n, bins = 2000, 1999
    rng = np.random.default_rng(1999)
    counts = 10**8 + rng.permutation(n).astype(np.int64)
    X = pd.DataFrame({"mean": rng.permutation(n).astype(float), "tail": np.linspace(0.01, 0.99, n)})
    stub = _spread_stub()
    parameter_spread(stub, X, threshold=1, n_bins=bins, sample_weight=counts)  # warm imports
    tracemalloc.start()
    try:
        table = parameter_spread(
            stub, X, threshold=1, n_bins=bins, sample_weight=counts
        ).identically_predicted
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 512 * (n + bins)
    # Each distinct price is one tier, binned by the middle of its count, in exact integers.
    order = np.argsort(X["mean"].to_numpy())
    through = np.cumsum([int(c) for c in counts[order]])
    total = int(through[-1])
    codes = np.empty(n, dtype=np.int64)
    for row, end, size in zip(order, through.tolist(), counts[order].tolist(), strict=True):
        codes[row] = min(max(-(-bins * (2 * end - size) // (2 * total)) - 1, 0), bins - 1)
    filled = np.unique(codes)
    np.testing.assert_array_equal(table["bin"], filled)
    np.testing.assert_array_equal(table["n"], [counts[codes == b].sum() for b in filled])
    assert table["n"].sum() == counts.sum()


def test_review_spread_zero_rows_and_offsets_at_builder_boundary():
    X = pd.DataFrame({"mean": [0.0, np.nan, 20.0], "tail": [0.1, np.nan, 0.9]})
    result = parameter_spread(
        _spread_stub(),
        X,
        threshold=1,
        n_bins=2,
        sample_weight=np.array([2, 0, 2]),
        weights=np.array([1.0, np.nan, 1.0]),
        offsets={"mean": np.array([3.0, np.nan, 4.0])},
    )
    np.testing.assert_array_equal(result.identically_predicted["mean"], [3.0, 24.0])


def test_review_portfolio_zero_rows_offsets_and_segments(gamma_case):
    fitted, X, _ = gamma_case
    X = X.head(4).copy()
    X.iloc[1, X.columns.get_loc("x")] = np.nan
    weights = np.array([2.0, 0.0, 3.0, 1.0])
    offsets = {"mean": np.array([0.1, np.nan, 0.2, 0.3])}
    labels = np.array(["a", None, "b", "a"], dtype=object)
    kept = np.array([0, 2, 3])
    actual = portfolio(
        fitted,
        X,
        weights=weights,
        offsets=offsets,
        by=labels,
        n_draws=10,
        return_draws=True,
        parameter_uncertainty=False,
    )
    expected = portfolio(
        fitted,
        X.iloc[kept],
        weights=weights[kept],
        offsets={"mean": offsets["mean"][kept]},
        by=labels[kept],
        n_draws=10,
        return_draws=True,
        parameter_uncertainty=False,
    )
    np.testing.assert_array_equal(actual.total_draws, expected.total_draws)
    pd.testing.assert_frame_equal(actual.by_segment, expected.by_segment)


def test_review_density_weights_follow_swept_prior_law(gaussian_case):
    fitted, X, _ = gaussian_case
    fan = density_fan(fitted, X, {"g": "a"}, "x", n_points=5, n_y=40, weights=np.full(5, 4.0))
    sweep = pd.DataFrame({"x": fan.x, "g": "a"})
    theta = fitted.predict_parameters(sweep)
    cdf = np.column_stack(
        [
            fitted.family.cdf_prior_weighted(np.full(5, v), theta, np.full(5, 4.0))
            for v in fan.y_grid
        ]
    )
    np.testing.assert_allclose(fan.density, np.maximum(np.gradient(cdf, fan.y_grid, axis=1), 0.0))
    for probability, curve in zip(fan.quantile_levels, fan.quantiles, strict=True):
        np.testing.assert_allclose(
            curve,
            fitted.family.quantile_prior_weighted(np.full(5, probability), theta, np.full(5, 4.0)),
        )
    for invalid in (np.ones(4), np.array([1, 1, 0, 1, 1]), np.full(5, np.nan)):
        with pytest.raises(ValueError, match="positive prior weight"):
            density_fan(fitted, X, {}, "x", n_points=5, weights=invalid)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("edge", [1.0, 1e20, np.nan, np.inf])
def test_review_density_refuses_unresolvable_grid(gaussian_case, edge):
    """A control: a density fan whose quantile endpoints give no grid is refused, as before.

    Its stub of the fitted model
    gains ``predict_eta`` and ``parameters_from_eta``, which the reader now reads in place of ``predict_parameters``.
    """
    fitted, X, _ = gaussian_case

    class DegenerateCDF:
        def cdf(self, y, theta):
            return np.full(len(theta), 0.5)

        def quantile(self, p, theta):
            return np.full(len(theta), edge)

    stub = SimpleNamespace(
        family=DegenerateCDF(),
        fit_state=fitted.fit_state,
        compiled_predictors=fitted.compiled_predictors,
        predict_parameters=fitted.predict_parameters,
        predict_eta=fitted.predict_eta,
        parameters_from_eta=fitted.parameters_from_eta,
    )
    with pytest.raises(ValueError, match="response grid"):
        density_fan(stub, X, {}, "x", n_points=3)


def test_review_density_refuses_atoms_and_nonfinite_density(gaussian_case):
    from superglm.distributional.families.tweedie import TweedieLSS

    fitted, X, _ = gaussian_case
    stub = SimpleNamespace(
        family=TweedieLSS(),
        fit_state=fitted.fit_state,
        compiled_predictors=fitted.compiled_predictors,
        predict_parameters=lambda X, offsets=None: np.tile([1.0, 0.5, 1.5], (len(X), 1)),
    )
    with pytest.raises(NotImplementedError, match="continuous"):
        density_fan(stub, X, {}, "x", n_points=3, n_y=20)


@pytest.mark.pins_behaviour
def test_review_density_grid_loses_distinct_float_points(gaussian_case):
    """A control: a density grid too narrow for distinct float points is refused, as before.

    Its stub of the fitted model
    gains ``predict_eta`` and ``parameters_from_eta``, which the reader now reads in place of ``predict_parameters``.
    """
    fitted, X, _ = gaussian_case

    class NarrowCDF:
        def cdf(self, y, theta):
            return np.full(len(theta), 0.5)

        def quantile(self, p, theta):
            return np.where(p < 0.5, 1e20, np.nextafter(1e20, np.inf))

    stub = SimpleNamespace(
        family=NarrowCDF(),
        fit_state=fitted.fit_state,
        compiled_predictors=fitted.compiled_predictors,
        predict_parameters=fitted.predict_parameters,
        predict_eta=fitted.predict_eta,
        parameters_from_eta=fitted.parameters_from_eta,
    )
    with pytest.raises(ValueError, match="response grid"):
        density_fan(stub, X, {}, "x", n_points=3, n_y=20)


@pytest.mark.pins_behaviour
def test_review_density_unit_weights_and_unsupported_prior_law(gaussian_case):
    """A control: unit weights change no density, and a family with no prior-weighted law refuses.

    Its stub of the fitted model
    gains ``predict_eta`` and ``parameters_from_eta``, which the reader now reads in place of ``predict_parameters``.
    """
    fitted, X, _ = gaussian_case
    plain = density_fan(fitted, X, {}, "x", n_points=4, n_y=30)
    unit = density_fan(fitted, X, {}, "x", n_points=4, n_y=30, weights=np.ones(4))
    np.testing.assert_array_equal(plain.density, unit.density)
    np.testing.assert_array_equal(plain.quantiles, unit.quantiles)
    stub = SimpleNamespace(
        family=_MeanlessFamily(fitted.family),
        fit_state=fitted.fit_state,
        compiled_predictors=fitted.compiled_predictors,
        predict_parameters=fitted.predict_parameters,
        predict_eta=fitted.predict_eta,
        parameters_from_eta=fitted.parameters_from_eta,
    )
    with pytest.raises(NotImplementedError, match="prior-weighted"):
        density_fan(stub, X, {}, "x", n_points=4, weights=np.full(4, 2.0))
    with pytest.raises(ValueError, match="strictly inside"):
        density_fan(fitted, X, {}, "x", n_points=4, quantiles=(1.0,))


@pytest.mark.parametrize("builder", ["spread", "portfolio"])
def test_review_surface_zero_only_book_refuses(gaussian_case, builder):
    fitted, X, _ = gaussian_case
    with pytest.raises(ValueError, match="retain at least one row"):
        if builder == "spread":
            parameter_spread(fitted, X.head(2), sample_weight=np.zeros(2), threshold=1, n_bins=1)
        else:
            portfolio(fitted, X.head(2), weights=np.zeros(2), n_draws=2)


def test_review_prior_spread_keeps_physical_geometry_and_drops_extremes():
    X = pd.DataFrame({"mean": [0.0, 1e200, 10.0, 20.0, 30.0], "tail": [0.1, 1e200, 0.2, 0.8, 0.9]})
    counts = np.array([1.0, 0.0, 5.0, 1.0, 1.0])
    result = parameter_spread(_spread_stub("prior"), X, threshold=1, n_bins=2, sample_weight=counts)
    table = result.identically_predicted
    np.testing.assert_array_equal(table["n"], [2, 2])
    np.testing.assert_allclose(table["mean"], [50 / 6, 25])
    np.testing.assert_allclose(table[["p_lo", "p_hi"]], [[0.105, 0.195], [0.805, 0.895]])
    assert result.tail_quantile.counts.sum() == 4
    assert result.parameters["mean"].edges[-1] == 30.0


def test_review_nonfinite_density_refuses():
    with pytest.raises(ValueError, match="finite density"):
        _clipped_density(np.array([[np.nan, np.inf]]))


def test_review_sweep_and_reference_accept_mixed_categories():
    from superglm._frame import as_eager_frame
    from superglm.distributional.surfaces import _covariate_grid
    from superglm.distributional.terms import _reference_value

    unfitted = SimpleNamespace(compiled_predictors=())  # no term reads g with levels
    frame = as_eager_frame(pd.DataFrame({"g": [1, "b", 1, "a"]}))
    values, levels, positions = _covariate_grid(unfitted, frame, "g", 10)
    assert set(values) == {1, "a", "b"}
    assert len(levels) == len(positions) == 3
    assert _reference_value(unfitted, frame, "g") == 1


def test_term_effect_and_surfaces_hold_and_sweep_one_reference_row(gaussian_case) -> None:
    """A tied mode, a missing numeric value and a fitted level absent from the
    frame: ``term_effect`` and the surfaces hold and sweep the same values."""
    from superglm._frame import as_eager_frame
    from superglm.distributional import terms

    fitted, _, _ = gaussian_case
    # "b" comes first and ties "a"; "c" is a fitted level the frame lacks.
    X = pd.DataFrame({"x": [0.3, np.nan, -0.6, 0.8], "g": ["b", "a", "b", "a"]})

    term_frame, grid, _ = terms._sweep(fitted, as_eager_frame(X), "location", "x", 5)
    curves = risk_curves(fitted, X, {}, "x", n_points=5, n_draws=60, seed=1)
    # A tie goes to the level first in the fitted order; the range ignores the NaN.
    assert curves.reference == {"g": "a"}
    assert list(term_frame) == ["x"]
    assert terms._reference_value(fitted, as_eager_frame(X), "g") == "a"
    np.testing.assert_array_equal(grid, np.linspace(-0.6, 0.8, 5))
    np.testing.assert_array_equal(curves.x, grid)

    effect = terms.term_effect(fitted, X, "location", "g", simultaneous=False)
    swept = risk_curves(fitted, X, {}, "g", n_draws=60, seed=1)
    assert effect.levels == swept.levels == ("a", "b", "c")
    assert swept.reference == {"x": 0.3}  # the median of the three present values


def test_a_tie_goes_to_the_first_fitted_level_not_the_first_sorted() -> None:
    from superglm._frame import as_eager_frame
    from superglm.distributional.terms import _reference_value

    # A term whose raw labels are already its fitted levels.
    spec = SimpleNamespace(_levels=("c", "b", "a"), _resolve_predict_labels=lambda labels: labels)
    fitted = SimpleNamespace(
        compiled_predictors=(SimpleNamespace(compiled=SimpleNamespace(specs={"g": spec})),)
    )
    frame = as_eager_frame(pd.DataFrame({"g": ["a", "b", "a", "b"]}))
    assert _reference_value(fitted, frame, "g") == "b"


def test_a_grouped_column_is_held_at_its_most_frequent_group() -> None:
    """a, c and b hold 30, 35 and 40 rows; the group "ac" holds 65, so it is the
    reference, held at its most frequent member, although b is the commonest label."""
    from superglm._frame import as_eager_frame
    from superglm.distributional.terms import _reference_value

    to_group = {"a": "ac", "c": "ac"}
    spec = SimpleNamespace(
        _levels=("ac", "b"),
        _resolve_predict_labels=lambda labels: np.array(
            [to_group.get(label, label) for label in labels], dtype=object
        ),
    )
    fitted = SimpleNamespace(
        compiled_predictors=(SimpleNamespace(compiled=SimpleNamespace(specs={"g": spec})),)
    )
    frame = as_eager_frame(pd.DataFrame({"g": ["a"] * 30 + ["c"] * 35 + ["b"] * 40}))
    assert _reference_value(fitted, frame, "g") == "c"


def test_a_random_effect_column_is_held_at_its_first_tied_level() -> None:
    """A RandomEffect reads its raw labels as its levels, so a balanced panel's tie
    goes to its first fitted level and the surfaces still build a reference row."""
    from superglm import RandomEffect
    from superglm.distributional.terms import term_effect

    X, y = _gaussian_sample()
    X = X.assign(panel=np.tile(["s", "r", "q", "p"], len(X) // 4))
    fitted = (
        model_from_templates(
            family=GaussianLS(),
            predictors=[
                Predictor("location", {"x": Spline("cr", k=6)}),
                Predictor("scale", {"panel": RandomEffect()}),
            ],
        )
        .fit_reml(X, y)
        ._require_fitted()
    )
    curves = risk_curves(fitted, X, {}, "x", n_draws=60, seed=1)
    term_effect(fitted, X, "location", "x", simultaneous=False)
    assert curves.reference["panel"] == "p"


@pytest.mark.parametrize("unseen_rows", [50, 400])
def test_a_label_unseen_at_fit_does_not_stop_the_reference_row(unseen_rows) -> None:
    """Rows of "d" carry zero weight, so the fit never sees that level; a frame that
    still holds them takes its reference from the fitted levels, as documented, even
    where "d" is the commonest label."""
    from superglm.distributional.terms import term_effect

    X, y = _gaussian_sample()
    X.loc[: unseen_rows - 1, "g"] = "d"
    weight = np.where(X["g"] == "d", 0.0, 1.0)
    fitted = (
        model_from_templates(
            family=GaussianLS(),
            predictors=[
                Predictor("location", {"x": Spline("cr", k=6), "g": Categorical()}),
                Predictor("scale", {}),
            ],
        )
        .fit_reml(X, y, sample_weight=weight)
        ._require_fitted()
    )
    curves = risk_curves(fitted, X, {}, "x", n_draws=60, seed=1)
    term_effect(fitted, X, "location", "x", simultaneous=False)
    # The commonest label among the rows the fit saw; a tie goes to the first fitted
    # level, which for an inferred universe is the first sorted.
    assert curves.reference["g"] == X.loc[weight > 0, "g"].mode()[0]


def test_a_label_the_grouping_does_not_cover_is_never_the_reference() -> None:
    """A grouped unseen="base" term reads a label its grouping does not cover as NaN;
    that NaN holds the most rows but is no fitted level, so b is the reference."""
    from superglm._frame import as_eager_frame
    from superglm.distributional.terms import _reference_value

    to_group = {"a": "ac", "c": "ac", "b": "b"}
    spec = SimpleNamespace(
        _levels=("ac", "b"),
        _resolve_predict_labels=lambda labels: np.array(
            [to_group.get(label, np.nan) for label in labels], dtype=object
        ),
    )
    fitted = SimpleNamespace(
        compiled_predictors=(SimpleNamespace(compiled=SimpleNamespace(specs={"g": spec})),)
    )
    frame = as_eager_frame(pd.DataFrame({"g": ["d"] * 100 + ["a"] * 10 + ["b"] * 20}))
    assert _reference_value(fitted, frame, "g") == "b"
    # With no fitted level present, each label stands for itself.
    only_uncovered = as_eager_frame(pd.DataFrame({"g": ["d"] * 3 + ["e"]}))
    assert _reference_value(fitted, only_uncovered, "g") == "d"


@pytest.fixture(scope="module")
def grouped_case() -> tuple[DenseDistributionalModel, pd.DataFrame]:
    from superglm.features.grouping import collapse_levels

    X, y = _gaussian_sample()
    grouping = collapse_levels(X["g"], groups={"ac": ["a", "c"]})
    model = model_from_templates(
        family=GaussianLS(),
        predictors=[
            Predictor("location", {"x": Spline("cr", k=6), "g": Categorical(grouping=grouping)}),
            Predictor("scale", {}),
        ],
    ).fit_reml(X, y)
    return model._require_fitted(), X


def test_a_grouped_level_is_swept_through_one_of_its_original_labels(grouped_case) -> None:
    """A grouped term reads original labels, so its groups sweep through their members."""
    from superglm.distributional import terms

    fitted, X = grouped_case
    effect = terms.term_effect(fitted, X, "location", "g", simultaneous=False)
    curves = risk_curves(fitted, X, {}, "g", n_draws=60, seed=1)
    fan = density_fan(fitted, X, {}, "g")
    assert set(effect.levels) == set(curves.levels) == set(fan.levels) == {"ac", "b"}
    # The group reads its own effect, not the base level's: a = +0.3, c = 0 against b = -0.2.
    estimate = dict(zip(effect.levels, effect.effect, strict=True))
    assert estimate["ac"] - estimate["b"] > 0.2


def test_a_grouped_level_is_swept_through_a_label_every_term_has_seen() -> None:
    """A grouping built on more labels than the fit saw sweeps each group through a
    label in the frame, so an ungrouped term on the same column accepts it too."""
    from superglm.distributional import terms
    from superglm.features.grouping import collapse_levels

    X, y = _gaussian_sample()
    grouping = collapse_levels(X["g"], groups={"ac": ["a", "c"]})
    seen = (X["g"] != "a").to_numpy()
    X, y = X[seen].reset_index(drop=True), y[seen]
    fitted = (
        model_from_templates(
            family=GaussianLS(),
            predictors=[
                Predictor(
                    "location", {"x": Spline("cr", k=6), "g": Categorical(grouping=grouping)}
                ),
                Predictor("scale", {"g": Categorical()}),
            ],
        )
        .fit_reml(X, y)
        ._require_fitted()
    )
    effect = terms.term_effect(fitted, X, "location", "g", simultaneous=False)
    curves = risk_curves(fitted, X, {}, "g", n_draws=60, seed=1)
    fan = density_fan(fitted, X, {}, "g")
    assert set(effect.levels) == set(curves.levels) == set(fan.levels) == {"ac", "b"}


def test_a_tie_reads_raw_labels_in_the_terms_own_spelling() -> None:
    """Float labels 4.0 .. 1.0 are read as the ordered term's levels "4", "23" and "1",
    which hold 300 rows each; the tie goes to the first fitted level, 4, not to the
    first sorted label."""
    from superglm import OrderedCategorical
    from superglm._frame import as_eager_frame
    from superglm.distributional.terms import _reference_value, term_effect
    from superglm.features.grouping import collapse_levels

    band = np.repeat([4.0, 3.0, 2.0, 1.0], [300, 150, 150, 300])
    X = pd.DataFrame({"band": band})
    y = 0.1 * band + np.random.default_rng(7).standard_normal(band.size)
    grouping = collapse_levels(
        X["band"], groups={"23": ["2.0", "3.0"]}, order=["4.0", "3.0", "2.0", "1.0"]
    )
    term = OrderedCategorical(order=[4, 3, 2, 1], grouping=grouping)
    fitted = (
        model_from_templates(
            family=GaussianLS(),
            predictors=[Predictor("location", {"band": term}), Predictor("scale", {})],
        )
        .fit_reml(X, y)
        ._require_fitted()
    )
    assert _reference_value(fitted, as_eager_frame(X), "band") == 4.0
    # The sweep reads the frame's float labels through the term, one per fitted level.
    effect = term_effect(fitted, X, "location", "band", simultaneous=False)
    curves = risk_curves(fitted, X, {}, "band", n_draws=60, seed=1)
    assert list(effect.levels) == list(curves.levels) == ["4", "23", "1"]


def test_json_scalars_are_plain_values_and_nothing_unrepresentable() -> None:
    assert _json_scalar(None) is None
    assert _json_scalar(np.nan) is None
    assert _json_scalar(np.inf) is None
    assert _json_scalar(np.True_) is True
    assert _json_scalar(np.int64(3)) == 3
    assert _json_scalar(np.float64(2.5)) == 2.5
    assert _json_scalar(np.str_("a")) == "a"
    for value in (None, np.nan, np.True_, np.int64(3), np.float64(2.5), np.str_("a")):
        _assert_json_leaves(_json_scalar(value))


class _MeanlessFamily:
    """A distribution-function family that names no default prediction."""

    def __init__(self, family) -> None:
        self._family = family

    @property
    def parameters(self):
        return self._family.parameters

    def cdf(self, y, theta):
        return self._family.cdf(y, theta)

    def quantile(self, p, theta):
        return self._family.quantile(p, theta)


class _CdflessFamily:
    """A family with a default prediction but no distribution functions."""

    def __init__(self, family) -> None:
        self._family = family

    @property
    def parameters(self):
        return self._family.parameters

    @property
    def default_prediction_name(self) -> str:
        return self._family.default_prediction_name

    def default_prediction(self, theta):
        return self._family.default_prediction(theta)


# --------------------------------------------------------------------------- #
# grouped_ratio aggregation contract
# --------------------------------------------------------------------------- #


def test_grouped_ratio_is_a_ratio_of_sums_not_a_mean_of_ratios() -> None:
    # y = [2, 4] with weights [1, 3] is 14 / 4 = 3.5, not (2 + 4) / 2 = 3.0.
    weights = np.array([1.0, 3.0])
    response = np.array([2.0, 4.0])
    total, exposure, ratio = grouped_ratio(weights * response, weights, np.zeros(2, dtype=int))

    assert total.shape == exposure.shape == ratio.shape == (1,)
    assert total[0] == pytest.approx(14.0)
    assert exposure[0] == pytest.approx(4.0)
    assert ratio[0] == pytest.approx(3.5)
    assert ratio[0] != pytest.approx(float(np.mean(response)))


def test_grouped_ratio_separates_groups_and_pads_to_the_declared_count() -> None:
    weights = np.array([1.0, 3.0, 2.0, 2.0])
    response = np.array([2.0, 4.0, 10.0, 20.0])
    groups = np.array([0, 0, 1, 1])

    total, exposure, ratio = grouped_ratio(weights * response, weights, groups)
    np.testing.assert_allclose(total, [14.0, 60.0])
    np.testing.assert_allclose(exposure, [4.0, 4.0])
    np.testing.assert_allclose(ratio, [3.5, 15.0])

    padded = grouped_ratio(weights * response, weights, groups, n_groups=4)
    assert padded[0].shape == (4,)
    np.testing.assert_allclose(padded[0][:2], total)
    assert np.array_equal(padded[1][2:], np.zeros(2))
    assert np.all(np.isnan(padded[2][2:]))


def test_grouped_ratio_reports_an_empty_denominator_as_not_a_number() -> None:
    total, exposure, ratio = grouped_ratio(
        np.array([0.0, 5.0]), np.array([0.0, 2.0]), np.array([0, 1])
    )
    assert exposure[0] == 0.0
    assert math.isnan(float(ratio[0]))
    assert ratio[1] == pytest.approx(2.5)

    empty = grouped_ratio(np.zeros(0), np.zeros(0), np.zeros(0, dtype=int))
    assert all(part.shape == (0,) for part in empty)


def test_grouped_ratio_refuses_groups_it_cannot_index() -> None:
    numerator = np.array([1.0, 2.0])
    denominator = np.array([1.0, 1.0])
    groups = np.array([0, 1])

    with pytest.raises(ValueError, match="same number of rows"):
        grouped_ratio(numerator, np.array([1.0]), groups)
    with pytest.raises(ValueError, match="same number of rows"):
        grouped_ratio(numerator, denominator, np.array([0]))
    with pytest.raises(ValueError, match="one-dimensional"):
        grouped_ratio(numerator.reshape(2, 1), denominator, groups)
    with pytest.raises(ValueError, match="non-negative integer"):
        grouped_ratio(numerator, denominator, np.array([0.5, 1.5]))
    with pytest.raises(ValueError, match="non-negative integer"):
        grouped_ratio(numerator, denominator, np.array([0, -1]))
    with pytest.raises(ValueError, match="one-dimensional array of group codes"):
        grouped_ratio(numerator, denominator, groups.reshape(2, 1))
    with pytest.raises(ValueError, match="n_groups"):
        grouped_ratio(numerator, denominator, groups, n_groups=1)
    with pytest.raises(ValueError, match="finite"):
        grouped_ratio(np.array([1.0, np.inf]), denominator, groups)


# --------------------------------------------------------------------------- #
# Risk curves
# --------------------------------------------------------------------------- #


def test_risk_curves_sweep_the_training_range_with_ordered_quantiles(gaussian_case) -> None:
    fitted, X, _ = gaussian_case
    curves = risk_curves(fitted, X, {"g": "a"}, "x", n_points=40, n_draws=200, seed=3)

    assert isinstance(curves, RiskCurves)
    assert curves.kind == "risk_curves"
    assert curves.schema_version >= 1
    assert curves.covariate == "x"
    assert curves.levels is None
    assert curves.quantiles == (0.5, 0.9, 0.99)
    assert curves.values.shape == curves.lower.shape == curves.upper.shape == (3, 40)
    assert curves.x.shape == (40,)
    assert curves.x[0] == pytest.approx(float(X["x"].min()))
    assert curves.x[-1] == pytest.approx(float(X["x"].max()))
    assert np.all(np.diff(curves.x) > 0.0)
    assert curves.reference == {"g": "a"}
    assert curves.level == 0.9
    assert curves.n_draws == 200
    assert curves.seed == 3
    assert curves.covariance == "fixed"

    assert np.all(curves.values[0] < curves.values[1])
    assert np.all(curves.values[1] < curves.values[2])
    assert np.all(curves.lower <= curves.values)
    assert np.all(curves.values <= curves.upper)
    # One draw set for every quantile keeps the bands ordered as the curves are.
    assert np.all(np.diff(curves.lower, axis=0) > 0.0)
    assert np.all(np.diff(curves.upper, axis=0) > 0.0)


def test_risk_curves_share_one_posterior_draw_set_across_quantiles(gaussian_case) -> None:
    fitted, X, _ = gaussian_case
    curves = risk_curves(fitted, X, {"g": "b"}, "x", n_points=12, n_draws=150, seed=11, level=0.8)

    sweep = pd.DataFrame({"x": curves.x, "g": np.array(["b"] * 12, dtype=object)})
    shared = posterior_draws(fitted, 150, seed=11)
    for index, level in enumerate(curves.quantiles):
        bounds = posterior_bounds(fitted, sweep, ("quantile", level), level=0.8, draws=shared)
        assert np.array_equal(curves.values[index], bounds["estimate"].to_numpy())
        assert np.array_equal(curves.lower[index], bounds["lower"].to_numpy())
        assert np.array_equal(curves.upper[index], bounds["upper"].to_numpy())


def test_risk_curves_sweep_the_levels_of_a_non_numeric_covariate(gaussian_case) -> None:
    fitted, X, _ = gaussian_case
    curves = risk_curves(
        fitted, X, {"x": 0.4}, "g", quantiles=(0.5, 0.95), n_points=99, n_draws=120, seed=5
    )

    assert curves.levels == ("a", "b", "c")
    assert np.array_equal(curves.x, np.arange(3.0))
    assert curves.values.shape == (2, 3)
    assert curves.reference == {"x": 0.4}
    # The fitted level ordering is the simulated one: a above c above b.
    assert curves.values[0, 0] > curves.values[0, 2] > curves.values[0, 1]

    # The sweep really holds x at the reference value, not at zero or a median.
    held = pd.DataFrame({"x": np.full(3, 0.4), "g": np.array(["a", "b", "c"], dtype=object)})
    theta = fitted.predict_parameters(held)
    np.testing.assert_allclose(curves.values[1], fitted.family.quantile(np.full(3, 0.95), theta))


def test_risk_curves_default_the_columns_the_reference_leaves_out(gaussian_case) -> None:
    fitted, X, _ = gaussian_case
    mode = str(X["g"].mode().iat[0])
    defaulted = risk_curves(fitted, X, {}, "x", n_points=6, n_draws=60, seed=1)
    assert defaulted.reference == {"g": mode}

    named = risk_curves(fitted, X, {"g": mode}, "x", n_points=6, n_draws=60, seed=1)
    assert np.array_equal(defaulted.values, named.values)

    # A reference row of the training frame carries the swept covariate too; the
    # sweep overrides it rather than refusing the row.
    row = X.iloc[0]
    from_row = risk_curves(fitted, X, row, "x", n_points=6, n_draws=60, seed=1)
    assert "x" not in from_row.reference
    assert from_row.reference == {"g": row["g"]}

    numeric = risk_curves(fitted, X, {"g": "a"}, "g", n_points=3, n_draws=60, seed=1)
    assert numeric.reference["x"] == pytest.approx(float(np.median(X["x"].to_numpy())))


def test_risk_curves_refuse_a_reference_and_a_covariate_they_cannot_place(gaussian_case) -> None:
    fitted, X, _ = gaussian_case
    with pytest.raises(ValueError, match="not a column of the training frame"):
        risk_curves(fitted, X, {"nonesuch": 1.0}, "x", n_points=4, n_draws=60)
    with pytest.raises(ValueError, match="does not use"):
        risk_curves(fitted, X.assign(unused=1.0), {}, "unused", n_points=4, n_draws=60)
    with pytest.raises(ValueError, match="at least one quantile"):
        risk_curves(fitted, X, {}, "x", quantiles=(), n_points=4, n_draws=60)
    with pytest.raises(ValueError, match="distinct"):
        risk_curves(fitted, X, {}, "x", quantiles=(0.5, 0.5), n_points=4, n_draws=60)
    with pytest.raises(ValueError, match="at least two"):
        risk_curves(fitted, X, {}, "x", n_points=1, n_draws=60)
    with pytest.raises(ValueError, match="strictly inside"):
        risk_curves(fitted, X, {}, "x", quantiles=(1.5,), n_points=4, n_draws=60)
    with pytest.raises(TypeError, match="mapping or a pandas Series"):
        risk_curves(fitted, X, 0.5, "x", n_points=4, n_draws=60)


def test_risk_curves_to_json_emits_plain_values(gaussian_case) -> None:
    fitted, X, _ = gaussian_case
    payload = risk_curves(fitted, X, {"g": "a"}, "x", n_points=5, n_draws=60, seed=2).to_json()

    _assert_json_leaves(payload)
    assert payload["kind"] == "risk_curves"
    assert payload["levels"] is None
    assert len(payload["x"]) == 5
    assert len(payload["values"]) == len(payload["lower"]) == len(payload["upper"]) == 3
    assert all(len(row) == 5 for row in payload["values"])
    assert payload["reference"] == {"g": "a"}

    levels = risk_curves(fitted, X, {"x": 0.0}, "g", n_points=5, n_draws=60, seed=2).to_json()
    _assert_json_leaves(levels)
    assert levels["levels"] == ["a", "b", "c"]


# --------------------------------------------------------------------------- #
# Density fan
# --------------------------------------------------------------------------- #


def test_density_fan_integrates_to_one_over_the_swept_range(gaussian_case) -> None:
    fitted, X, _ = gaussian_case
    fan = density_fan(fitted, X, {"g": "a"}, "x", n_points=20, n_y=200)

    assert isinstance(fan, DensityFan)
    assert fan.kind == "density_fan"
    assert fan.covariate == "x"
    assert fan.levels is None
    assert fan.x.shape == (20,)
    assert fan.y_grid.shape == (200,)
    assert np.all(np.diff(fan.y_grid) > 0.0)
    assert fan.density.shape == (20, 200)
    assert np.all(fan.density >= 0.0)
    assert fan.quantile_levels == (0.5, 0.9, 0.99)
    assert fan.quantiles is not None and fan.quantiles.shape == (3, 20)
    assert np.all(np.diff(fan.quantiles, axis=0) > 0.0)
    assert fan.to_json()["quantiles"] is not None
    assert (
        density_fan(fitted, X, {"g": "a"}, "x", n_points=4, n_y=24, quantiles=None).quantiles
        is None
    )

    theta = fitted.predict_parameters(pd.DataFrame({"x": fan.x, "g": ["a"] * 20}))
    lower = fitted.family.quantile(np.full(20, 0.001), theta)
    upper = fitted.family.quantile(np.full(20, 0.999), theta)
    assert fan.y_grid[0] == pytest.approx(float(lower.min()))
    assert fan.y_grid[-1] == pytest.approx(float(upper.max()))

    mass = integrate.trapezoid(fan.density, fan.y_grid, axis=1)
    assert np.all(np.abs(mass - 1.0) < 0.02)

    payload = fan.to_json()
    _assert_json_leaves(payload)
    assert len(payload["density"]) == 20
    assert all(len(row) == 200 for row in payload["density"])


def test_density_fan_sweeps_levels_and_refuses_a_short_grid(gamma_case) -> None:
    fitted, X, _ = gamma_case
    fan = density_fan(fitted, X, {"x": 0.5}, "g", n_points=7, n_y=150)

    assert fan.levels == ("a", "b")
    assert fan.density.shape == (2, 150)
    assert np.all(fan.y_grid > 0.0)
    mass = integrate.trapezoid(fan.density, fan.y_grid, axis=1)
    assert np.all(np.abs(mass - 1.0) < 0.02)

    with pytest.raises(ValueError, match="at least three"):
        density_fan(fitted, X, {}, "x", n_points=5, n_y=2)

    cdfless = SimpleNamespace(family=_CdflessFamily(fitted.family))
    with pytest.raises(NotImplementedError, match="cdf and a quantile"):
        density_fan(cdfless, X, {}, "x", n_points=5, n_y=50)


def test_clipped_density_clips_round_off_and_refuses_a_material_negative() -> None:
    values = np.array([[1.0, -1.0e-15], [0.5, 2.0]])
    clipped = _clipped_density(values)
    assert np.all(clipped >= 0.0)
    assert clipped[0, 1] == 0.0
    assert clipped[1, 1] == 2.0

    with pytest.raises(ValueError, match="negative density"):
        _clipped_density(np.array([[1.0, -0.25]]))


# --------------------------------------------------------------------------- #
# Parameter spread
# --------------------------------------------------------------------------- #


def test_parameter_spread_histograms_count_every_row(gamma_case) -> None:
    fitted, X, y = gamma_case
    threshold = float(np.quantile(y, 0.9))
    spread = parameter_spread(fitted, X, threshold=threshold, n_bins=10)

    assert isinstance(spread, Spread)
    assert spread.kind == "spread"
    assert spread.threshold == pytest.approx(threshold)
    assert spread.tail_p == 0.99
    assert spread.by == "mean"
    assert tuple(spread.parameters) == ("mean", "scale")
    for name, histogram in spread.parameters.items():
        assert isinstance(histogram, Histogram)
        assert histogram.counts.shape == (30,)
        assert histogram.counts.sum() == len(X)
        assert histogram.edges.shape == (31,)
        assert np.all(np.diff(histogram.edges) > 0.0), name
    assert spread.tail_quantile.counts.shape == (30,)
    assert spread.tail_quantile.counts.sum() == len(X)

    theta = fitted.predict_parameters(X)
    tail = fitted.family.quantile(np.full(len(X), 0.99), theta)
    assert spread.tail_quantile.edges[0] == pytest.approx(float(tail.min()))
    assert spread.tail_quantile.edges[-1] == pytest.approx(float(tail.max()))

    payload = spread.to_json()
    _assert_json_leaves(payload)
    assert set(payload["parameters"]) == {"mean", "scale"}
    assert len(payload["identically_predicted"]["bin"]) == 10


def test_spread_keeps_identically_priced_as_a_deprecated_alias(gamma_case) -> None:
    """The renamed table still reads under its old name, in code and in payloads."""
    fitted, X, y = gamma_case
    spread = parameter_spread(fitted, X, threshold=float(np.quantile(y, 0.9)), n_bins=10)

    with pytest.warns(DeprecationWarning, match="identically_predicted"):
        alias = spread.identically_priced
    assert alias is spread.identically_predicted

    payload = spread.to_json()
    assert payload["identically_priced"] == payload["identically_predicted"]


def test_spread_builds_from_the_deprecated_keyword() -> None:
    """``identically_priced=`` builds and replaces as the new keyword does, with a warning."""
    old, new = {"bin": [0]}, {"bin": [1]}
    rest = {"threshold": 10.0, "by": "mean", "n_bins": 1}
    current = Spread({}, None, 0.99, identically_predicted=old, **rest)

    with pytest.warns(DeprecationWarning, match="identically_predicted"):
        built = Spread({}, None, 0.99, identically_priced=old, **rest)
    assert built.identically_predicted is old
    assert built == current

    with pytest.warns(DeprecationWarning, match="identically_predicted"):
        replaced = dataclasses.replace(current, identically_priced=new)
    assert replaced.identically_predicted is new
    assert replaced == dataclasses.replace(current, identically_predicted=new)

    # The deprecated name, given, is the table, wherever the new one comes from.
    with pytest.warns(DeprecationWarning, match="identically_predicted"):
        both = Spread({}, None, 0.99, identically_predicted=old, identically_priced=new, **rest)
    assert both.identically_predicted is new


# pickle.dumps(protocol=4) of ``Spread({}, None, 0.99, identically_priced={"bin": [0],
# "n": [3]}, threshold=10.0, by="mean", n_bins=1)`` under the class as it stood at
# f16f470f5, before the rename. Plain Python values, so the bytes load under every
# supported NumPy and pandas.
_SPREAD_PICKLED_BEFORE_THE_RENAME = (
    b"\x80\x04\x95\xe5\x00\x00\x00\x00\x00\x00\x00\x8c superglm.distributional.surfaces"
    b"\x94\x8c\x06Spread\x94\x93\x94)\x81\x94}\x94(\x8c\nparameters\x94}\x94\x8c\rtail_quantile"
    b"\x94N\x8c\x06tail_p\x94G?\xef\xae\x14z\xe1G\xae\x8c\x12identically_priced\x94}\x94(\x8c"
    b"\x03bin\x94]\x94K\x00a\x8c\x01n\x94]\x94K\x03au\x8c\tthreshold\x94G@$\x00\x00\x00\x00"
    b"\x00\x00\x8c\x02by\x94\x8c\x04mean\x94\x8c\x06n_bins\x94K\x01\x8c\x04kind\x94\x8c\x06"
    b"spread\x94\x8c\x0eschema_version\x94K\x01ub."
)


def test_a_spread_pickled_before_the_rename_loads() -> None:
    """A Spread saved under the old field name loads with its table under the new one."""
    restored = pickle.loads(_SPREAD_PICKLED_BEFORE_THE_RENAME)
    assert restored.identically_predicted == {"bin": [0], "n": [3]}
    assert "identically_priced" not in vars(restored)
    assert restored == Spread({}, None, 0.99, {"bin": [0], "n": [3]}, 10.0, "mean", 1)


def test_identically_predicted_bins_are_equal_count_ratios_of_sums(gamma_case) -> None:
    fitted, X, y = gamma_case
    threshold = float(np.quantile(y, 0.9))
    rng = np.random.default_rng(4)
    weights = rng.gamma(2.0, 0.5, len(X))
    spread = parameter_spread(fitted, X, threshold=threshold, n_bins=20, sample_weight=weights)

    table = spread.identically_predicted
    assert list(table.columns) == [
        "bin",
        "n",
        "weight",
        "mean_lo",
        "mean_hi",
        "mean",
        "p_lo",
        "p_hi",
        "ratio",
    ]
    assert len(table) == 20
    assert table["bin"].tolist() == list(range(20))
    assert table["n"].sum() == len(X)
    assert table["n"].max() - table["n"].min() <= 1
    assert table["weight"].sum() == pytest.approx(float(weights.sum()))

    theta = fitted.predict_parameters(X)
    mean = np.asarray(fitted.family.default_prediction(theta))
    order = np.argsort(mean, kind="stable")
    codes = np.empty(len(mean), dtype=np.intp)
    unweighted = np.empty(20)
    for index, rows in enumerate(np.array_split(order, 20)):
        codes[rows] = index
        unweighted[index] = mean[rows].mean()
    expected = np.bincount(codes, weights=weights * mean, minlength=20) / np.bincount(
        codes, weights=weights, minlength=20
    )
    np.testing.assert_allclose(table["mean"].to_numpy(), expected)
    # The weighted ratio of sums is not the plain per-row mean it replaces.
    assert np.any(np.abs(table["mean"].to_numpy() - unweighted) > 1.0e-6)

    assert np.all(table["mean_lo"].to_numpy() <= table["mean"].to_numpy())
    assert np.all(table["mean"].to_numpy() <= table["mean_hi"].to_numpy())
    assert np.all(np.diff(table["mean_lo"].to_numpy()) > 0.0)

    exceedance = 1.0 - np.asarray(fitted.family.cdf(np.full(len(X), threshold), theta))
    np.testing.assert_allclose(
        table["p_lo"].to_numpy(), [np.quantile(exceedance[codes == b], 0.05) for b in range(20)]
    )
    assert np.all(table["p_lo"].to_numpy() <= table["p_hi"].to_numpy())
    assert np.all(table["ratio"].to_numpy() >= 1.0)
    assert np.isfinite(table["ratio"].to_numpy()).all()
    # Identically priced policies still differ many-fold in tail probability.
    assert table["ratio"].max() > 2.0


def test_parameter_spread_refuses_what_it_cannot_price(gamma_case) -> None:
    fitted, X, y = gamma_case
    threshold = float(np.quantile(y, 0.9))

    with pytest.raises(NotImplementedError, match="by='mean'"):
        parameter_spread(fitted, X, threshold=threshold, by="scale")
    with pytest.raises(ValueError, match="fewer rows than bins"):
        parameter_spread(fitted, X.head(5), threshold=threshold, n_bins=20)
    with pytest.raises(ValueError, match="n_bins"):
        parameter_spread(fitted, X, threshold=threshold, n_bins=0)
    with pytest.raises(ValueError, match="one weight per row"):
        parameter_spread(fitted, X, threshold=threshold, sample_weight=np.ones(3))
    with pytest.raises(ValueError, match="finite and non-negative"):
        parameter_spread(fitted, X, threshold=threshold, sample_weight=-np.ones(len(X)))
    with pytest.raises(ValueError, match="strictly inside"):
        parameter_spread(fitted, X, threshold=threshold, tail_p=1.0)

    meanless = SimpleNamespace(
        family=_MeanlessFamily(fitted.family),
        predict_parameters=fitted.predict_parameters,
    )
    with pytest.raises(NotImplementedError, match="default prediction"):
        parameter_spread(meanless, X, threshold=threshold)

    cdfless = SimpleNamespace(
        family=_CdflessFamily(fitted.family), predict_parameters=fitted.predict_parameters
    )
    with pytest.raises(NotImplementedError, match="needs a family with a cdf"):
        parameter_spread(cdfless, X, threshold=threshold)


# --------------------------------------------------------------------------- #
# Portfolio
# --------------------------------------------------------------------------- #


def test_portfolio_totals_are_ordered_and_segments_sum_to_the_total(gamma_case) -> None:
    fitted, X, _ = gamma_case
    book = portfolio(fitted, X, n_draws=120, by="g", seed=9, return_draws=True)

    assert isinstance(book, Portfolio)
    assert book.kind == "portfolio"
    assert book.by == "g"
    assert book.n_draws == 120
    assert book.seed == 9
    assert book.parameter_uncertainty is True
    assert book.total_draws is not None
    assert book.total_draws.shape == (120,)
    assert not book.total_draws.flags.writeable

    levels = list(book.total_quantiles)
    assert levels == [0.5, 0.9, 0.99]
    values = [book.total_quantiles[level] for level in levels]
    assert values == sorted(values)
    assert book.total_mean == pytest.approx(float(book.total_draws.mean()))
    # Posterior parameter uncertainty is common to every row, so it widens the
    # book total well beyond the plug-in simulation of the same draws.
    plug_in = portfolio(fitted, X, n_draws=120, by="g", seed=9, parameter_uncertainty=False)
    assert plug_in.parameter_uncertainty is False
    assert book.total_sd > 1.2 * plug_in.total_sd

    table = book.by_segment
    assert list(table.columns) == ["segment", "n", "mean_total", "q0.5", "q0.9", "q0.99"]
    assert table["segment"].tolist() == ["a", "b"]
    assert table["n"].sum() == len(X)
    assert float(table["mean_total"].sum()) == pytest.approx(book.total_mean, rel=1.0e-6)
    assert np.all(table["q0.5"].to_numpy() <= table["q0.99"].to_numpy())

    payload = book.to_json()
    _assert_json_leaves(payload)
    assert payload["quantiles"] == [0.5, 0.9, 0.99]
    assert payload["total_quantiles"] == values
    assert payload["by_segment"]["segment"] == ["a", "b"]
    assert len(payload["total_draws"]) == 120


def test_portfolio_segment_totals_hold_their_own_rows_under_chunking(gamma_case) -> None:
    # A predictive total is not chunk-invariant -- the uniforms are drawn per
    # chunk -- so each segment is checked against the plug-in expectation of the
    # rows it owns, which a mis-attributed chunk would miss by many draws' worth.
    fitted, X, _ = gamma_case
    theta = np.asarray(fitted.predict_parameters(X))
    mean = np.asarray(fitted.family.default_prediction(theta))
    variance = (mean * theta[:, 1]) ** 2
    labels = X["g"].to_numpy()

    for chunk_rows in (None, 137):
        book = portfolio(
            fitted,
            X,
            n_draws=200,
            by="g",
            seed=2,
            parameter_uncertainty=False,
            chunk_rows=chunk_rows,
        )
        table = book.by_segment
        assert table["segment"].tolist() == ["a", "b"]
        for index, segment in enumerate(table["segment"]):
            rows = labels == segment
            assert int(table["n"].iat[index]) == int(rows.sum())
            expected = float(mean[rows].sum())
            deviation = math.sqrt(float(variance[rows].sum()))
            assert (
                abs(float(table["mean_total"].iat[index]) - expected) < 4.0 * deviation / 200**0.5
            )
            # Each segment's quantiles are quantiles of its own draws: the two
            # segments here sit eight of these deviations apart.
            assert abs(float(table["q0.5"].iat[index]) - expected) < 0.5 * deviation
            assert expected < float(table["q0.9"].iat[index]) < expected + 2.5 * deviation
            assert (
                float(table["q0.9"].iat[index])
                < float(table["q0.99"].iat[index])
                < expected + 4.0 * deviation
            )
        assert float(table["mean_total"].sum()) == pytest.approx(book.total_mean, rel=1.0e-9)


def test_portfolio_without_segments_keeps_only_the_total(gamma_case) -> None:
    fitted, X, _ = gamma_case
    # "south" comes first in the frame and second in the table: segments are
    # reported in label order, not in order of appearance.
    labels = np.where(np.arange(len(X)) % 3 == 0, "south", "north")
    total_only = portfolio(fitted, X, n_draws=30, seed=4, quantiles=(0.25, 0.75))

    assert total_only.by is None
    assert total_only.by_segment is None
    assert total_only.total_draws is None
    assert list(total_only.total_quantiles) == [0.25, 0.75]
    assert total_only.to_json()["by_segment"] is None

    labelled = portfolio(fitted, X, n_draws=30, seed=4, by=labels, quantiles=(0.25, 0.75))
    assert labelled.by is None
    assert labelled.by_segment["segment"].tolist() == ["north", "south"]
    assert labelled.by_segment["n"].tolist() == [
        int((labels == "north").sum()),
        int((labels == "south").sum()),
    ]
    assert total_only.total_mean == pytest.approx(labelled.total_mean, rel=1.0e-12)


def test_portfolio_refuses_a_segmentation_it_cannot_index(gamma_case) -> None:
    fitted, X, _ = gamma_case
    with pytest.raises(ValueError, match="one segment label per row"):
        portfolio(fitted, X, n_draws=20, by=np.array(["a", "b"]))
    first = np.where(np.arange(len(X)) == 0, None, "a")
    assert portfolio(fitted, X, n_draws=20, by=first).by_segment.n.tolist() == [len(X) - 1, 1]
    with pytest.raises(ValueError, match="not a column"):
        portfolio(fitted, X, n_draws=20, by="nonesuch")
    with pytest.raises(ValueError, match="distinct"):
        portfolio(fitted, X, n_draws=20, quantiles=(0.5, 0.5))
    with pytest.raises(ValueError, match="distinct"):
        # Distinct floats that share a column name are as ambiguous as duplicates.
        portfolio(fitted, X, n_draws=20, quantiles=(0.5, 0.5000000001))
    with pytest.raises(ValueError, match="at least one quantile"):
        portfolio(fitted, X, n_draws=20, quantiles=())
    with pytest.raises(ValueError, match="at least two"):
        portfolio(fitted, X, n_draws=1)


def test_portfolio_pays_each_row_on_its_own_prior_weighted_law(gamma_case) -> None:
    fitted, X, _ = gamma_case
    rng = np.random.default_rng(17)
    weights = rng.uniform(0.2, 1.0, len(X))
    theta = np.asarray(fitted.predict_parameters(X))
    mean = np.asarray(fitted.family.default_prediction(theta))
    paid = weights * mean
    # Shape ``w / cv^2`` and scale ``mean cv^2 / w`` keep the row's mean and
    # give ``Var(w Y) = w mean^2 cv^2``: the paid total is a sum of those.
    deviation = math.sqrt(float((weights * (mean * theta[:, 1]) ** 2).sum()))
    draws = 300

    book = portfolio(
        fitted, X, n_draws=draws, by="g", seed=5, parameter_uncertainty=False, weights=weights
    )
    assert abs(book.total_mean - float(paid.sum())) < 4.0 * deviation / math.sqrt(draws)

    unweighted = portfolio(fitted, X, n_draws=draws, by="g", seed=5, parameter_uncertainty=False)
    assert abs(unweighted.total_mean - float(mean.sum())) < 4.0 * math.sqrt(
        float(((mean * theta[:, 1]) ** 2).sum())
    ) / math.sqrt(draws)
    # Exposures under a year buy less cover, so the paid book is far below the
    # book the unit law simulates.
    assert book.total_mean < 0.9 * unweighted.total_mean

    labels = X["g"].to_numpy()
    table = book.by_segment
    for index, segment in enumerate(table["segment"]):
        rows = labels == segment
        segment_deviation = math.sqrt(
            float((weights[rows] * (mean[rows] * theta[rows, 1]) ** 2).sum())
        )
        assert abs(float(table["mean_total"].iat[index]) - float(paid[rows].sum())) < (
            4.0 * segment_deviation / math.sqrt(draws)
        )
    assert float(table["mean_total"].sum()) == pytest.approx(book.total_mean, rel=1.0e-9)

    # A book at full exposure is the book the primitive already simulated.
    ones = portfolio(
        fitted,
        X,
        n_draws=draws,
        by="g",
        seed=5,
        parameter_uncertainty=False,
        weights=np.ones(len(X)),
    )
    assert ones.total_mean == pytest.approx(unweighted.total_mean, rel=1.0e-12)

    # An unsegmented book pays the same total through the primitive's own
    # reduce, on the same simulated responses.
    total_only = portfolio(
        fitted, X, n_draws=draws, seed=5, parameter_uncertainty=False, weights=weights
    )
    assert total_only.by_segment is None
    assert total_only.total_mean == pytest.approx(book.total_mean, rel=1.0e-12)
    with pytest.raises(ValueError, match="one weight per row"):
        portfolio(fitted, X, n_draws=20, weights=np.ones(3))


def test_surfaces_pass_the_row_law_and_the_sweep_offsets_through(gamma_case) -> None:
    fitted, X, y = gamma_case
    family = fitted.family
    reference = {"x": 0.5, "g": "a"}
    points = 12

    # A risk curve is a reference policy at full exposure unless it is told
    # otherwise; an exposure below one widens the gamma at an unchanged mean.
    unit = risk_curves(
        fitted, X, reference, "x", quantiles=(0.9,), n_points=points, n_draws=64, seed=3
    )
    weighted = risk_curves(
        fitted,
        X,
        reference,
        "x",
        quantiles=(0.9,),
        n_points=points,
        n_draws=64,
        seed=3,
        weights=np.full(points, 0.4),
    )
    assert np.all(weighted.values[0] > unit.values[0])
    full = risk_curves(
        fitted,
        X,
        reference,
        "x",
        quantiles=(0.9,),
        n_points=points,
        n_draws=64,
        seed=3,
        weights=np.ones(points),
    )
    assert np.array_equal(full.values, unit.values)

    threshold = float(np.quantile(y, 0.9))
    exposure = np.full(len(X), 0.4)
    theta = np.asarray(fitted.predict_parameters(X))
    plain = parameter_spread(fitted, X, threshold=threshold, n_bins=10)
    spread = parameter_spread(fitted, X, threshold=threshold, n_bins=10, weights=exposure)
    tail = np.asarray(
        family.quantile_prior_weighted(np.full(len(X), 0.99), theta, exposure), dtype=float
    )
    assert spread.tail_quantile.edges[0] == pytest.approx(float(tail.min()))
    assert spread.tail_quantile.edges[-1] == pytest.approx(float(tail.max()))
    # The prior weight leaves the mean alone, so the prices the table bins by
    # do not move; the tail probability it reports beside them does.
    np.testing.assert_allclose(
        spread.identically_predicted["mean"].to_numpy(),
        plain.identically_predicted["mean"].to_numpy(),
    )
    assert not np.allclose(
        spread.identically_predicted["p_hi"].to_numpy(),
        plain.identically_predicted["p_hi"].to_numpy(),
    )

    # The density fan reads sweep offsets like every other prediction path.
    fan = density_fan(fitted, X, reference, "x", n_points=8, n_y=40)
    shifted = density_fan(
        fitted, X, reference, "x", n_points=8, n_y=40, offsets={"mean": np.full(8, 0.5)}
    )
    assert float(shifted.y_grid[-1]) > float(fan.y_grid[-1])
    assert not np.array_equal(shifted.density, fan.density)


def test_segment_totals_refuse_a_block_wider_than_the_rows_they_hold() -> None:
    accumulator = _SegmentTotals(_Segmentation(None, np.zeros(3, dtype=np.intp), ("a",)), 2)
    np.testing.assert_allclose(accumulator(np.ones((2, 3))), [3.0, 3.0])
    assert accumulator.cursor == 3
    np.testing.assert_allclose(accumulator.table([], (), rows=3)["mean_total"], [3.0])
    with pytest.raises(RuntimeError, match="did not see every row"):
        accumulator.table([], (), rows=4)
    with pytest.raises(RuntimeError, match="more rows than X has"):
        accumulator(np.ones((2, 1)))

    payer = _WeightedTotal(np.array([2.0, 3.0]))
    np.testing.assert_allclose(payer(np.ones((2, 2))), [5.0, 5.0])
    with pytest.raises(RuntimeError, match="more rows than X has"):
        payer(np.ones((2, 1)))
