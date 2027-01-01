"""A spline-by-factor level whose far rows all have response 0.

On the freMTPL2 screening-guide model, brand B12 has no claims past vehicle age
22.  On the book's uncorrected claim counts its VehAge curve took a smoothing
parameter near 1e-3, driven by a spike at age 0 that the corrupted block of
counts (``IDpol <= 24500``, see ``examples/fremtpl2_data.py``) puts there; on
the corrected counts there is no spike and the parameter is near 7.  Either
way, past 22 nothing in the data stops the curve: on the uncorrected counts it
fell until the predictor hit the log link's floor, pricing real policies at
``exp(-80)``, and the runtime warning named another term.  The build now finds the separated
range (``diagnostics.separation.separated_curve_support``) and holds the curve
at its value at the level's last nonzero response, in the fit and in
``predict()``, naming the term, the level and the range.
"""

import lzma
import pickle
import warnings
from contextlib import contextmanager, nullcontext
from functools import cache, partial
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    Constraint,
    ConvergenceWarning,
    SeparationError,
    SeparationWarning,
    Spline,
    SplineCategorical,
    SuperGLM,
)
from superglm.inference.covariance import covariance_quadratic_form

from . import _custom_margin_splines as custom_margins

U = np.finfo(np.float64).eps / 2


@cache
def separated_tail_design(seed=0, n=2000, n_tail=12):
    """Level C has a spike at x = 0 and, past its last x = 22, a few rows of response 0.

    Levels A and B reach the far x values with positive responses, so only
    C's curve is separated there.
    """
    rng = np.random.default_rng(seed)
    x = np.minimum(rng.geometric(0.15, size=n) - 1, 22).astype(float)
    f = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    w = rng.uniform(0.3, 1.0, size=n)
    eta = -2.0 + 0.03 * x - 0.002 * x**2 + np.where(f == "B", 0.2, 0.0)
    eta = eta + np.where((f == "C") & (x == 0), 1.5, 0.0)
    counts = rng.poisson(w * np.exp(eta)).astype(float)
    x_far = rng.uniform(23, 50, size=60).round()
    w_far = rng.uniform(0.3, 1.0, size=60)
    counts_far = np.maximum(rng.poisson(w_far * 0.4), 1).astype(float)
    x_tail = rng.uniform(30, 45, size=n_tail).round()
    w_tail = rng.uniform(0.3, 1.0, size=n_tail)
    X = pd.DataFrame(
        {
            "x": np.concatenate([x, x_far, x_tail]),
            "f": pd.Categorical(
                np.concatenate([f, rng.choice(["A", "B"], size=60), ["C"] * n_tail])
            ),
        }
    )
    w = np.concatenate([w, w_far, w_tail])
    counts = np.concatenate([counts, counts_far, np.zeros(n_tail)])
    return X, counts / w, w


def fit(X, y, w, base="most_exposed", unseen="error", **kwargs):
    model = SuperGLM(
        family="poisson",
        features={"x": Spline(n_knots=12), "f": Categorical(base=base, unseen=unseen)},
        interactions=[("x", "f")],
        **kwargs,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y, sample_weight=w)
    curve = [
        str(c.message)
        for c in caught
        if issubclass(c.category, SeparationWarning) and "spline-by-factor" in str(c.message)
    ]
    return model, curve


def level_minus_base(model, level, x):
    """The level's log relativity to base level A at each ``x``, read through ``predict``."""
    cats = ["A", "B", "C"]
    rows = pd.DataFrame({"x": x, "f": pd.Categorical([level] * len(x), categories=cats)})
    base = pd.DataFrame({"x": x, "f": pd.Categorical(["A"] * len(x), categories=cats)})
    return np.log(model.predict(rows)) - np.log(model.predict(base))


@cache
def separated_tail_fit(discrete=True, n_bins=256):
    return fit(*separated_tail_design(), discrete=discrete, n_bins=n_bins)


@pytest.mark.parametrize(
    "discrete, n_bins", [(True, 256), (True, 16), (False, 256)], ids=["d256", "d16", "exact"]
)
def test_separated_tail_is_held_at_the_last_nonzero_response(discrete, n_bins):
    X, _, _ = separated_tail_design()
    model, curve = separated_tail_fit(discrete, n_bins)

    assert len(curve) == 1
    line = next(row for row in curve[0].splitlines() if "level 'C'" in row)
    assert "'x:f'" in line
    assert "every response 0" in line
    assert "held at its value at x 22" in line
    tail_x = X["x"].to_numpy()[-12:]
    assert f"x {tail_x.min():g} to {tail_x.max():g} (12 rows" in line

    # Past x = 22 level C's curve is its value at 22, exactly: the held rows
    # read the same basis row.  Each side is a sum of a few O(1) terms, so the
    # two agree to a few dozen roundings of numbers below 16.
    far = np.array([25.0, 30.0, 38.0, 45.0, 50.0])
    held = level_minus_base(model, "C", far)
    edge = level_minus_base(model, "C", np.array([22.0]))
    np.testing.assert_allclose(held, np.full_like(far, edge[0]), rtol=0, atol=64 * U * 16)


def test_a_column_with_few_distinct_values_is_scored_once_per_value(monkeypatch):
    """Table-lookup scoring evaluates each distinct value once and matches row-wise scores.

    Across 4,040 rows with 101 distinct covariate values, a mismatch on either free or separated
    held levels would change ``predict`` outputs for spline-by-categorical interactions.
    """
    model, _ = separated_tail_fit()
    ispec = model._interaction_specs["x:f"]
    beta = np.concatenate(
        [model.result.beta[g.sl] for g in model._groups if g.feature_name == "x:f"]
    )
    x = np.tile(np.linspace(0.0, 50.0, 101), 40)
    level = np.resize(np.array(["A", "B", "C"], dtype=object), len(x))
    # Periods 101 and 3 are coprime, so (x, level) repeats every 303 rows.
    period = 101 * 3
    one_cycle = np.concatenate(
        [ispec.score(x[i : i + 2], level[i : i + 2], beta) for i in range(0, period - 1, 2)]
        + [ispec.score(x[period - 1 : period], level[period - 1 : period], beta)]
    )
    alone = np.resize(one_cycle, len(x))
    evaluated = []
    raw_rows = SplineCategorical._raw_rows
    monkeypatch.setattr(
        SplineCategorical,
        "_raw_rows",
        lambda self, values: evaluated.append(len(values)) or raw_rows(self, values),
    )
    np.testing.assert_allclose(ispec.score(x, level, beta), alone, rtol=0, atol=64 * U * 16)
    assert evaluated and max(evaluated) <= 101


@pytest.mark.pins_behaviour
def test_a_quote_in_a_batch_is_the_quote_alone_where_a_level_is_a_band_beside_a_number():
    """Batch and single-row predictions must match when a numeric level sits beside intervals.

    Here ``0`` is a distinct level alongside the interval ``(-0.001, 100.0]`` that contains it;
    if the lookup table placed ``0`` inside that interval, batch predictions would differ from
    predicting the same row alone.
    """
    rng = np.random.default_rng(42)
    age, amount = rng.integers(18, 81, 900), np.resize([0, 50, 250], 900)
    bands = pd.cut(amount, [0, 100, 1000], include_lowest=True)
    label = np.asarray(bands, dtype=object)
    label[amount == 0] = 0
    X = pd.DataFrame({"x": age, "f": label})
    eta = np.array([0.1, -0.45, 0.3])[np.resize([0, 1, 2], 900)] * np.sin((age - 40) / 10.0)
    levels = [0, *bands.categories]
    features = {"x": Spline(n_knots=5), "f": Categorical(base="first", levels=levels)}
    model = SuperGLM(family="gamma", features=features, interactions=[("x", "f")])
    model.fit(X, rng.gamma(80, np.exp(eta) / 80))
    for level in levels:
        rows = pd.DataFrame({"x": [47] * 30, "f": pd.Series([level] * 30, dtype=object)})
        alone = model.predict(rows.iloc[:1])[0]
        np.testing.assert_allclose(model.predict(rows), alone, rtol=1e-12)


def test_level_log_deviations_hold_a_separated_level_as_score_does():
    """The tabulated curve of a separated level is the held one, not the free spline.

    ``level_log_deviations`` feeds the rating-table export, which would
    otherwise ship cells past x = 22 that follow the free curve while
    ``predict`` holds it.
    """
    model, _ = separated_tail_fit()
    ispec = model._interaction_specs["x:f"]
    assert "C" in ispec._level_clip
    beta = np.concatenate(
        [model.result.beta[g.sl] for g in model._groups if g.feature_name == "x:f"]
    )

    x = np.linspace(0.0, 50.0, 101)
    deviations = ispec.level_log_deviations(x, beta)
    for j, level in enumerate(ispec._non_base):
        np.testing.assert_allclose(
            deviations[:, j],
            ispec.score(x, np.array([level] * len(x), dtype=object), beta),
            rtol=0,
            atol=64 * U * 16,
        )
    # The design rows that carry the covariance to the curve hold the level the
    # same way: row @ coefficients is the tabulated column.
    offset = 0
    for j, (level, rows) in enumerate(ispec.level_design_rows(x)):
        np.testing.assert_allclose(
            rows @ beta[offset : offset + rows.shape[1]],
            deviations[:, j],
            rtol=0,
            atol=64 * U * 16,
        )
        offset += rows.shape[1]
    assert offset == len(beta)
    # The held range is where a free curve would differ.
    j = ispec._non_base.index("C")
    free = ispec._spline_spec._raw_basis_matrix(x[x > 22.0])
    raw = dict(ispec._level_raw_coefficients(beta))["C"]
    assert np.abs(deviations[x > 22.0, j] - free @ raw).max() > 1e-6


def test_ignore_leaves_the_curve_free():
    X, y, w = separated_tail_design()
    model, curve = fit(X, y, w, discrete=True, separation="ignore")
    assert curve == []
    held = level_minus_base(model, "C", np.array([45.0]))
    edge = level_minus_base(model, "C", np.array([22.0]))
    # The free curve keeps walking past its data, which is the behaviour the
    # hold replaces: it ends well below its value at 22.
    assert held[0] < edge[0] - 1.0


def test_error_mode_refuses_the_separated_curve():
    X, y, w = separated_tail_design()
    with pytest.raises(SeparationError, match=r"'x:f', level 'C'"):
        fit(X, y, w, discrete=True, separation="error")


def test_a_fit_without_separation_is_unchanged():
    """Every level has a positive response at every x it reaches: nothing is held."""
    rng = np.random.default_rng(3)
    n = 1500
    x = rng.integers(0, 15, size=n).astype(float)
    f = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    w = rng.uniform(0.5, 1.0, size=n)
    counts = rng.poisson(w * np.exp(0.4 + 0.03 * x)).astype(float)
    X = pd.DataFrame({"x": x, "f": pd.Categorical(f)})
    occupied = pd.Series(counts).groupby([X["x"], X["f"]], observed=True).transform("max")
    assert occupied.min() > 0, "fixture must anchor every (level, x) cell"

    scanned, curve = fit(X, counts / w, w, discrete=True)
    plain, _ = fit(X, counts / w, w, discrete=True, separation="ignore")
    assert curve == []
    np.testing.assert_array_equal(scanned.result.beta, plain.result.beta)
    np.testing.assert_array_equal(scanned.predict(X), plain.predict(X))


@cache
def interior_gap_design():
    """Level C has responses on [0, 10] and [30, 40] and only zeros between."""
    rng = np.random.default_rng(5)
    x = rng.integers(0, 41, size=2400).astype(float)
    f = rng.choice(["A", "B"], size=2400, p=[0.6, 0.4])
    x_c = np.concatenate([rng.integers(0, 11, size=400), rng.integers(30, 41, size=400)])
    x_gap = np.repeat(np.arange(14.0, 27.0, 2.0), 3)
    X = pd.DataFrame(
        {
            "x": np.concatenate([x, x_c.astype(float), x_gap]),
            "f": pd.Categorical(np.concatenate([f, ["C"] * (len(x_c) + len(x_gap))])),
        }
    )
    w = rng.uniform(0.5, 1.0, size=len(X))
    counts = rng.poisson(w * np.exp(0.3 + 0.01 * X["x"].to_numpy())).astype(float)
    counts[-len(x_gap) :] = 0.0
    return X, counts / w, w


def test_a_separated_range_between_nonzero_responses_is_interpolated():
    """Over the gap the fitted curve is the minimum-penalty join of its two sides.

    The directions only the gap's values move, ``free``, are held where the
    penalty alone puts them: ``free' Omega f = 0`` for level C's fitted raw
    curve ``f``.  The free fit (``separation="ignore"``) is not there.
    """
    from superglm.diagnostics.separation import separated_curve_support

    X, y, w = interior_gap_design()
    model, curve = fit(X, y, w, discrete=True)

    assert len(curve) == 1
    line = next(row for row in curve[0].splitlines() if "level 'C'" in row)
    assert "x 14 to 26 (21 rows" in line
    assert "held at the smooth interpolation of the curve on either side" in line

    level = (X["f"] == "C").to_numpy()
    values, idx = np.unique(X["x"].to_numpy()[level], return_inverse=True)
    lower = np.bincount(idx, weights=(y[level] <= 0.0), minlength=len(values)) > 0
    inside = np.bincount(idx, weights=(y[level] > 0.0), minlength=len(values)) > 0

    def penalty_gradient(fitted):
        spec = fitted._interaction_specs["x:f"]
        raw = np.asarray(spec._spline_spec._raw_basis_matrix(values), dtype=np.float64)
        separated, free = separated_curve_support(
            raw, np.eye(raw.shape[1]), lower & ~inside, np.zeros_like(inside), inside
        )
        np.testing.assert_array_equal(values[separated], np.arange(14.0, 27.0, 2.0))
        group = next(g for g in fitted._groups if g.name == "x:f[C]")
        r_inv = spec._R_inv_dict["C"]
        coefficients = fitted.result.beta[group.start : group.end]
        omega = np.asarray(spec._spline_spec._build_penalty(), dtype=np.float64)
        gradient = free.T @ omega @ (r_inv @ coefficients)
        # Rounding of the products that form it: a few dozen per entry, each
        # relative to the norms involved.
        bound = 64 * omega.shape[0] * U * np.linalg.norm(omega, 2)
        bound *= np.linalg.norm(r_inv, 2) * np.linalg.norm(coefficients)
        return np.max(np.abs(gradient)), bound

    held, bound = penalty_gradient(model)
    assert held <= bound
    free_fit, _ = fit(X, y, w, discrete=True, separation="ignore")
    loose, loose_bound = penalty_gradient(free_fit)
    assert loose > 1e6 * loose_bound, "the free fit is not at the minimum-penalty join"


def test_a_found_separation_is_reported_when_nothing_can_hold_it(monkeypatch):
    """When the held directions would fill the block, the range is still named."""
    import superglm.diagnostics.separation as separation

    monkeypatch.setattr(separation, "continuation_basis", lambda *args, **kwargs: None)
    X, y, w = interior_gap_design()
    model, curve = fit(X, y, w, discrete=True)
    assert len(curve) == 1
    line = next(row for row in curve[0].splitlines() if "level 'C'" in row)
    assert "x 14 to 26 (21 rows" in line
    assert "left to the smoothing penalty" in line


def test_a_separated_base_level_is_named():
    """The base level's curve is the main effect's, so it had no group and went unscanned.

    With level C as the factor's base its tail is now named, as the factor's
    base, and left to the smoothing penalty.
    """
    X, y, w = separated_tail_design()
    _, curve = fit(X, y, w, base="C", discrete=True)

    assert len(curve) == 1
    line = next(row for row in curve[0].splitlines() if "level 'C'" in row)
    assert "the factor's base" in line
    tail_x = X["x"].to_numpy()[-12:]
    assert f"x {tail_x.min():g} to {tail_x.max():g} (12 rows" in line
    assert "left to the smoothing penalty" in line


def main_and_curve_bases_disagree():
    """The base level A has responses off zero below x = 45 and none from 45 to 50.

    Most rows sit in [40, 50], so the interaction's quantile knots crowd
    there (one at 45.2) while the main effect's uniform knots leave a single
    segment from 42.9 to 50.  In the interaction's basis a curve can fall past
    45.2 and stay zero below it; the main effect's last segment is a cubic
    pinned by A's responses on [42.9, 45], so A's curve -- the main effect's
    -- cannot.
    """
    rng = np.random.default_rng(0)
    n = 3000
    dense = rng.uniform(size=n) < 0.6
    x = np.where(dense, rng.uniform(40.0, 50.0, size=n), rng.uniform(0.0, 40.0, size=n))
    f = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    w = rng.uniform(0.5, 1.0, size=n)
    counts = rng.poisson(w * 4.0).astype(float)
    counts[(f == "A") & (x >= 45.0)] = 0.0
    return pd.DataFrame({"x": x, "f": pd.Categorical(f)}), counts / w, w


def test_the_base_level_is_scanned_in_the_main_effects_basis():
    """A range the interaction's basis could separate but the main effect's cannot is not named.

    Scanned in the interaction's basis, A's range from 45.3 to 50 was named,
    and ``separation="error"`` refused the design though nothing could fall.
    """
    X, y, w = main_and_curve_bases_disagree()

    def model(separation):
        return SuperGLM(
            family="poisson",
            features={"x": Spline(n_knots=6), "f": Categorical(base="A")},
            interactions=[("x", "f")],
            discrete=True,
            separation=separation,
        )

    warned = model("warn")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warned.fit_reml(X, y, sample_weight=w)
    main_knots, curve_knots = warned._specs["x"]._knots, warned._interaction_specs["x:f"]._knots
    assert main_knots[-5] < 43.0 and 45.0 < curve_knots[-3] < 45.5
    named = [
        line
        for c in caught
        if issubclass(c.category, SeparationWarning)
        for line in str(c.message).splitlines()
        if "level 'A'" in line
    ]
    assert named == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model("error").fit_reml(X, y, sample_weight=w)


def test_a_base_level_finding_does_not_refuse_the_design():
    """The base's range is found on the main effect alone, so it is reported, never refused."""
    X, y, w = separated_tail_design()
    _, curve = fit(X, y, w, base="C", discrete=True, separation="error")
    assert len(curve) == 1
    line = next(row for row in curve[0].splitlines() if "level 'C'" in row)
    assert "the factor's base" in line and "approximate" in line
    policy, _, silence = curve[0].splitlines()[-1].partition("which it names and does not refuse.")
    assert policy and "warnings.filterwarnings(" in silence


def test_continuation_basis_holds_the_free_directions_at_minimum_penalty():
    from superglm.diagnostics.separation import continuation_basis

    rng = np.random.default_rng(0)
    k_raw = 9
    difference = np.diff(np.eye(k_raw), 2, axis=0)
    omega = difference.T @ difference  # null space: constants and lines
    projection = np.linalg.svd(rng.uniform(0.5, 1.5, (1, k_raw)))[2][1:].T  # centring
    omega_null = np.linalg.eigh(omega)[1][:, :2]
    projected_null = np.linalg.eigh(projection.T @ omega @ projection)[1][:, :1]
    bound = 64 * k_raw * U * np.linalg.norm(omega, 2)

    free = np.linalg.qr(rng.normal(size=(k_raw, 3)))[0]
    basis = continuation_basis(free, omega, omega_null, projection, projected_null)
    assert basis.shape == (k_raw - 1, k_raw - 1 - 3)
    np.testing.assert_allclose(basis.T @ basis, np.eye(basis.shape[1]), atol=64 * k_raw * U)
    np.testing.assert_allclose(free.T @ omega @ projection @ basis, 0.0, atol=bound)

    # A free straight line has no continuation: the block's own line is held at zero.
    line = np.arange(k_raw, dtype=np.float64) - (k_raw - 1) / 2
    free = np.linalg.qr(np.column_stack([line, rng.normal(size=k_raw)]))[0]
    basis = continuation_basis(free, omega, omega_null, projection, projected_null)
    assert basis.shape == (k_raw - 1, k_raw - 1 - 2)
    np.testing.assert_allclose(projected_null.T @ basis, 0.0, atol=64 * k_raw * U)


@pytest.mark.pins_behaviour
def test_a_range_the_free_directions_see_faintly_is_found_as_one_program_per_value_finds_it():
    """Pin the separated values found by the scan (36 to 42) to one bounded linear program per
    value (Geyer 2009, section 3.12), rebuilt from the freMTPL2 VehAge x Region R73 knots.

    Responses are zero at 16, 21 to 29, 31 and 36 to 42, and non-zero elsewhere up to 30. Free
    directions see x = 23 at 1.8e-7 of its row norm, where unbounded coefficients fail (HiGHS
    status 4); with bounded coefficients only 36 to 42 separate."""
    from scipy.optimize import linprog

    from superglm.diagnostics.separation import _unseen_directions, separated_curve_support
    from superglm.features.interaction import _varying_coefficient_spline_spec

    interior = [5.692, 11.385, 17.077, 22.769, 28.462, 34.154, 39.846, 45.538, 51.231]
    interior += [61.846, 68.615, 80.308]
    spec = _varying_coefficient_spline_spec(
        Spline(knots=interior, boundary=(0.0, 100.0)), np.arange(0.0, 101.0)
    )
    values = np.array([*range(32), *range(36, 43)], dtype=np.float64)
    raw = np.asarray(spec._raw_basis_matrix(values), dtype=np.float64)
    inside = np.isin(values, [*range(16), 17, 18, 19, 20, 30])
    found = separated_curve_support(
        raw, np.eye(raw.shape[1]), ~inside, np.zeros_like(inside), inside
    )
    assert found is not None
    np.testing.assert_array_equal(values[found[0]], np.arange(36.0, 43.0))

    free = _unseen_directions(raw[inside])
    edge = -(raw[~inside] @ free)
    # Drop rows invisible to free directions (16, 21, 22 are rounding) and normalise rows:
    # HiGHS allows 1e-7 slack, so 1e-5 clears solver noise 100-fold (smallest real move: 0.02).
    length = np.linalg.norm(edge, axis=1)
    seen = length > np.sqrt(2 * U) * np.linalg.norm(raw[~inside], axis=1)
    edge, at = edge[seen] / length[seen, None], values[~inside][seen]
    assert at[0] == 23.0
    alone = []
    for j in range(len(edge)):
        others = np.delete(edge, j, axis=0)
        program = linprog(
            -edge[j], A_ub=-others, b_ub=np.zeros(len(others)), bounds=[(-1, 1)] * free.shape[1]
        )
        assert program.status == 0
        if -program.fun > 1e-5:
            alone.append(at[j])
    assert alone == list(np.arange(36.0, 43.0))


def test_unseen_directions_does_not_form_the_left_factor_of_a_tall_matrix():
    """On the exact path the rows are a level's distinct covariate values, tens of thousands.

    A full SVD builds the M x M left factor: 288 MB here, 20 GB at 50,000 rows,
    for directions only the right factor holds.
    """
    import tracemalloc

    from superglm.diagnostics.separation import _unseen_directions

    rng = np.random.default_rng(0)
    rows = rng.normal(size=(6000, 12))
    rows[:, -2:] = rows[:, :2]  # two directions no row sees
    tracemalloc.start()
    try:
        free = _unseen_directions(rows)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert free.shape == (12, 2)
    np.testing.assert_allclose(rows @ free, 0.0, atol=64 * 12 * U * np.linalg.norm(rows, 2))
    # The left factor alone would be 500 times the input.
    assert peak < 64 * rows.nbytes


def _signed_rows(kind, rng):
    """``D = sign * X`` for a design that overlaps, separates completely or quasi-completely,
    overlaps by a margin of ``1e-3`` (near separation), or moves ten rows at once by
    less than the program tolerance and an eleventh, apart from those, by more (slight)."""
    if kind == "slight":
        # 0 <= u <= 9e-6 t and 0 <= v <= 2e-5 t, one or the other; the tolerance is 1e-5.
        return np.array([[1.0, 0.0, 0.0]] * 10 + [[0.0, 1.0, 0.0], [-1 / 9e-6, -1 / 2e-5, 1.0]])
    n, p = 60, 4
    X = np.column_stack([np.ones(n), rng.normal(size=(n, p - 1))])
    b = rng.normal(size=p)
    eta = X @ b
    if kind == "overlap":
        y = rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))
    elif kind == "complete":
        y = eta > 0.0
    elif kind == "quasi":
        # 20 rows on the hyperplane x'b = 0 with both responses: they hold it, the rest move.
        X[:20, -1] = -(X[:20, :-1] @ b[:-1]) / b[-1]
        y = X @ b > 0.0
        y[:20] = np.arange(20) % 2 == 0
    else:  # near: separated at 0 except one row of each response crossing by 1e-3
        x = np.r_[rng.uniform(0.1, 1.0, n // 2), -rng.uniform(0.1, 1.0, n // 2), 1e-3, -1e-3]
        X = np.column_stack([np.ones(len(x)), x])
        y = np.r_[np.ones(n // 2), np.zeros(n // 2), 0.0, 1.0] > 0.0
    return np.where(y, 1.0, -1.0)[:, None] * X


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("kind", ["overlap", "complete", "quasi", "near", "slight"])
def test_held_rows_decides_as_one_program_per_row(kind):
    """Pins what is held, which the cost of the scan must not change: the rows whose own
    program, maximising ``D_j a`` under ``D a >= 0`` in the box, clears the program tolerance
    (Geyer 2009, section 3.12; Konis 2007).  Overlap and the near-separated design move none,
    complete separation every row, quasi-complete separation every row off the hyperplane, and
    the slight one the row its neighbours hide in a program for them all."""
    from scipy.optimize import linprog

    from superglm.diagnostics.separation import _PROGRAM_TOL, _held_rows

    D = _signed_rows(kind, np.random.default_rng(11))
    unit = D / np.linalg.norm(D, axis=1, keepdims=True)
    box = [(-1.0, 1.0)] * D.shape[1]
    zero = np.zeros(len(D))
    reference = np.array(
        [-linprog(-row, A_ub=-unit, b_ub=zero, bounds=box).fun > _PROGRAM_TOL for row in unit]
    )
    expected = {
        "overlap": np.zeros(len(D), bool),
        "near": np.zeros(len(D), bool),
        "complete": np.ones(len(D), bool),
        "quasi": np.arange(len(D)) >= 20,
        "slight": np.arange(len(D)) == 10,
    }[kind]
    np.testing.assert_array_equal(reference, expected)
    np.testing.assert_array_equal(_held_rows(D), expected)


def test_a_program_that_fails_leaves_each_half_of_its_rows_to_another(monkeypatch):
    """HiGHS can fail the program over all of a level's rows and solve it over fewer."""
    import superglm.diagnostics.separation as separation

    D = _signed_rows("quasi", np.random.default_rng(11))
    real = separation._furthest_direction

    def fails_on_every_row(D, rows, near):
        return (None, near) if len(rows) == len(D) else real(D, rows, near)

    monkeypatch.setattr(separation, "_furthest_direction", fails_on_every_row)
    np.testing.assert_array_equal(separation._held_rows(D), np.arange(len(D)) >= 20)


@pytest.fixture
def program_rows(monkeypatch):
    """The rows of each linear program solved, in order."""
    import scipy.optimize

    sizes = []
    real = scipy.optimize.linprog

    def counted(*args, **kwargs):
        sizes.append(kwargs["A_ub"].shape[0])
        return real(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "linprog", counted)
    return sizes


@pytest.mark.parametrize("response", ["varies", "range"])
def test_the_programs_over_a_level_read_few_of_its_values(response, program_rows):
    """The programs over a spline level's 1,600 values read fewer rows than that between them,
    whether its responses vary throughout or are 0 past a point: few rows bind a program in
    twelve variables (Clarkson 1995).  They took two programs, or three, on every value.
    Mutation check: starting each from every value reads 3,200 and more."""
    from superglm.diagnostics.separation import _held_rows

    n = 1600
    x = np.linspace(0.0, 1.0, n)
    spec = Spline(n_knots=8)
    spec.build(x)
    raw = np.asarray(spec._raw_basis_matrix(x), dtype=np.float64)
    y = np.arange(n) % 2 == 0
    if response == "range":
        y[x > 0.6] = False
    held = _held_rows(np.where(y, 1.0, -1.0)[:, None] * raw)
    if response == "range":
        assert held.sum() > 0.3 * n
        assert x[held].min() > 0.6
    else:
        assert not held.any()
    assert program_rows
    assert sum(program_rows) < n


@pytest.mark.pins_behaviour
def test_a_counting_program_hit_the_certificate_rules_out_holds_no_row():
    """A level whose signed rows have an exact positive dual null vector cannot separate.

    Pins the scan helper ``_held_rows`` directly: when HiGHS moves rows by violating constraints
    within feasibility tolerance on eight alternating points, the certificate drops all hits.
    """
    from superglm.diagnostics.separation import _held_rows
    from superglm.features.spline import CardinalCRSpline

    spec = CardinalCRSpline(knots=[0.2, 0.4, 0.6, 0.8], boundary=(0.0, 1.0))
    spec.build(np.linspace(0.0, 1.0, 50))
    at = np.array([0.347, 0.37, 0.403, 0.4030002, 0.47, 0.588, 0.808, 0.952])
    raw = np.asarray(spec._raw_basis_matrix(at), dtype=np.float64)
    assert not _held_rows(np.where(np.arange(8) % 2 == 0, -1.0, 1.0)[:, None] * raw).any()


# ── A held level's main effect and curve ──────────────────────────────────

SAVED_V045 = Path(__file__).parent / "fixtures" / "saved_v0_45_0"


def held_level_book(cut=60.0, n=1500, lower=False):
    """Level B of Area has no claims from age ``cut`` up (below ``cut`` when ``lower``).

    Ages 18 to 90, a third of them under 30; the truth is
    ``exp(-0.3 + 0.6 exp(-(age - 18) / 12))`` times 1, 1.10 and 0.9 for A, B
    and C, Poisson. B's curve is held at its last (or first) claimed age.
    """
    rng = np.random.default_rng(20261209)
    young = rng.uniform(size=n) < 0.35
    age = np.where(young, rng.integers(18, 30, size=n), rng.integers(30, 91, size=n)).astype(float)
    area = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    eta = -0.3 + 0.6 * np.exp(-(age - 18) / 12.0)
    eta += np.where(area == "B", np.log(1.10), np.where(area == "C", np.log(0.9), 0.0))
    y = rng.poisson(np.exp(eta)).astype(float)
    y[(area == "B") & ((age < cut) if lower else (age >= cut))] = 0.0
    return pd.DataFrame({"DrivAge": age, "Area": area}), y


@cache
def fitted_held_level(method, shared=False, cut=60.0, lower=False, **options):
    with shared_centring() if shared else nullcontext():
        return held_level_fit(*held_level_book(cut, lower=lower), method, **options)


def held_level_fit(X, y, method="fit_reml", *, spline=None, area=None, **options):
    """DrivAge, Area with base A, and a DrivAge curve for each other level of Area."""
    model = SuperGLM(
        family="poisson",
        features={
            "DrivAge": Spline(n_knots=10) if spline is None else spline,
            "Area": Categorical(base="A") if area is None else area,
        },
        interactions=[("DrivAge", "Area")],
        **options,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        getattr(model, method)(X, y)
    return model


@contextmanager
def shared_centring():
    """Fit with a held level's curve centred as an unheld level's is: the same model, other coordinates."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            SplineCategorical, "_centred_as_scored", lambda self, info, *a: info, raising=False
        )
        yield


def predicted_log_ratio(model, X, level="B", base="A", column="Area"):
    """Each row's log prediction as ``level`` less its log prediction as ``base``.

    Only the factor and its curves tell the two apart, so this is the level's
    main effect plus its curve as scored at the row's covariate.
    """
    as_level = model.predict(X.assign(**{column: level}))
    as_base = model.predict(X.assign(**{column: base}))
    return np.log(as_level) - np.log(as_base)


def shown_main_effect(model, name="Area[B]", feature="Area", level="B"):
    """The level's summary row, and its main effect on the log scale as ``relativities()`` shows it."""
    row = next(r for r in model.summary()._coef_rows if r.name == name)
    table = model.relativities()[feature].set_index("level")
    return row, float(np.log(table.loc[level, "relativity"]))


def decomposition_tolerance(log_ratio):
    """What separates two readings of one prediction on the log scale: rounding, not the fit.

    Each reading sums a few terms, the curve's through its fitted map over the
    level's basis, and the largest of them past a hold runs to tens on the log
    scale, so allow 2**12 roundings of the prediction's own size.
    """
    return 2.0**12 * U * (1.0 + np.abs(log_ratio).max())


@pytest.mark.parametrize("lower", [False, True], ids=["upper", "lower"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize(
    "discrete, n_bins", [(False, 256), (True, 256), (True, 16)], ids=["exact", "d256", "d16"]
)
def test_a_held_levels_main_effect_is_its_average_relativity_as_predicted(
    lower, method, discrete, n_bins
):
    """B's main effect is B's relativity to A as ``predict`` gives it, averaged over the book.

    No row of B reads its curve past the held age, yet the curve was centred
    over the book on that part, which only the penalty sets. The main effect
    took the difference: on the upper book under ``fit_reml`` it read 2.9e-4
    (summary p 0.013) against a curve of 3,828 at age 18, where B's predicted
    average is 0.443; on the lower book 1.9e-37. Centred on the curve as
    scored, the main effect is that average, and the curve that
    ``relativities()`` and ``plot_data()`` show is the rest of the prediction.
    """
    cut = 40.0 if lower else 60.0
    X, _ = held_level_book(cut, lower=lower)
    model = fitted_held_level(method, False, cut, lower, discrete=discrete, n_bins=n_bins)
    assert list(model._interaction_specs["DrivAge:Area"]._level_clip) == ["B"]

    log_ratio = predicted_log_ratio(model, X)
    tol = decomposition_tolerance(log_ratio)
    row, table = shown_main_effect(model)
    assert abs(row.coef - log_ratio.mean()) <= tol
    assert abs(table - row.coef) <= tol

    curve = model.relativities()["DrivAge:Area[B]"]
    ages = pd.DataFrame({"DrivAge": curve["x"].to_numpy()})
    np.testing.assert_allclose(
        np.log(curve["relativity"].to_numpy()) + row.coef,
        predicted_log_ratio(model, ages),
        rtol=0,
        atol=tol,
    )
    effect = model.plot_data("DrivAge:Area")["effect"]
    np.testing.assert_allclose(
        effect.loc[effect["Area"] == "B", "relativity"].to_numpy(),
        curve["relativity"].to_numpy(),
        rtol=tol,
        atol=0,
    )


def test_a_held_level_is_centred_on_every_row_when_the_book_spans_several_blocks(monkeypatch):
    """The 73 ages of the book span eleven blocks of seven, the last one short."""
    monkeypatch.setattr("superglm.features.interaction._CENTRING_BLOCK_ROWS", 7)
    X, y = held_level_book()
    model = held_level_fit(X, y, "fit")
    log_ratio = predicted_log_ratio(model, X)
    row, _ = shown_main_effect(model)
    assert abs(row.coef - log_ratio.mean()) <= decomposition_tolerance(log_ratio)


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_held_levels_summary_row_is_the_predicted_contrast_and_its_standard_error(method):
    """The summary's ``Area[B]`` is the book-average contrast, with that contrast's standard error.

    The oracle is the fit with B's curve centred as an unheld level's is (the
    same model in other coordinates): the contrast ``c' beta``, where ``c`` is
    B's main-effect indicator plus B's curve rows averaged over the book at
    their clipped ages, and its standard error ``sqrt(c' V c)`` from that fit's
    whole coefficient covariance, the main effect's covariance with the curve
    included. Before, the row read the main effect alone: -8.15 (SE 3.27)
    against a contrast of -0.81 under ``fit_reml``.
    """
    X, _ = held_level_book()
    old = fitted_held_level(method, True)
    spec = old._interaction_specs["DrivAge:Area"]
    groups = {g.name: g for g in old._groups}
    contrast = np.zeros(len(old.result.beta))
    contrast[groups["Area"].start + list(old._specs["Area"]._non_base).index("B")] = 1.0
    curve = groups["DrivAge:Area[B]"]
    rows = dict(spec.level_design_rows(X["DrivAge"].to_numpy()))["B"]
    contrast[curve.start : curve.end] = rows.mean(axis=0)
    covariance, _ = old._coef_covariance

    new = fitted_held_level(method)
    row, _ = shown_main_effect(new)
    # Two fits of one model from different coordinates agree to the solver's
    # tolerance, not to rounding.
    assert row.coef == pytest.approx(contrast @ old.result.beta, rel=1e-6)
    assert row.se == pytest.approx(
        np.sqrt(covariance_quadratic_form(covariance, contrast)), rel=1e-5
    )


def test_a_cap_on_a_held_level_bounds_its_average_relativity_as_predicted():
    """A cap on Area bounds B's average relativity as predicted, the number its table shows.

    With the centring every unheld curve has, the cap binds a main effect that has
    taken the mean of B's curve past the hold, where no row reads it: shown at 1.0,
    while B predicts at 1.07 of A on average. It binds on the predicted average
    itself, so B's predictions fall. The owner accepted this: a cap bounds a
    number with a meaning. The data determine that number, so the summary gives
    its standard error, from the covariance with no cap row held.
    """
    # The reference predictions below are pinned to n=5000.
    X, y = held_level_book(n=5000)
    quotes = pd.DataFrame({"DrivAge": [45.0, 59.0], "Area": "B"})

    def capped():
        return Categorical(base="A", constraint=Constraint.fit.cap(0.7, 1.0))

    with shared_centring():
        before = held_level_fit(X, y, "fit", area=capped())
    after = held_level_fit(X, y, "fit", area=capped())
    assert before.result.converged and after.result.converged

    log_ratio = predicted_log_ratio(after, X)
    tol = decomposition_tolerance(log_ratio)
    row, _ = shown_main_effect(after)
    assert abs(row.coef - log_ratio.mean()) <= tol
    assert abs(row.coef) <= tol
    assert np.isfinite(row.se) and row.se > 0.0
    assert np.exp(predicted_log_ratio(before, X).mean()) > 1.05
    np.testing.assert_allclose(before.predict(quotes), [0.9028, 0.8376], rtol=2e-3)
    np.testing.assert_allclose(after.predict(quotes), [0.8964, 0.7280], rtol=2e-3)


@pytest.mark.parametrize(
    "spline, extrapolation", [("WrappedPSpline", "extend"), ("ContinuingPSpline", "clip")]
)
def test_a_held_level_on_a_custom_spline_is_centred_on_the_basis_its_curve_reads(
    spline, extrapolation
):
    """A subclass's curves read its ``_raw_basis_matrix``, so the centring reads it too.

    With ``boundary=(30, 85)`` inside the book that basis differs from the
    policy's basis the main effect reads, past the boundary. Centred on the
    main effect's evaluator at the clipped ages, ``WrappedPSpline``'s B read a
    main effect of 0.0517 against a predicted average of 0.447.
    """
    X, y = held_level_book()
    spec = getattr(custom_margins, spline)(
        n_knots=10, boundary=(30.0, 85.0), extrapolation=extrapolation
    )
    model = held_level_fit(X, y, "fit", spline=spec)
    assert list(model._interaction_specs["DrivAge:Area"]._level_clip) == ["B"]
    log_ratio = predicted_log_ratio(model, X)
    row, table = shown_main_effect(model)
    assert abs(row.coef - log_ratio.mean()) <= decomposition_tolerance(log_ratio)


def test_a_level_held_inside_and_past_its_last_response_is_centred_as_scored():
    """Level C, held between its responses and past the last, is centred as scored, predictions kept.

    The interior hold's continuation is composed on the level's own centring,
    so the fit is the one with the shared centring, moved by a constant.
    """
    X, y, w = interior_gap_design()
    y = np.where((X["f"] == "C").to_numpy() & (X["x"].to_numpy() > 34.0), 0.0, y)
    with shared_centring():
        old, _ = fit(X, y, w, base="A", discrete=True)
    model, curve = fit(X, y, w, base="A", discrete=True)
    spec = model._interaction_specs["x:f"]
    assert spec._level_clip == {"C": (-np.inf, 34.0)}
    line = next(row for row in curve[0].splitlines() if "level 'C'" in row)
    assert "held at the smooth interpolation of the curve on either side" in line

    log_ratio = predicted_log_ratio(model, X, level="C", column="f")
    row, _ = shown_main_effect(model, "f[C]", "f", "C")
    assert abs(row.coef - log_ratio.mean()) <= decomposition_tolerance(log_ratio)
    quotes = pd.DataFrame(
        {
            "x": np.tile(np.arange(-2.0, 45.0), 3),
            "f": pd.Categorical(np.repeat(["A", "B", "C"], 47), categories=["A", "B", "C"]),
        }
    )
    np.testing.assert_allclose(model.predict(quotes), old.predict(quotes), rtol=1e-8, atol=0)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize(
    "discrete, n_bins", [(False, 256), (True, 256), (True, 16)], ids=["exact", "d256", "d16"]
)
def test_centring_a_held_curve_as_scored_moves_no_prediction(method, discrete, n_bins):
    """Pins that the held curve's centring moves no prediction where nothing bounds B's main effect.

    The two centrings differ by a constant, which B's main effect takes, and the
    curve's derivative penalty does not see a constant, so both coordinates fit
    one model: the same predictions on every level, inside the data, past the hold
    and outside the data, and the same smoothing parameters.
    """
    old = fitted_held_level(method, True, discrete=discrete, n_bins=n_bins)
    new = fitted_held_level(method, discrete=discrete, n_bins=n_bins)
    ages = np.arange(10.0, 101.0)
    quotes = pd.DataFrame(
        {"DrivAge": np.tile(ages, 3), "Area": np.repeat(["A", "B", "C"], ages.size)}
    )
    np.testing.assert_allclose(new.predict(quotes), old.predict(quotes), rtol=1e-8, atol=0)
    if method == "fit_reml":
        assert new._reml_lambdas.keys() == old._reml_lambdas.keys()
        for name, value in old._reml_lambdas.items():
            assert new._reml_lambdas[name] == pytest.approx(value, rel=1e-6)


@pytest.mark.pins_behaviour
def test_a_held_level_model_saved_by_0_45_quotes_and_reports_as_saved():
    """Pins that a model saved by v0.45.0 with a held level quotes and reports as it did.

    Its curve is scored through the fitted maps saved with it, so its predictions,
    main effect and curve are those of the release; a refit centres the curve
    as scored. Written by ``scripts/make_saved_v045_held_level_fixture.py``.
    """
    with lzma.open(SAVED_V045 / "held_level.pkl.xz", "rb") as handle:
        record = pickle.load(handle)
    model = record["model"]
    np.testing.assert_allclose(
        model.predict(record["quotes"]), record["prediction"], rtol=1e-12, atol=0
    )
    relativities = model.relativities()
    pd.testing.assert_frame_equal(relativities["Area"], record["main_effect"], rtol=1e-12)
    pd.testing.assert_frame_equal(relativities["DrivAge:Area[B]"], record["curve"], rtol=1e-12)


def test_superlss_keeps_the_centring_every_curve_has_for_a_held_one():
    """B's main effect is near its average relativity as predicted, and is not centred on it.

    ``SuperGLM`` centres a held curve as scored, which makes the two equal. In SuperLSS
    they were 8 apart while the rows past B's last response, which the fit now leaves
    out, pulled its curve down. The book is Poisson, so the size sits at its Poisson
    limit and the fit says so; that is beside the point here.
    """
    from superglm import SuperLSS, cat, s
    from superglm.distributional import NegativeBinomialLS
    from superglm.terms import interaction

    # Needs n=3000 so the gap between centred and uncentred main effects stays above 1e-3.
    X, y = held_level_book(n=3000)
    family = NegativeBinomialLS()
    model = SuperLSS(
        family,
        family.mean(
            s("DrivAge", n_knots=10),
            cat("Area", base="A"),
            interaction(SplineCategorical("DrivAge", "Area")),
        ),
        family.theta(),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit_reml(X, y)
    effect = model.term_inference("mean", "Area")
    at = list(effect.levels).index("B")
    apart = abs(effect.effect[at] - predicted_log_ratio(model, X).mean())
    assert 1e-3 < apart < effect.se[at]


# ── ranges the fit drives to almost nothing, though the scan does not hold them ──


def emptied_book(low, high, levels="B", n=6000):
    """``held_level_book`` with no response for ``levels`` at ages ``low`` to ``high``."""
    X, y = held_level_book(cut=200.0, n=n)
    y[X["Area"].isin(list(levels)) & X["DrivAge"].between(low, high)] = 0.0
    return X, y


def separation_warnings(fit, *args):
    """What ``fit`` returns, and the text of each ``SeparationWarning`` it raises."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fitted = fit(*args)
    return fitted, [str(w.message) for w in caught if issubclass(w.category, SeparationWarning)]


def by_area_fit(X, y, method="fit_reml", **options):
    """A DrivAge curve for each level of Area, and the warnings its fit raises."""
    model = SuperGLM(
        family=options.pop("family", "poisson"),
        features={
            "DrivAge": options.pop("axis", Spline(n_knots=10)),
            "Area": Categorical(base="A"),
        },
        interactions=[("DrivAge", "Area")],
        **options,
    )
    return separation_warnings(getattr(model, method), X, y)


def named_ranges(model):
    """The separated ranges the model reports, as (level, range) pairs."""
    report = model.diagnostics()["_model"]["convergence"]["separation"]["ranges"]
    return [
        (curve["level"], r) for curve in report.get("DrivAge:Area", []) for r in curve["ranges"]
    ]


def level_lines(message):
    return [line.strip() for line in message.splitlines() if line.startswith("  '")]


@pytest.mark.parametrize("ages", [(80, 90), (35, 60), (18, 25)], ids=["upper", "inner", "lower"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
def test_a_range_the_fit_drives_to_almost_nothing_is_named_once(ages, method, discrete):
    """The level, the range, its rows and how far B's prediction falls there against A's."""
    X, y = emptied_book(*ages)
    model, messages = by_area_fit(X, y, method, discrete=discrete)
    (message,) = messages
    assert message.startswith("Predictions driven to almost 0 in 1 level curve(s)")
    (line,) = level_lines(message)
    n_rows = int(((X["Area"] == "B") & X["DrivAge"].between(*ages)).sum())
    assert line.startswith(
        f"'DrivAge:Area', level 'B': DrivAge {ages[0]} to {ages[1]} ({n_rows} rows, total weight "
    )
    ((level, found),) = named_ranges(model)
    assert (level, found["low"], found["high"], found["n_rows"]) == ("B", *ages, n_rows)

    at = np.arange(ages[0] - 1, ages[1] + 2, dtype=float)
    at = at[(at >= 18) & (at <= 90)]
    rates = [
        model.predict(pd.DataFrame({"DrivAge": at, "Area": [area] * len(at)})) for area in "BA"
    ]
    against_base = rates[0] / rates[1]
    inside = (at >= ages[0]) & (at <= ages[1])
    expected = against_base[inside].min() / against_base[~inside].min()
    assert found["beside"] == at[~inside][np.argmin(against_base[~inside])]
    assert expected < 0.01
    np.testing.assert_allclose(found["driven_to"], expected, rtol=1e-6)
    assert f"driven to {expected:.2g} of its value at DrivAge {found['beside']:g}" in line


def curve_book_fit(kind, engine, X, y, method="fit_reml", **options):
    """Fit a ``DrivAge`` spline (plain, ``fs``, or ``sz``) on ``SuperGLM`` or ``SuperLSS`` and capture warnings."""
    from superglm import FactorSmooth, PoissonLS, SuperLSS, cat, interaction, s

    age = s("DrivAge", n_knots=10)
    by = cat("Area")
    if kind != "plain":
        by = interaction(FactorSmooth("DrivAge", group="Area", basis=kind))
    if engine == "SuperLSS":
        model = SuperLSS(PoissonLS(), mean=[age, by], **options)
    else:
        model = SuperGLM(family="poisson", terms=[age, by], selection_penalty=0.0, **options)
    return separation_warnings(getattr(model, method), X, y)


@pytest.mark.parametrize(
    "kind, engine, method, side",
    [
        ("plain", "SuperGLM", "fit", "upper"),
        ("plain", "SuperGLM", "fit", "lower"),
        ("plain", "SuperGLM", "fit_ncv", "upper"),
        ("plain", "SuperLSS", "fit_reml", "lower"),
        ("fs", "SuperGLM", "fit_reml", "upper"),
        ("sz", "SuperGLM", "fit_reml", "lower"),
        ("fs", "SuperLSS", "fit_reml", "upper"),
        ("fs", "SuperLSS", "fit_reml", "lower"),
        ("sz", "SuperLSS", "fit_reml", "upper"),
    ],
)
def test_every_curve_driven_at_an_end_is_named_and_left_as_fitted(kind, engine, method, side):
    """Without this disclosure, a plain, ``fs``, or ``sz`` curve driven to 0 over a boundary-only end would go unnamed.

    Verifies that the fit warning, ``summary()``, and ``predict()`` report the range while leaving predictions unchanged.
    """
    ages, beside = {"upper": ((78, 90), 77), "lower": ((18, 29), 30)}[side]
    X, y = emptied_book(*ages, levels="ABC" if kind == "plain" else "B")
    model, (message,) = curve_book_fit(kind, engine, X, y, method)
    (line,) = level_lines(message)
    assert f"DrivAge {ages[0]} to {ages[1]} (" in line and f"value at DrivAge {beside}" in line
    assert ("level 'B'" in line) == (kind != "plain") and "driven to" in line
    summary = " ".join(str(model.summary()).replace("║", " ").split())
    assert f"DrivAge {ages[0]} to {ages[1]} (" in summary and "driven to" in summary

    grid = pd.DataFrame({"DrivAge": np.array([beside, *ages], float), "Area": "B"})
    grid.loc[3] = 95.0 if ages[1] == 90 else 17.0, "B"  # Beyond the training endpoint.
    prices, (said,) = separation_warnings(model.predict, grid)
    assert f": 3 at DrivAge {ages[0]} to {ages[1]} or past it" in said
    assert prices[[1, 2]].min() < 0.01 * prices[0]
    own, none = curve_book_fit(kind, engine, X, y, method, separation="ignore")
    np.testing.assert_array_equal(prices, own.predict(grid))
    assert none == []
    if engine == "SuperGLM" and kind != "plain":  # Population prediction skips group curves.
        read = partial(model.predict, random_effects="population")
        assert separation_warnings(read, grid)[1] == []


@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
def test_a_blank_and_a_row_of_no_weight_hide_no_driven_end(engine):
    """Missing covariate values or zero-weight rows would otherwise mask a boundary-driven tail from the warning and ``predict()``."""
    from superglm import PoissonLS, SuperLSS, s

    X, y = emptied_book(78, 90, levels="ABC")
    weight = np.ones(len(y))
    X.loc[::50, "DrivAge"], y[::50] = np.nan, 1.0
    X.loc[1, "DrivAge"], y[1], weight[1] = 90.0, 5.0, 0.0
    terms = [s("DrivAge", n_knots=10, missing="level")]
    glm = engine == "SuperGLM"
    model = SuperGLM(family="poisson", terms=terms) if glm else SuperLSS(PoissonLS(), mean=terms)
    model, (message,) = separation_warnings(partial(model.fit_reml, sample_weight=weight), X, y)
    assert "DrivAge 78 to 90 (" in level_lines(message)[0]
    grid = pd.DataFrame({"DrivAge": [30.0, 85.0, np.nan]})
    _, (said,) = separation_warnings(model.predict, grid)
    assert ": 1 at DrivAge 78 to 90" in said


def test_a_lone_row_past_thousands_of_ages_does_not_hide_its_driven_end():
    """With more than 4,096 distinct covariate values, an isolated boundary-only endpoint would go unnamed if the pre-screen skipped it."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"DrivAge": np.r_[rng.uniform(18.0, 70.0, 4999), 110.0]})
    y = np.r_[rng.poisson(1.0, 4999), 0.0].astype(float)
    y[X["DrivAge"].iloc[:-1].argmax()] = 1.0
    model = SuperGLM(family="poisson", features={"DrivAge": Spline(n_knots=10)})
    fit = partial(model.fit, offset=np.log(np.r_[np.ones(4999), 200.0]))
    _, (message,) = separation_warnings(fit, X, y)
    assert "DrivAge 110 (1 rows" in level_lines(message)[0]


@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
@pytest.mark.parametrize("kind", ["plain", "by"])
def test_a_range_of_an_ordered_term_is_named_by_its_levels(kind, engine):
    """Without ordered-level formatting, fit warnings, ``summary()``, and ``predict()`` would report raw internal axis numbers instead of level labels."""
    from superglm import OrderedCategorical, PoissonLS, PSpline, SuperLSS, cat, interaction, term

    X, y = emptied_book(70, 90, levels="ABC" if kind == "plain" else "B")
    X["Band"] = (X["DrivAge"] // 10).astype(int).astype(str) + "0s"
    order = sorted(X["Band"].unique())
    band = term("Band", OrderedCategorical(order=order, basis=PSpline(n_knots=4)))
    terms = [band] if kind == "plain" else [band, cat("Area", base="A")]
    if kind == "by":
        terms.append(interaction(*terms))
    if engine == "SuperLSS":
        model = SuperLSS(PoissonLS(), mean=terms)
    else:
        model = SuperGLM(family="poisson", terms=terms)
    model, (message,) = separation_warnings(model.fit_reml, X, y)
    (line,) = level_lines(message)
    where = f"Band {order[-3]!r} to {order[-1]!r}"
    assert f"{where} (" in line and f"its value at Band {order[-4]!r}" in line
    if kind == "plain":
        _, (said,) = separation_warnings(model.predict, pd.DataFrame({"Band": order}))
        assert f": 3 at {where}" in said
    summary = " ".join(str(model.summary()).replace("║", " ").split())
    assert f"its value at Band {order[-4]!r}" in summary


def test_a_group_curve_beside_an_ordered_term_is_named_on_the_columns_numbers():
    """A ``FactorSmooth`` paired with an ``OrderedCategorical`` evaluates on numeric column values and must name its driven range on that scale."""
    from superglm import FactorSmooth, OrderedCategorical, PSpline, interaction, term

    X, y = emptied_book(70, 90)
    X["Band"] = X["DrivAge"] // 10 * 10
    order = sorted(X["Band"].unique())
    band = term("Band", OrderedCategorical(order=order, basis=PSpline(n_knots=4)))
    by = interaction(FactorSmooth("Band", group="Area", basis="fs"))
    model = SuperGLM(family="poisson", terms=[band, by])
    model, (message,) = separation_warnings(model.fit_reml, X, y)
    assert "level 'B': Band 70 to 90 (" in message and "value at Band 60" in message
    grid = pd.DataFrame({"Band": order, "Area": "B"})
    _, (said,) = separation_warnings(model.predict, grid)
    assert ": 3 at Band 70 to 90" in said


def test_a_probit_curve_that_loses_its_odds_is_named():
    """A probit curve whose odds collapse by more than 100x over a shorter link-scale span than logit would otherwise go unnamed."""
    from superglm import s

    rng = np.random.default_rng(3)
    x = np.sort(rng.uniform(0.0, 1.0, 200))
    y = ((x < 0.7) & (rng.random(200) < 0.3)).astype(float)
    model = SuperGLM(family="binomial", link="probit", terms=[s("x", k=6)])
    model, (message,) = separation_warnings(model.fit_reml, pd.DataFrame({"x": x}), y)
    p = model.predict(pd.DataFrame({"x": [x[y > 0.0].max(), 1.0]}))
    odds = p / (1.0 - p)
    assert odds[1] < 0.001 * odds[0]
    assert "every response 0): driven to odds" in message


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
@pytest.mark.parametrize("declared", [True, False], ids=["no-row", "a-row-of-no-weight"])
def test_a_group_without_a_row_to_read_stops_no_fit(declared, engine):
    """Pins that an ``fs`` group with no positive-weight rows (declared empty or zero-weight) does not crash the driven-curve scan."""
    from superglm import FactorSmooth, PoissonLS, SuperLSS, interaction, s

    rng = np.random.default_rng(42)
    x, g = rng.integers(18, 91, 600).astype(float), rng.choice([*"ABC"], 600)
    y, weight = rng.poisson(np.exp(0.075 * (x - 18.0) - 1.0)).astype(float), np.ones(600)
    if not declared:
        g[0], weight[0] = "D", 0.0
    levels = {"levels": [*"ABCD"]} if declared else {}
    by = interaction(FactorSmooth("x", group="g", basis="fs", k=5, **levels))
    terms, X = [s("x", k=5), by], pd.DataFrame({"x": x, "g": g})
    glm = engine == "SuperGLM"
    model = SuperGLM(family="poisson", terms=terms) if glm else SuperLSS(PoissonLS(), mean=terms)
    model, said = separation_warnings(partial(model.fit_reml, sample_weight=weight), X, y)
    assert said == []


@pytest.mark.parametrize("separation, warned", [("error", 1), ("ignore", 0)])
def test_a_driven_range_is_never_refused_and_can_be_silenced(separation, warned):
    """``"error"`` refuses a design that separates; this one does not, so its fit is returned."""
    model, messages = by_area_fit(*emptied_book(80, 90), separation=separation)
    assert model.result.converged
    assert len(messages) == warned == len(named_ranges(model))


def test_a_driven_range_at_the_links_guard_is_named_once():
    """B's predictor reaches the log link's guard, which the solver would report on its own."""
    model, (message,) = by_area_fit(*emptied_book(33, 60, n=12000))
    assert model.result.separation_groups == ("DrivAge:Area[B]",)
    (line,) = level_lines(message)
    assert "level 'B': DrivAge 33 to 60" in line


def test_a_driven_range_of_a_covariate_with_many_values_is_named():
    """A curve is read at some of a covariate's values first, and then at all of them."""
    X, y = held_level_book(cut=200.0)
    X["DrivAge"] += np.random.default_rng(2).uniform(size=len(X))
    y[(X["Area"] == "B") & (X["DrivAge"] >= 82.0)] = 0.0
    model, (message,) = by_area_fit(X, y, "fit")
    b = X.loc[(X["Area"] == "B"), "DrivAge"]
    assert b.nunique() > 256
    ((level, found),) = named_ranges(model)
    last = X.loc[(X["Area"] == "B") & (y > 0), "DrivAge"].max()
    past = b[b > last]
    assert (found["low"], found["high"], found["n_rows"]) == (past.min(), past.max(), len(past))
    assert found["beside"] == last
    rates = [model.predict(pd.DataFrame({"DrivAge": [last, *past], "Area": area})) for area in "BA"]
    against_base = rates[0] / rates[1]
    np.testing.assert_allclose(
        found["driven_to"], against_base[1:].min() / against_base[0], rtol=1e-6
    )


@pytest.mark.parametrize(
    ("levels", "ordered"),
    [("A", False), ("AC", False), ("A", True)],
    ids=["base", "base-and-another", "ordered"],
)
def test_a_base_level_the_fit_drives_to_almost_nothing_is_named(levels, ordered):
    """Pin that a driven base-level range is named on both numeric and ordered-factor spline axes.

    Level A shares the main effect's curve, so B rises to compensate while an empty C does not;
    without this, driven base-level ranges go unnamed on ordered axes or beside empty levels.
    """
    from superglm import OrderedCategorical

    X, y = emptied_book(80, 90, levels)
    grid = pd.DataFrame({"DrivAge": [79.0, 90.0] * 2, "Area": ["A", "A", "B", "B"]})
    axis = Spline(n_knots=10)
    if ordered:
        order = [f"{age:g}" for age in np.unique(X["DrivAge"])]
        axis = OrderedCategorical(order=order, basis=axis)
        for frame in (X, grid):
            frame["DrivAge"] = frame["DrivAge"].map("{:g}".format)
    model, (message,) = by_area_fit(X, y, axis=axis)
    (line,) = level_lines(message)
    said = "level 'A' (the factor's base, whose curve every level shares): DrivAge 80 to 90"
    assert said in line.replace("'80' to '90'", "80 to 90")
    near, far, near_b, far_b = model.predict(grid)
    assert (far / near) / (far_b / near_b) < 0.01


@pytest.mark.pins_behaviour
def test_a_base_level_the_scan_names_is_not_named_again():
    """Pins that a base's range the build names, as held by nothing, gets that one warning,
    though the fit's curve falls to almost nothing on it."""
    model, (message,) = by_area_fit(*emptied_book(60, 90, "A"))
    assert "left to the smoothing penalty" in message
    grid = pd.DataFrame({"DrivAge": [59.0, 90.0], "Area": ["A", "A"]})
    near, far = model.predict(grid)
    assert far / near < 1e-6


@pytest.mark.pins_behaviour
def test_a_base_level_is_not_named_where_no_other_level_has_a_response():
    """Pins that no level curve is named as driven when every level falls together with the main effect (which is named instead)."""
    X, y = held_level_book(cut=200.0)
    y[X["DrivAge"] >= 80] = 0.0
    _, messages = by_area_fit(X, y)
    assert not any("driven" in message and "level '" in message for message in messages)


def test_a_range_held_at_an_interpolation_that_falls_to_nothing_is_named_as_driven():
    """Held between the curve's two sides, B's prediction on 30 to 75 is still almost nothing."""
    X, y = emptied_book(30, 75)
    model, messages = by_area_fit(X, y, "fit")
    assert [m.split(" in ")[0] for m in messages] == [
        "Separation",
        "Predictions driven to almost 0",
    ]
    assert "held at the smooth interpolation" in messages[0]
    assert "driven to almost 0 in 1 level curve(s)" in messages[1]
    assert "level 'B': DrivAge 30 to 75" in level_lines(messages[1])[0]
    at = pd.DataFrame({"DrivAge": np.arange(30.0, 76.0), "Area": "B"})
    assert model.predict(at).min() < 1e-6


def ordinary_books():
    """Books whose levels have values without a response, none of them driven to almost nothing."""
    # Seed 2 gives level C a low tail at ages 84–90 that catches a tenfold error in DRIVEN_SHARE.
    rng = np.random.default_rng(2)
    for n, rate, rates in [
        (3000, 0.08, (1.0, 1.1, 0.9)),  # sparse: runs of values without a response
        (12000, 0.02, (1.0, 1.1, 0.9)),
        (12000, 0.4, (1.0, 0.01, 0.9)),  # B really is low
        (3000, 0.7, (1.0, 1.1, 0.02)),
    ]:
        age = rng.integers(18, 91, size=n).astype(float)
        area = rng.choice(3, size=n, p=[0.5, 0.45, 0.05])
        y = rng.poisson(rate * np.asarray(rates)[area]).astype(float)
        yield pd.DataFrame({"DrivAge": age, "Area": np.array(list("ABC"))[area]}), y
    # B's rate falls with age to a thirtieth of A's: the last ages hold no response.
    rng = np.random.default_rng(9)
    X, _ = held_level_book(cut=200.0, n=5000)
    fall = np.where(X["Area"] == "B", np.log(30.0) * (X["DrivAge"] - 18.0) / 72.0, 0.0)
    yield X, rng.poisson(0.1 * np.exp(-fall)).astype(float)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_an_ordinary_book_names_no_driven_range(method):
    """Pins that a sparse book, a thin range, and a level that is low everywhere or falls, are not
    named as driven to almost nothing. Each holds ranges without a response to be wrong about."""
    empty = 0
    for X, y in ordinary_books():
        model, messages = by_area_fit(X, y, method)
        assert not any("driven" in message for message in messages)
        counts = pd.Series(y).groupby([X["Area"], X["DrivAge"]]).sum()
        empty += int((counts == 0).sum())
    assert empty > 200


def test_a_driven_range_of_a_stretched_interaction_is_in_its_summary_note():
    """The note that names a held range names a driven one."""
    from superglm import cat, interaction, s

    X, y = emptied_book(80, 90)
    age, area = s("DrivAge", kind="cr", k=10), cat("Area", base="A")
    model = SuperGLM(family="poisson", terms=[age, area, interaction(age.above(40), area)])
    _, (message,) = separation_warnings(model.fit_reml, X, y)
    ((_, found),) = named_ranges(model)
    told = f"driven to {found['driven_to']:.2g} of its value at DrivAge 79"
    assert told in level_lines(message)[0]
    note = f"Area 'B' has every response 0 on DrivAge 80 to 90, where its curve is {told}"
    assert note in " ".join(str(model.summary()).replace("║", " ").split())


def overdispersed_book(low, high):
    """A negative binomial of size 2 with no response for B at ages ``low`` to ``high``."""
    rng = np.random.default_rng(0)
    X, _ = emptied_book(low, high, n=8000)
    rate = np.exp(-0.3 + 0.6 * np.exp(-(X["DrivAge"] - 18.0) / 12.0))
    y = rng.poisson(rate * rng.gamma(2.0, 0.5, size=len(X))).astype(float)
    y[(X["Area"] == "B") & X["DrivAge"].between(low, high)] = 0.0
    return X, y


def lss_fit(X, y, family, on, *, discrete=False):
    """A SuperLSS fit with the DrivAge curves by Area on the parameters ``on``, and its warnings."""
    from superglm import SuperLSS, cat, s
    from superglm.terms import interaction

    def terms(name):
        mains = [s("DrivAge", n_knots=10), cat("Area", base="A")]
        curves = [interaction(SplineCategorical("DrivAge", "Area"))]
        return mains + curves if name in on else mains if name in ("mean", "mu") else []

    helpers = [n for n in ("mean", "theta", "mu", "phi", "p") if hasattr(family, n)]
    predictors = [getattr(family, name)(*terms(name)) for name in helpers]
    model = SuperLSS(family, *predictors, discrete=discrete)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        return separation_warnings(model.fit_reml, X, y)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize(
    "parameter, ages, told",
    [
        ("mean", (80, 90), "driven to [0-9.e-]+ of its value at DrivAge 79"),
        ("mean", (60, 90), "held at its value at DrivAge 59"),
        ("theta", (85, 90), "driven to [0-9.e-]+ of its value at DrivAge 84"),
    ],
    ids=["mean-driven", "mean-held", "theta-driven"],
)
def test_superlss_names_the_parameter_of_each_range(parameter, ages, told, discrete):
    """Once, with its parameter; a held range's message says nothing of a mean or a refusal."""
    import re

    from superglm.distributional import NegativeBinomialLS

    X, y = overdispersed_book(*ages)
    _, (message,) = lss_fit(X, y, NegativeBinomialLS(), (parameter,), discrete=discrete)
    (line,) = level_lines(message)
    assert line.startswith(
        f"'{parameter}:DrivAge:Area', level 'B': DrivAge {ages[0]} to {ages[1]} ("
    )
    assert re.search(told, line)
    assert "the mean is near" not in message and "refuses" not in message


def test_superlss_names_both_parameters_of_a_range_they_hold():
    from superglm.distributional import NegativeBinomialLS

    X, y = overdispersed_book(60, 90)
    _, (message,) = lss_fit(X, y, NegativeBinomialLS(), ("mean", "theta"))
    terms = [line.split(",")[0] for line in level_lines(message)]
    assert terms == ["'mean:DrivAge:Area'", "'theta:DrivAge:Area'"]


def test_a_dispersion_driven_up_by_responses_of_0_is_named():
    """Responses of 0 send a Tweedie's dispersion toward infinity, not toward 0."""
    from superglm.distributional import TweedieLSS

    X, counts = emptied_book(80, 90)
    rng = np.random.default_rng(1)
    y = np.array([rng.gamma(2.0, 0.5, int(k)).sum() for k in counts])
    model, (message,) = lss_fit(X, y, TweedieLSS(), ("phi",))
    (line,) = level_lines(message)
    assert line.startswith("'dispersion:DrivAge:Area', level 'B': DrivAge 80 to 90 (")
    grid = pd.DataFrame({"DrivAge": [79.0, 90.0], "Area": ["B", "B"]})
    near, far = model.predict_parameters(grid)["dispersion"]
    assert far / near > 100.0


def level_responses(side, mean=0.4):
    from superglm.diagnostics.separation import LevelResponses

    value = np.arange(float(len(side)))
    ones = np.ones(len(side), dtype=int)
    return LevelResponses(value, value, value, ones, ones.astype(float), np.asarray(side), mean)


def test_a_base_range_needs_every_level_with_a_response_on_it_to_make_up_for_it():
    from superglm.diagnostics.separation import SeparatedRange
    from superglm.features.interaction import _made_up_by_all

    r = SeparatedRange(1.0, 3.0, 3, 3.0, "zero", driven_to=1e-6, beside=0.0)
    seen, unseen = level_responses([0, 0, -1, 0, 0]), level_responses([0, -1, -1, -1, 0])
    assert _made_up_by_all({"B": [r], "C": [r]}, {"B": seen, "C": seen}) == [r]
    assert _made_up_by_all({"B": [r], "C": []}, {"B": seen, "C": unseen}) == [r]
    assert _made_up_by_all({"B": [r], "C": []}, {"B": seen, "C": seen}) == []
    assert _made_up_by_all({"B": [r]}, {"B": unseen}) == []
    # With one binary response to a value, no value has both.
    either = level_responses([1, -1, 1, -1, 1])
    assert _made_up_by_all({"B": [r]}, {"B": either}) == [r]


@pytest.mark.parametrize(
    "link, toward",
    [("log", -1), ("logit", -1), ("logit", 1), ("probit", -1), ("probit", 1)],
)
@pytest.mark.parametrize("past", [False, True], ids=["short", "past"])
def test_a_range_is_driven_past_a_hundredth_of_the_prediction_beside_it(link, toward, past):
    """The mean for a log link, the odds for a binomial's; from the lower of the two sides."""
    from superglm.diagnostics.separation import driven_ranges
    from superglm.links import LogitLink, ProbitLink

    held = level_responses([0, 0, toward, toward, 0])
    share = 0.01 * (0.99 if past else 1.01)
    binomial = {"logit": LogitLink(), "probit": ProbitLink()}.get(link)
    if binomial is None:
        move = np.log(share)
    else:
        odds = held.mean / (1 - held.mean) * share**-toward
        move = binomial.link(np.array(odds / (1 + odds))) - binomial.link(np.array(held.mean))
    # The level's curve is 1 and 3 beside the range, and the range is read from the nearer side.
    lower = 1.0 if toward < 0 else 3.0
    curve = np.array([5.0, 1.0, lower, lower + move, 3.0])
    found = driven_ranges(held, lambda x: curve[x.astype(int)], binomial)
    assert len(found) == past
    if past:
        (r,) = found
        assert (r.low, r.high, r.n_rows, r.boundary) == (2, 3, 2, "zero" if toward < 0 else "one")
        assert r.beside == (1.0 if toward < 0 else 4.0)
        np.testing.assert_allclose(r.driven_to, share**-toward, rtol=1e-9)


def test_a_range_driven_to_a_mean_of_one_has_a_finite_multiple():
    from superglm.diagnostics.separation import driven_ranges
    from superglm.links import LogitLink

    curve = np.array([0.0, 0.0, 40.0, 40.0, 0.0])
    (found,) = driven_ranges(
        level_responses([0, 0, 1, 1, 0]), lambda x: curve[x.astype(int)], LogitLink()
    )
    assert 1e15 < found.driven_to < np.inf


def test_a_range_of_a_few_of_many_values_is_found():
    from superglm.diagnostics.separation import driven_ranges

    side, curve = np.zeros(1024, dtype=int), np.zeros(1024)
    side[7], curve[6:9] = -1, [-1.5, -7.0, -1.5]
    (found,) = driven_ranges(level_responses(side), lambda x: curve[x.astype(int)])
    assert (found.low, found.high) == (7.0, 7.0)


def test_a_range_is_found_under_a_link_that_reads_its_values_one_by_one():
    from superglm.diagnostics.separation import driven_ranges
    from superglm.links import LogitLink

    class OneByOne(LogitLink):
        def link(self, mu):
            return np.array([np.log(m / (1.0 - m)) for m in mu])

    curve = np.array([0.0, 0.0, -6.0, -6.0, 0.0])
    (found,) = driven_ranges(
        level_responses([0, 0, -1, -1, 0]), lambda x: curve[x.astype(int)], OneByOne()
    )
    np.testing.assert_allclose(found.driven_to, np.exp(-6.0), rtol=1e-9)


# ── an exact binomial with one row to a value ───────────────────────────────


def binomial_book(upper, ones, n=600):
    """Level B has one outcome past x = 0.6 (below 0.4 when not ``upper``); x takes n values."""
    rng = np.random.default_rng(5)
    x = np.sort(rng.uniform(size=n))
    f = rng.choice(["A", "B"], size=n)
    p = 1.0 / (1.0 + np.exp(-(-0.4 + np.sin(5 * x) + 0.2 * (f == "B"))))
    y = (rng.uniform(size=n) < p).astype(float)
    y[(f == "B") & ((x >= 0.6) if upper else (x <= 0.4))] = float(ones)
    return pd.DataFrame({"x": x, "f": f}), y


def yes_no_fit(X, y, method, discrete=False, separation="warn", n_knots=8):
    """Fit a binomial spline-by-factor model on ``x`` by ``f`` and capture separation warnings."""
    model = SuperGLM(
        family="binomial",
        selection_penalty=0.0,
        features={"x": Spline(n_knots=n_knots), "f": Categorical(base="A")},
        interactions=[("x", "f")],
        discrete=discrete,
        separation=separation,
    )
    return separation_warnings(getattr(model, method), X, y)


@pytest.mark.parametrize(
    "discrete, upper, ones, method",
    [
        (False, True, False, "fit_reml"),
        (False, False, True, "fit_reml"),
        (True, True, True, "fit_reml"),
        (True, False, False, "fit_reml"),
        (False, True, True, "fit"),
        (True, False, False, "fit"),
    ],
    ids=["exact-upper-zeros-fit_reml", "exact-lower-ones-fit_reml", "binned-upper-ones-fit_reml"]
    + ["binned-lower-zeros-fit_reml", "exact-upper-ones-fit", "binned-lower-zeros-fit"],
)
def test_a_yes_no_level_follows_a_range_of_one_outcome(upper, ones, discrete, method):
    """A binary level curve with over 100 consecutive identical outcomes would mispredict near 0.5 if held; it must follow the data and name the driven range."""
    X, y = binomial_book(upper, ones)
    past = ((X["f"] == "B") & ((X["x"] >= 0.6) if upper else (X["x"] <= 0.4))).to_numpy()
    model, (message,) = yes_no_fit(X, y, method, discrete)
    (line,) = [line for line in level_lines(message) if "level 'B'" in line]
    assert past.sum() > 100 and "driven to odds" in line and "held" not in line
    predicted, (said,) = separation_warnings(model.predict, X[past])
    assert abs(predicted - ones).mean() < 0.05 and "drove the curve" in said
    own, _ = yes_no_fit(X, y, method, discrete, separation="ignore")
    np.testing.assert_array_equal(predicted, own.predict(X[past]))


# ── A level whose claims lie at one or two values ─────────────────────────────


def few_ages_book(ages, *, each=1, younger=None, yes_no=False, n=1200, small=60):
    """Build a two-level book: base A and 60 rows of D with ``each`` claims at each of ``ages``.

    D's remaining rows have response 0 at other ages; ``younger`` keeps that many rows of A
    below ``ages[0]`` and none of D, shrinking D's constant basis value relative to its basis.
    """
    rng = np.random.default_rng(0)
    x = rng.integers(18, 81, n + small).astype(float)
    y = rng.poisson(0.25 * np.exp(0.6 * np.cos(x / 12))).astype(float)
    own, claims = np.arange(n, n + small), each * len(ages)
    if younger is not None:
        x[own] = np.maximum(x[own], ages[0])
        x[np.flatnonzero(x < ages[0])[younger:]] += 40.0
    x[own] += np.isin(x[own], ages)
    x[own[:claims]] = np.repeat(ages, each)
    y[own] = np.arange(small) < claims
    X = pd.DataFrame({"x": x, "f": np.repeat(["A", "D"], [n, small])})
    return X, np.minimum(y, 1.0) if yes_no else y


ROUTES = pytest.mark.parametrize(
    "route", [{}, {"direct_solve": "qr"}, {"discrete": True}], ids=["gram", "qr", "binned"]
)


def few_ages_fit(X, y, *, curve=True, family="poisson", **route):
    """Fit by REML and return the model plus whether it emitted a ``ConvergenceWarning``."""
    model = SuperGLM(
        family=family,
        selection_penalty=0.0,
        features={"x": Spline(n_knots=4), "f": Categorical(base="A")},
        interactions=[("x", "f")] if curve else [],
        **route,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y)
    return model, any(issubclass(w.category, ConvergenceWarning) for w in caught)


@ROUTES
@pytest.mark.parametrize("younger", [1, 3, 12])
def test_a_level_with_claims_at_one_age_fits_as_the_level_alone(younger, route):
    """A level whose non-zero responses lie at a single covariate value has a constant held
    curve duplicating its own main effect; without dropping that duplicate direction, REML
    stops short or raises. Varying ``younger`` scales the curve's constant relative to its
    basis; predictions, EDF and standard errors must match the model without the curve.
    """
    X, y = few_ages_book([25.0], younger=younger)
    held, unsettled = few_ages_fit(X, y, **route)
    alone, _ = few_ages_fit(X, y, curve=False, **route)
    assert held.reml_diagnostics()["converged"] and not unsettled
    assert held.result.effective_df == pytest.approx(alone.result.effective_df, abs=1e-3)
    np.testing.assert_allclose(held.predict(X), alone.predict(X), rtol=1e-4)
    errors = [m.relativities(with_se=True)["f"]["se_log_relativity"] for m in (held, alone)]
    np.testing.assert_allclose(*errors, rtol=1e-3)


@ROUTES
@pytest.mark.parametrize("ages", [[30.0, 50.0], [22.0, 70.0]])
def test_a_level_with_claims_at_two_ages_has_nothing_to_smooth(ages, route):
    """A level whose non-zero responses lie at two covariate values has a linear held curve
    with nothing left for the smoothing penalty to penalise. Dropping rounding noise from the
    projected penalty keeps REML from pushing lambda to the search box ceiling with a spurious
    convergence warning.
    """
    X, y = few_ages_book(ages, each=4)
    model, unsettled = few_ages_fit(X, y, **route)
    assert model.reml_diagnostics()["converged"] and not unsettled
    ((index, group),) = [(i, g) for i, g in enumerate(model._groups) if g.feature_name == "x:f"]
    assert group.size == 1 and not model._dm.group_matrices[index].omega.any()


def test_a_level_with_nothing_to_smooth_leaves_the_others_their_errors():
    """Beside a zero-only level, a level whose linear curve has a zero penalty matrix would otherwise divide by zero and fail in ``predict_link(..., se_fit=True)``."""
    from superglm import PoissonLS, SuperLSS, cat, interaction, s

    X, y = few_ages_book([30.0, 50.0], each=4)
    X.loc[X.index[:-60:40], "f"] = "E"
    y[X["f"] == "E"] = 0.0
    x, f = s("x", n_knots=4), cat("f", base="A")
    model = SuperLSS(PoissonLS(), mean=[x, f, interaction(x, f)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("error", RuntimeWarning)
        model.fit_reml(X, y)
        errors = np.ravel(model.predict_link(X, se_fit=True)[1])
    assert np.isfinite(errors[X["f"] == "A"]).all()
    assert np.isnan(errors[X["f"] == "E"]).all()


@pytest.mark.parametrize("method, least", [("fit", 2.0), ("fit_reml", 25.0)])
@pytest.mark.parametrize("ages", [[47.0], [47.0, 47.5]], ids=["one-yes", "two-side-by-side"])
def test_a_yes_no_level_whose_yeses_are_one_block_follows_them(ages, method, least):
    """A binary level whose few positive responses form one contiguous block would flatten to the level mean if held; it must follow them and name the driven range."""
    X, y = few_ages_book(ages, yes_no=True)
    model, (message,) = yes_no_fit(X, y, method, n_knots=4)
    assert "level 'D'" in message and "driven to odds" in message and "held" not in message
    own = (X["f"] == "D").to_numpy()
    predicted = model.predict(X)[own]
    assert predicted[y[own] == 1.0].min() > least * y[own].mean()
    assert predicted.mean() == pytest.approx(y[own].mean(), rel=0.05)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("split", ["follows-age", "two-blocks"])
def test_a_yes_no_level_not_in_one_block_by_chance_keeps_its_curve(split):
    """Pins the chance threshold and block rule for binomial levels: a covariate split unlikely
    by chance (30 ones below 50 and 30 zeros above, probability well below 1 in 1,000) or two
    separate blocks of ones must retain a varying curve rather than collapsing to one value.
    """
    X, y = few_ages_book([30.0, 60.0], yes_no=True)
    own = (X["f"] == "D").to_numpy()
    if split == "follows-age":
        X.loc[own, "x"] = np.r_[20.0 + np.arange(30), 80.0 - np.arange(30)]
        y[own] = np.repeat([1.0, 0.0], 30)
    model, _ = few_ages_fit(X, y, family="binomial")
    ages = np.arange(20.0, 81.0)
    odds = [
        p / (1.0 - p)
        for p in (model.predict(pd.DataFrame({"x": ages, "f": level})) for level in "DA")
    ]
    assert model.reml_diagnostics()["converged"]
    assert np.ptp(np.log(odds[0] / odds[1])) > 0.1


def yes_no_region(ages, ones):
    """Build a binary book: 1,260 rows of base A (ages 18-80) and region D at ``ages``.

    Region D takes response 1 at ``ones`` and 0 elsewhere.
    """
    base = np.repeat(np.arange(18.0, 81.0), 20)
    X = pd.DataFrame({"x": np.r_[base, ages], "f": ["A"] * len(base) + ["D"] * len(ages)})
    draws = np.random.default_rng(42).binomial(1, 0.25, len(base))
    return X, np.r_[draws, np.isin(ages, ones)].astype(float)


@pytest.mark.pins_behaviour
def test_a_yes_no_level_in_frequency_rows_fits_as_its_policies():
    """Aggregating 60 frequency-weighted policies into six rows of weight 10 (30 ones below age 40,
    30 zeros above) would be misread as six policies and flattened to one constant value, hiding a
    real age split. Fitted probabilities must keep the split and match the 60 single-row policies.
    """
    ages = np.array([21.0, 26.0, 31.0, 46.0, 51.0, 56.0])
    X, y = yes_no_region(ages, ages[:3])
    count = np.r_[np.ones(len(X) - 6, int), np.full(6, 10)]
    each = np.repeat(np.arange(len(X)), count)

    def fitted(rows, weight):
        model = SuperGLM(
            family="binomial",
            selection_penalty=0.0,
            weight_semantics="frequency",
            features={"x": Spline(n_knots=4), "f": Categorical(base="A")},
            interactions=[("x", "f")],
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model.fit_reml(X.iloc[rows].reset_index(drop=True), y[rows], sample_weight=weight)
        return model.predict(X)[-6:]

    grouped = fitted(np.arange(len(X)), count)
    assert grouped[:3].min() > 0.99 and grouped[3:].max() < 0.01
    np.testing.assert_allclose(grouped, fitted(each, np.ones(len(each))), atol=1e-6)


@pytest.mark.pins_behaviour
def test_a_yes_no_level_with_as_many_yeses_as_noes_does_not_depend_on_the_coding():
    """When a binomial level has equal counts of 0s and 1s (five ones in the middle of ten ages),
    checking only one outcome breaks coding symmetry so modelling lapse instead of renewal yields
    different curves. Predicted probabilities for ``y`` and ``1 - y`` must sum to 1.
    """
    ages = np.arange(21.0, 67.0, 5.0)
    X, y = yes_no_region(ages, ages[2:7])
    (renewal, _), (lapse, _) = (few_ages_fit(X, z, family="binomial") for z in (y, 1.0 - y))
    np.testing.assert_allclose(renewal.predict(X), 1.0 - lapse.predict(X), atol=1e-6)
