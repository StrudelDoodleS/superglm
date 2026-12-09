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
from contextlib import contextmanager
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


def separated_tail_design(seed=0, n=12000, n_tail=12):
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


@pytest.mark.parametrize(
    "discrete, n_bins", [(True, 256), (True, 16), (False, 256)], ids=["d256", "d16", "exact"]
)
def test_separated_tail_is_held_at_the_last_nonzero_response(discrete, n_bins):
    X, y, w = separated_tail_design()
    model, curve = fit(X, y, w, discrete=discrete, n_bins=n_bins)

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


def test_level_log_deviations_hold_a_separated_level_as_score_does():
    """The tabulated curve of a separated level is the held one, not the free spline.

    ``level_log_deviations`` feeds the rating-table export, which would
    otherwise ship cells past x = 22 that follow the free curve while
    ``predict`` holds it.
    """
    X, y, w = separated_tail_design()
    model, _ = fit(X, y, w, discrete=True)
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
    n = 6000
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


def interior_gap_design():
    """Level C has responses on [0, 10] and [30, 40] and only zeros between."""
    rng = np.random.default_rng(5)
    x = rng.integers(0, 41, size=9000).astype(float)
    f = rng.choice(["A", "B"], size=9000, p=[0.6, 0.4])
    x_c = np.concatenate([rng.integers(0, 11, size=1500), rng.integers(30, 41, size=1500)])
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
    n = 20000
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
    assert curve[0].splitlines()[-1].endswith("which it names and does not refuse.")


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


def test_a_range_the_free_directions_see_faintly_is_found_as_one_program_per_value_finds_it():
    """The freMTPL2 guide's VehAge x Region level R73 at 256 bins, rebuilt from its knots.

    Its responses are 0 at 16, 21 to 29, 31 and 36 to 42, nonzero elsewhere up
    to 30.  The curve directions the nonzero values leave free see x = 23 at
    1.8e-7 of its row's length, and a linear program with unbounded
    coefficients failed there (HiGHS status 4) and found nothing.  The scan
    must agree with one program per value (Geyer 2009, section 3.12), each
    with bounded coefficients: 36 to 42 separate, and the values the nonzero
    responses pin do not.
    """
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
    alone = []
    for j in range(len(edge)):
        others = np.delete(edge, j, axis=0)
        program = linprog(
            -edge[j], A_ub=-others, b_ub=np.zeros(len(others)), bounds=[(-1, 1)] * free.shape[1]
        )
        if program.status == 0 and -program.fun > 1e-9 * np.linalg.norm(raw[~inside][j]):
            alone.append(values[~inside][j])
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
    or overlaps by a margin of ``1e-3`` (near separation)."""
    n, p = 200, 4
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


@pytest.mark.parametrize("kind", ["overlap", "complete", "quasi", "near"])
def test_held_rows_decides_as_one_program_per_row(kind):
    """Each row is moved exactly when its own program, maximising ``D_j a`` under ``D a >= 0``
    in the box, clears the program tolerance (Geyer 2009, section 3.12; Konis 2007): overlap and
    the near-separated design move none, complete separation every row, and quasi-complete
    separation every row off the hyperplane.  The dual certificate (``_unmoved_rows``) may only
    skip programs, never change what they would decide."""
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
    }[kind]
    np.testing.assert_array_equal(reference, expected)
    np.testing.assert_array_equal(_held_rows(D), expected)


@pytest.mark.parametrize("design", ["spline", "near"])
def test_held_rows_settles_data_that_do_not_separate_in_two_programs(design, monkeypatch):
    """The cost the scan used to have: a level whose rows overlap took one program per row,
    3,008 for the eight levels of a 3,000-row binomial spline-by-factor fit.  The dual
    certificate of ``_unmoved_rows`` (Konis 2007, chapter 4: overlap exactly when some
    ``y > 0`` has ``D' y = 0``) bounds every row's program within the tolerance, so it and the
    counting program decide every row, on a spline level's 400 rows and on the design that
    overlaps by only ``1e-3``.  Mutation check: with ``_unmoved_rows`` certifying no row the
    counts are 401 and 203, and with ``_CERTIFICATE_SPREAD`` at ``1e4`` the near design's is 124.
    """
    import scipy.optimize

    import superglm.diagnostics.separation as separation

    rng = np.random.default_rng(2)
    if design == "spline":
        x = np.sort(rng.uniform(size=400))
        spec = Spline(n_knots=8)
        spec.build(x)
        raw = np.asarray(spec._raw_basis_matrix(x), dtype=np.float64)
        y = rng.uniform(size=400) < 1.0 / (1.0 + np.exp(-2.0 * np.sin(6.0 * x)))
        D = np.where(y, 1.0, -1.0)[:, None] * raw
    else:
        D = _signed_rows("near", np.random.default_rng(11))

    calls = []
    real = scipy.optimize.linprog

    def counted(*args, **kwargs):
        calls.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(scipy.optimize, "linprog", counted)
    held = separation._held_rows(D)
    assert not held.any()
    assert len(calls) == 2


def test_a_counting_program_hit_the_certificate_rules_out_does_not_refuse_the_design():
    """A level whose signed rows have an exactly positive dual null vector cannot separate.

    Level B's eight responses alternate along ``x``, two of its values ``2e-7`` apart.  HiGHS's
    counting program marks rows moved by breaking its constraints by about ``5.6e-9``, under its
    feasibility tolerance; kept, those hits are refused as separation under
    ``separation="error"``.  The certificate (``_unmoved_rows``) covers all eight rows, so
    ``_held_rows`` drops the hits and the design fits.  Mutation check: keeping counting-program
    hits on certified rows raised ``SeparationError`` naming x 0.37 and 0.952 of level B.
    """
    import superglm.diagnostics.separation as separation

    xa = np.linspace(0.0, 1.0, 50)
    xb = np.array([0.347, 0.37, 0.403, 0.4030002, 0.47, 0.588, 0.808, 0.952])
    X = pd.DataFrame({"x": np.r_[xa, xa, xb], "f": ["A"] * 100 + ["B"] * 8})
    y = np.r_[np.zeros(50), np.ones(50), np.arange(8) % 2].astype(float)
    decided = []
    real = separation._held_rows

    def recorded(D):
        decided.append(real(D))
        return decided[-1]

    model = SuperGLM(
        family="binomial",
        features={
            "x": Spline(knots=[0.2, 0.4, 0.6, 0.8], boundary=(0.0, 1.0)),
            "f": Categorical(base="A"),
        },
        interactions=[("x", "f")],
        discrete=False,
        separation="error",
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(separation, "_held_rows", recorded)
        model.fit(X, y)
    assert [held.tolist() for held in decided] == [[False] * 8]
    assert model.predict(X).shape == (len(X),)


# ── A held level's main effect and curve ──────────────────────────────────

SAVED_V045 = Path(__file__).parent / "fixtures" / "saved_v0_45_0"


def held_level_book(cut=60.0, n=5000, lower=False):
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
    X, y = held_level_book(40.0 if lower else 60.0, lower=lower)
    model = held_level_fit(X, y, method, discrete=discrete, n_bins=n_bins)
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
    X, y = held_level_book()
    with shared_centring():
        old = held_level_fit(X, y, method)
    spec = old._interaction_specs["DrivAge:Area"]
    groups = {g.name: g for g in old._groups}
    contrast = np.zeros(len(old.result.beta))
    contrast[groups["Area"].start + list(old._specs["Area"]._non_base).index("B")] = 1.0
    curve = groups["DrivAge:Area[B]"]
    rows = dict(spec.level_design_rows(X["DrivAge"].to_numpy()))["B"]
    contrast[curve.start : curve.end] = rows.mean(axis=0)
    covariance, _ = old._coef_covariance

    new = held_level_fit(X, y, method)
    row, _ = shown_main_effect(new)
    # Two fits of one model from different coordinates agree to the solver's
    # tolerance, not to rounding.
    assert row.coef == pytest.approx(contrast @ old.result.beta, rel=1e-6)
    assert row.se == pytest.approx(
        np.sqrt(covariance_quadratic_form(covariance, contrast)), rel=1e-5
    )


def test_a_cap_on_a_held_level_bounds_its_average_relativity_as_predicted():
    """A cap on Area bounds B's average relativity as predicted, the number its table shows.

    Before, the cap bound a main effect that had taken the mean of B's curve
    past the hold, where no row reads it: shown at 0.7, while B predicted at 0.45
    of A on average. Now it binds on the predicted average itself, so B's predictions
    rise: at age 45 from 0.909 to 1.006 and at 59 from 0.092 to 0.202, against
    a truth of 0.868 and 0.831. The owner accepted this change: a cap now
    bounds a number with a meaning. The data determine that number, so the
    summary gives its standard error, from the covariance with no cap row
    held; before, the main effect moved with the unread part of the curve and
    its error was blank.
    """
    X, y = held_level_book()
    quotes = pd.DataFrame({"DrivAge": [45.0, 59.0], "Area": "B"})

    def capped():
        return Categorical(base="A", constraint=Constraint.fit.cap(0.7, 1.5))

    with shared_centring():
        before = held_level_fit(X, y, "fit", area=capped())
    after = held_level_fit(X, y, "fit", area=capped())
    assert before.result.converged and after.result.converged

    log_ratio = predicted_log_ratio(after, X)
    tol = decomposition_tolerance(log_ratio)
    row, _ = shown_main_effect(after)
    assert abs(row.coef - log_ratio.mean()) <= tol
    assert np.log(0.7) - tol <= row.coef <= np.log(1.5) + tol
    assert np.isfinite(row.se) and row.se > 0.0
    assert np.exp(predicted_log_ratio(before, X).mean()) < 0.5
    np.testing.assert_allclose(before.predict(quotes), [0.9091, 0.0920], rtol=2e-3)
    np.testing.assert_allclose(after.predict(quotes), [1.0060, 0.2021], rtol=2e-3)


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
    X, y = held_level_book()
    with shared_centring():
        old = held_level_fit(X, y, method, discrete=discrete, n_bins=n_bins)
    new = held_level_fit(X, y, method, discrete=discrete, n_bins=n_bins)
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


@pytest.mark.pins_behaviour
def test_superlss_keeps_the_released_centring_of_a_held_curve():
    """Pins that a SuperLSS curve held past its last response keeps the centring every curve has.

    ``SuperGLM`` centres a held curve as scored; SuperLSS changes its
    decomposition with the correction of its own scan, which counts a
    right-censored zero as a zero response. Until then its mean's main effect
    for B is the released one, far below B's average relativity as predicted.
    The book is Poisson, so the size sits at its Poisson limit and the fit
    says so; that is beside the point here.
    """
    from superglm import SuperLSS, cat, s
    from superglm.distributional import NegativeBinomialLS
    from superglm.terms import interaction

    X, y = held_level_book()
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
    shown = float(effect.effect[list(effect.levels).index("B")])
    assert shown < predicted_log_ratio(model, X).mean() - 1.0
