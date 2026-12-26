"""The certificate's floor screen (``mode_score._column_sum_screen``).

Before ``penalized_mode_residual`` forms a failing column's floor sums, a
Cauchy-Schwarz bound on them, from the column's spread formed once per design,
decides whether the floor can reach the bar and whether the weak test can
hold.  Where it decides, the sums are not formed; elsewhere they are, as
before.  Each test below fails under the named mutation (run by hand):

- a fit whose bounds decide forms no floor sums and is bit-identical to one
  that forms them all (mutation: no screen);
- the bounds are never below the sums, on states where Cauchy-Schwarz is
  tight and the weighted centre lies far from the column mean, and the screen
  never clears a weak column (mutations: the bound without its anchor term
  ``|c - m| sqrt(n)``; the bound halved; the weak screen without its
  weight-ratio test);
- on extreme columns the bounds still hold, no floating-point warning
  escapes, and the screen clears exactly the columns the exact weak test
  leaves (mutations: the rounding inflation set to 1; no underflow allowance;
  no finiteness guard, or the guard with the weight first; zero-weight rows
  not masked);
- an in-place update of a block's buffers reaches the bounds (mutation: a
  digest that ignores the buffers);
- a column the weight or shift tests leave weak-open is never read
  (mutation: the spreads formed before those tests);
- a block's spreads come from the cache entry whose digest was checked
  (mutation: the cache read again after the check);
- a bound that overflows leaves its column to the exact sums without a
  floating-point error (mutation: the bound outside ``np.errstate``);
- control: where the floor binds or a column is weak, the sums are formed and
  decide as before.
"""

from __future__ import annotations

import sys
import warnings

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

import superglm.solvers.mode_score as mode_score
from superglm import Categorical, Numeric, Spline, SuperGLM
from superglm._roundoff import gamma
from superglm.group_matrix import (
    DenseGroupMatrix,
    DesignMatrix,
    FactorSmoothGroupMatrix,
    SparseSSPGroupMatrix,
)


def _floor_sum_columns(monkeypatch) -> list[int]:
    """Columns ``penalized_mode_residual`` forms floor sums for, recorded per call."""
    formed: list[int] = []
    real = mode_score.column_sums

    def recording(dm, columns, *args, **kwargs):
        if sys._getframe(1).f_code.co_name == "penalized_mode_residual":
            formed.append(len(columns))
        return real(dm, columns, *args, **kwargs)

    monkeypatch.setattr(mode_score, "column_sums", recording)
    return formed


def _fit() -> SuperGLM:
    rng = np.random.default_rng(7)
    n = 3_000
    frame = pd.DataFrame(
        {
            "a": rng.uniform(size=n),
            "b": rng.uniform(size=n),
            "c": rng.choice(list("pqrs"), n),
            "d": 40.0 + 5.0 * rng.normal(size=n),
        }
    )
    eta = -1.0 + np.sin(2 * np.pi * frame["a"]) + 0.5 * frame["b"] ** 2 + 0.02 * (frame["d"] - 40)
    y = rng.poisson(np.exp(eta + 0.3 * (frame["c"] == "p"))).astype(float)
    features = {"a": Spline(kind="ps", k=8), "b": Spline(kind="ps", k=8)}
    features.update(c=Categorical(), d=Numeric())
    model = SuperGLM(family="poisson", features=features, selection_penalty=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit_reml(frame, y)
    return model


def _outputs(model: SuperGLM) -> tuple:
    diagnostics = model.reml_diagnostics()
    lambdas = diagnostics["lambdas"]
    return (
        np.asarray(model.result.beta).tobytes(),
        float(model.result.intercept),
        tuple((key, float(lambdas[key])) for key in sorted(lambdas)),
        diagnostics["n_reml_iter"],
        diagnostics["termination_reason"],
        model._reml_profile["irls_iters"],
    )


def test_a_decided_floor_forms_no_column_sums(monkeypatch):
    """Mutation: no screen. The fit then forms every failing column's sums, to the same outputs."""
    formed = _floor_sum_columns(monkeypatch)
    screened = _outputs(_fit())
    assert formed == []
    monkeypatch.setattr(mode_score, "_column_sum_screen", lambda *args, **kwargs: None)
    exact = _outputs(_fit())
    assert sum(formed) > 0
    assert screened == exact


def _state(seed: int, weights: str):
    """A design whose second column's floor sum is tight under Cauchy-Schwarz.

    Dense columns ``N(0, 1)``, ``40 + 5 N(0, 1)`` and one on 5% of the rows,
    then an ``fs`` block: ``(1, u)`` on each of three levels.  The row score
    is ``+-(x_1 - m_1)``, so ``sum |x_1 - m_1| |s| = ||x_1 - m_1|| ||s||``.  ``weights``: ``"flat"`` (the weighted centre is the column
    mean), ``"skew"`` (weight 1e-3 below 45 on the second column, so its
    centre lies far from its mean) or ``"weak"`` (weight 1e-30 on the third
    column's rows, which leaves it weakly identified).
    """
    rng = np.random.default_rng(seed)
    n = 2_000
    x = np.column_stack(
        [
            rng.normal(size=n),
            40.0 + 5.0 * rng.normal(size=n),
            np.where(rng.uniform(size=n) < 0.05, rng.uniform(1.0, 2.0, size=n), 0.0),
        ]
    )
    w = {
        "flat": np.ones(n),
        "skew": np.where(x[:, 1] > 45.0, 1.0, 1e-3),
        "weak": np.where(x[:, 2] != 0.0, 1e-30, 1.0),
    }[weights]
    factor_smooth = FactorSmoothGroupMatrix(
        sp.csr_matrix(np.column_stack([np.ones(n), rng.uniform(size=n)])),
        rng.integers(0, 3, size=n).astype(np.intp),
        3,
        natural_map=np.eye(2),
        levels=("a", "b", "c"),
        repeated_penalty_components=(("wiggle", np.eye(2)),),
        factor_basis="fs",
    )
    dm = DesignMatrix([DenseGroupMatrix(x), factor_smooth], n=n, p=9)
    positive = np.ones(n, dtype=bool)
    mean_x, sum_w, diagonal = mode_score.weighted_column_centring(dm, w, positive)
    row_score = rng.choice([-1.0, 1.0], size=n) * np.abs(x[:, 1] - mean_x[1])
    eta_tilde = mode_score.centred_matvec(dm, np.linspace(0.05, 0.4, 9), mean_x)
    return dm, w, positive, mean_x, sum_w, diagonal, row_score, eta_tilde


@pytest.mark.parametrize("seed", [0, 1])
@pytest.mark.parametrize("weights", ["flat", "skew", "weak"])
def test_the_screen_bounds_the_column_sums(seed, weights):
    """Mutations: the bound without ``|c - m| sqrt(n)`` (red on ``skew``); halved (red on ``flat``); the weak screen without its weight-ratio test (red on ``weak``)."""
    dm, w, positive, mean_x, _, _, row_score, eta_tilde = _state(seed, weights)
    columns = np.arange(dm.p)
    absolute, predictor = np.abs(row_score), w * np.abs(eta_tilde)
    penalty = np.array([0.0, 2.0, 0.0, *[1.0] * 6])
    evaluation, represented, identified = mode_score._column_sum_screen(
        dm, columns, mean_x, absolute, predictor, w, positive, penalty, columns >= 0
    )
    sums = mode_score.column_sums(dm, columns, mean_x, (absolute, predictor, w), positive)
    assert np.all(evaluation >= sums[0]) and np.all(represented >= sums[1])
    weak = sums[2] + penalty <= gamma(dm.n) * float(np.max(w)) * sums[3]
    assert not np.any(identified & weak)
    # neither side is vacuous: the screen clears columns, and a weak one exists
    assert weak[2] if weights == "weak" else np.all(identified)


@pytest.mark.pins_behaviour
def test_an_open_floor_or_weak_test_forms_the_sums(monkeypatch):
    """Pins: where the bound leaves a decision open, the sums are formed and decide as before.

    A bar of 100 eps sits below the floor of 2,000 rows (``gamma_n`` alone is
    2.2e-13), so the floor binds; weight 1e-30 on a column's rows leaves it
    weakly identified.  Master forms the sums for every failing column too.
    """
    formed = _floor_sum_columns(monkeypatch)
    for weights, bar in (("flat", mode_score.mode_certification_bar(1e-30)), ("weak", 1e-8)):
        dm, w, positive, mean_x, sum_w, diagonal, row_score, eta_tilde = _state(3, weights)
        zeros = np.zeros(dm.p)
        formed.clear()
        residual = mode_score.penalized_mode_residual(
            dm=dm,
            row_score=row_score,
            fisher_weights=w,
            positive_prior=positive,
            mean_x=mean_x,
            centered_scale=np.sqrt(diagonal / sum_w),
            alpha=0.0,
            eta_tilde=eta_tilde,
            penalty_score=zeros,
            penalty_magnitude=zeros,
            penalty_curvature=zeros,
            sum_w=sum_w,
            bar=bar,
        )
        assert sum(formed) == int(np.count_nonzero(residual.relative[1:] > bar))
        if weights == "flat":
            assert residual.floor_binding
        else:
            assert residual.weak[2]


# Extreme one-column states: ``(x, w)``; the row magnitudes are ``|x - m|``.
_EXTREMES = {
    # Cauchy-Schwarz tight in exact arithmetic: only the rounding inflation
    # keeps the bound above the formed sum
    "tight": (np.array([1.0, -1.0] * 3), np.ones(6)),
    # squared deviations underflow to 0: only the allowance covers the sum
    "underflow": (np.array([1e-162, -1e-162]), np.ones(2)),
    # zero-weight rows far out: masked before squaring, as the exact sums do
    "zero_weight": (np.array([1.0, -1.0, 1.0, 1e308, -1e308]), np.array([1.0, 1.0, 1.0, 0.0, 0.0])),
    # the unweighted mass overflows while the weighted curvature is finite,
    # with weights far below 1 and of order 1: the exact test marks it weak
    "mass_small": (
        np.array([6e153, 6e153, -6e153, -6e153]),
        np.array([9e-150, 9e-150, 1e-150, 1e-150]),
    ),
    "mass_unit": (np.array([6e153, 6e153, -6e153, -6e153]), np.array([0.9, 0.9, 0.1, 0.1])),
}


@pytest.mark.parametrize("case", sorted(_EXTREMES))
def test_the_screen_on_extreme_columns(case):
    """Mutations: inflation 1 (red on ``tight``); no allowance (``underflow``); zero rows unmasked (``zero_weight``); no finiteness guard (both ``mass``); the guard with the weight first (``mass_small``)."""
    x, w = _EXTREMES[case]
    dm = DesignMatrix([DenseGroupMatrix(x)], n=x.size, p=1)
    positive = w > 0.0
    mean_x = np.array([float(x[positive] @ w[positive]) / float(np.sum(w))])
    rows = (
        np.where(positive, np.abs(x - mean_x[0]), 0.0) if case != "underflow" else np.full(2, 1e150)
    )
    penalty = np.zeros(1) if case in ("zero_weight", "mass_small", "mass_unit") else np.ones(1)
    with warnings.catch_warnings(), np.errstate(all="raise"):
        warnings.simplefilter("error")
        evaluation, represented, identified = mode_score._column_sum_screen(
            dm, np.arange(1), mean_x, rows, rows, w, positive, penalty, np.ones(1, dtype=bool)
        )
    with np.errstate(over="ignore"):
        sums = mode_score.column_sums(dm, np.arange(1), mean_x, (rows, rows, w), positive)
        weak = sums[2] + penalty <= gamma(int(np.count_nonzero(w))) * float(np.max(w)) * sums[3]
    assert evaluation[0] >= sums[0, 0] and represented[0] >= sums[1, 0]
    assert identified[0] == (not weak[0])


def test_the_screen_reads_the_current_buffers():
    """Mutation: a digest that ignores the block's arrays (red: the bound held from the first buffers)."""
    x = np.array([1.0, -1.0, -1.0, 1.0])
    matrix = SparseSSPGroupMatrix(sp.csr_matrix(1e-9 * x[:, None]), np.eye(1))
    dm = DesignMatrix([matrix], n=x.size, p=1)
    w, positive, rows = np.ones(4), np.ones(4, dtype=bool), np.ones(4)
    arguments = (np.zeros(1), rows, rows, w, positive, np.zeros(1), np.ones(1, dtype=bool))
    before = mode_score._column_sum_screen(dm, np.arange(1), *arguments)
    matrix.B.data[:] = x
    after = mode_score._column_sum_screen(dm, np.arange(1), *arguments)
    sums = mode_score.column_sums(dm, np.arange(1), np.zeros(1), (rows, rows, w), positive)
    assert before[0][0] < sums[0, 0] <= after[0][0]


@pytest.mark.parametrize("storage", ["dense", "sparse"])
def test_the_screen_reads_a_transposed_square_buffer(storage):
    """Mutation: a digest that ignores the array's layout or sparse format (red: the old bound)."""
    block = np.zeros((3, 3))
    block[0] = [0.0, 1.0, -1.0]
    if storage == "dense":
        matrix = DenseGroupMatrix(block)
    else:
        matrix = SparseSSPGroupMatrix(sp.csr_matrix(block), np.eye(3))
    dm = DesignMatrix([matrix], n=3, p=3)
    w, positive, rows = np.ones(3), np.ones(3, dtype=bool), np.ones(3)
    arguments = (np.zeros(3), rows, rows, w, positive, np.zeros(3), np.ones(3, dtype=bool))
    before = mode_score._column_sum_screen(dm, np.arange(3), *arguments)
    if storage == "dense":
        matrix.M = matrix.M.T
    else:
        matrix.B = matrix.B.T
    after = mode_score._column_sum_screen(dm, np.arange(3), *arguments)
    sums = mode_score.column_sums(dm, np.arange(3), np.zeros(3), (rows, rows, w), positive)
    assert before[0][0] < sums[0, 0]
    assert np.all(after[0] >= sums[0])


def test_an_underflowing_bound_leaves_the_certificate_unchanged(monkeypatch):
    """Mutation: the screened floor evaluated without ignoring underflow (red: the trap raises).

    The column is of order 1e-140, so the screen's bound on its represented sum
    is tiny but positive, and scaling it by the unit roundoff underflows.
    """
    x = 1e-140 * np.array([1.0, -1.0, 1.0, -1.0001])
    dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=4, p=1)
    w, positive = np.ones(4), np.ones(4, dtype=bool)
    mean_x, sum_w, diagonal = mode_score.weighted_column_centring(dm, w, positive)

    def residual():
        with np.errstate(under="raise"):
            return mode_score.penalized_mode_residual(
                dm=dm,
                row_score=np.array([1.0, 1.0, -1.0, -1.0]),
                fisher_weights=w,
                positive_prior=positive,
                mean_x=mean_x,
                centered_scale=np.sqrt(diagonal / sum_w),
                alpha=0.0,
                eta_tilde=np.zeros(4),
                penalty_score=np.zeros(1),
                penalty_magnitude=np.zeros(1),
                penalty_curvature=np.zeros(1),
                sum_w=sum_w,
                bar=1e-12,
            )

    screened = residual()
    monkeypatch.setattr(mode_score, "_column_sum_screen", lambda *args, **kwargs: None)
    exact = residual()
    assert np.array_equal(screened.bar_effective, exact.bar_effective)
    assert np.array_equal(screened.weak, exact.weak)


@pytest.mark.parametrize("open_by", ["shift", "weights"])
def test_a_weak_open_column_is_never_read(monkeypatch, open_by):
    """Mutation: the spreads formed before the weight and shift tests (red: one whole ``fs`` pass)."""
    dm, w, positive, mean_x, _, _, row_score, eta_tilde = _state(0, "flat")
    if open_by == "weights":
        w = w.copy()
        w[0] = 1e-20
    passes = []
    real = mode_score._factor_smooth_level_sums
    monkeypatch.setattr(
        mode_score, "_factor_smooth_level_sums", lambda *a: passes.append(1) or real(*a)
    )
    columns = np.arange(dm.p)
    unshifted = np.full(dm.p, open_by != "shift")
    absolute, predictor = np.abs(row_score), w * np.abs(eta_tilde)
    evaluation, _, identified = mode_score._column_sum_screen(
        dm, columns, mean_x, absolute, predictor, w, positive, np.ones(dm.p), unshifted
    )
    assert passes == [] and not np.any(identified) and np.all(np.isinf(evaluation))


def test_spreads_come_from_the_entry_whose_digest_was_checked():
    """Mutation: the cache read again after the digest check (red: a second read's entry is used)."""
    x = np.array([1.0, -1.0, 2.0, -2.0])
    dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=4, p=1)
    positive = np.ones(4, dtype=bool)
    expected = mode_score.column_spreads(dm, np.arange(1), positive)
    held = dm._structured_layout_cache[mode_score._SPREAD_KEY]
    stored = (held[0][0], np.full(1, 7.0), np.zeros(1), np.zeros(1))

    class Overlapping(dict):
        """Every read after the first sees an entry another call stored in between."""

        reads = 0

        def __getitem__(self, key):
            self.reads += 1
            return dict.__getitem__(self, key) if self.reads == 1 else stored

        def get(self, key, default=None):
            return self[key] if key in self else default

    dm._structured_layout_cache[mode_score._SPREAD_KEY] = Overlapping(held)
    assert np.array_equal(mode_score.column_spreads(dm, np.arange(1), positive), expected)


def test_an_overflowing_bound_leaves_the_column_to_the_exact_sums(monkeypatch):
    """Mutation: the screen's bound outside ``np.errstate`` (red: the overflow raises).

    The column and the predictor have disjoint rows, so the represented sum is
    0, while its bound, about 4.4e307, overflows when added to the penalty
    magnitude 1.5e308.
    """
    x = np.array([4e153, -4e153, 0.0, 0.0])
    dm = DesignMatrix([DenseGroupMatrix(x[:, None])], n=4, p=1)
    w, positive = np.ones(4), np.ones(4, dtype=bool)
    mean_x, sum_w, diagonal = mode_score.weighted_column_centring(dm, w, positive)

    def residual():
        with np.errstate(over="raise"):
            return mode_score.penalized_mode_residual(
                dm=dm,
                row_score=np.array([1.0, 0.0, 0.0, 0.0]),
                fisher_weights=w,
                positive_prior=positive,
                mean_x=mean_x,
                centered_scale=np.sqrt(diagonal / sum_w),
                alpha=0.0,
                eta_tilde=np.array([0.0, 0.0, 5.5e153, -5.5e153]),
                penalty_score=np.zeros(1),
                penalty_magnitude=np.array([1.5e308]),
                penalty_curvature=np.zeros(1),
                sum_w=sum_w,
                bar=1e-12,
            )

    screened = residual()
    monkeypatch.setattr(mode_score, "_column_sum_screen", lambda *args, **kwargs: None)
    exact = residual()
    assert np.array_equal(screened.bar_effective, exact.bar_effective)
    assert np.array_equal(screened.weak, exact.weak)


@pytest.mark.parametrize("binned", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_a_factor_smooths_sums_take_one_pass(monkeypatch, basis, binned):
    """Convergence screening for ``fs`` and ``sz`` factor smooths would be slow or miss zero-weight rows if it formed per-column matrix products instead of one pass."""
    r = np.random.default_rng(3)
    n, levels, k = 3000, 12, 5
    table = np.round(r.random((40, 7)) * (r.random((40, 7)) < 0.6), 3)
    bins = r.integers(0, 40, n)
    matrix = FactorSmoothGroupMatrix(
        table if binned else sp.csr_matrix(table[bins]),
        r.integers(0, levels, n),
        levels,
        natural_map=r.normal(size=(7, k)),
        levels=range(levels),
        repeated_penalty_components=(),
        factor_basis=basis,
        bin_idx=bins if binned else None,
    )
    p = matrix.shape[1]
    columns = np.column_stack([matrix.matvec(unit) for unit in np.eye(p)])
    centre = columns.mean(axis=0) + r.normal(0.0, 0.1, p)
    positive = r.random(n) > 0.1
    a, b, w = (r.random(n) * positive for _ in range(3))
    away = np.abs(columns - centre)
    expected = np.stack((a @ away, b @ away, w @ away**2, positive.astype(float) @ away**2))

    products = []
    real = FactorSmoothGroupMatrix.matvec
    monkeypatch.setattr(
        FactorSmoothGroupMatrix, "matvec", lambda self, v: products.append(1) or real(self, v)
    )
    sums = mode_score.column_sums(
        DesignMatrix([matrix], n, p), np.arange(p), centre, (a, b, w), positive
    )

    assert not products
    np.testing.assert_allclose(sums, expected, rtol=1e-12)
