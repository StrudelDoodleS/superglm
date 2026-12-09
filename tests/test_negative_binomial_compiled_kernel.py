"""The compiled NB2 near-Poisson series.

The series is the v0.40.0 per-row loop (``tests/_nb_series_reference.py``)
compiled operation for operation, so it is held to that loop's bits.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

import superglm.distributional.kernels._negative_binomial_numba as compiled
from superglm._parallel import parallel_config
from tests import _nb_series_reference as reference
from tests._distributional_family_kernels import negative_binomial as nb_kernel


def _stress_rows(seed: int, n_rows: int = 4000, max_count: float = 2.0**40):
    """Series candidates and near-candidates across the finite-theta domain."""
    rng = np.random.default_rng(seed)
    theta = np.exp(rng.uniform(-5.0, 25.0, n_rows))
    ratio = np.exp(rng.uniform(np.log(2.0**-40), np.log(1.0 / 15.0), n_rows))
    mean = theta * ratio
    counts = np.floor(
        rng.uniform(0.0, 1.0, n_rows) * (theta / 16.0 + 2.0) * rng.uniform(0, 1.1, n_rows)
    )
    counts = np.minimum(counts, max_count).astype(np.int64)
    return counts, mean, theta


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("order", [1, 2])
def test_compiled_series_is_the_reference_loop_bit_for_bit(seed: int, order: int) -> None:
    counts, mean, theta = _stress_rows(seed)
    _, remainder_error, remainder_scale = nb_kernel._ratio_remainder(mean / theta)
    arguments = (counts, mean, theta, remainder_error, remainder_scale, order)
    expected = reference._theta_series(*arguments)
    assert np.count_nonzero(np.any(expected[0], axis=1)) > 500
    for computed, oracle in zip(nb_kernel._theta_series(*arguments), expected, strict=True):
        assert computed.dtype == oracle.dtype
        np.testing.assert_array_equal(computed.view(np.uint8), oracle.view(np.uint8))


@pytest.mark.parametrize("workers", [1, 4])
def test_one_serial_pass_and_pooled_blocks_agree_bit_for_bit(workers: int) -> None:
    """The pooled blocks give the single serial pass's bits at every worker count."""
    counts, mean, theta = _stress_rows(5, 9000)
    candidate_scale = np.maximum(mean, np.maximum(counts.astype(float) - 1.0, 0.0))
    rows = np.flatnonzero(candidate_scale / theta <= nb_kernel._SERIES_RATIO).astype(np.int64)
    assert rows.size >= nb_kernel._PARALLEL_MIN_ROWS, "the pooled route must run"
    _, remainder_error, remainder_scale = nb_kernel._ratio_remainder(mean / theta)
    use = np.zeros((len(counts), 2), dtype=np.bool_)
    natural, direct = np.zeros((len(counts), 2)), np.zeros((len(counts), 2))
    compiled.theta_series_serial(
        rows,
        counts,
        mean,
        theta,
        candidate_scale,
        remainder_error,
        remainder_scale,
        2,
        nb_kernel._SERIES_ORDER,
        nb_kernel._SERIES_EXPONENTS,
        nb_kernel._SERIES_BERNOULLI,
        use,
        natural,
        direct,
    )
    with parallel_config(n_jobs=workers):
        pooled = nb_kernel._theta_series(counts, mean, theta, remainder_error, remainder_scale, 2)
    for serial, block in zip((use, natural, direct), pooled, strict=True):
        np.testing.assert_array_equal(serial.view(np.uint8), block.view(np.uint8))


def test_public_rows_are_unchanged_by_compiling_the_series(monkeypatch: pytest.MonkeyPatch) -> None:
    counts, mean, theta = _stress_rows(11, 3000, max_count=500.0)
    weights = np.ones(len(counts))
    compiled_rows = nb_kernel.evaluate_negative_binomial_rows(counts, mean, theta, weights, "prior")
    monkeypatch.setattr(nb_kernel, "_theta_series", reference._theta_series)
    reference_rows = nb_kernel.evaluate_negative_binomial_rows(
        counts, mean, theta, weights, "prior"
    )
    for name in ("optimizing_log_likelihood", "score", "hessian_packed"):
        np.testing.assert_array_equal(getattr(compiled_rows, name), getattr(reference_rows, name))


def test_series_rows_dispatch_to_the_compiled_core(monkeypatch: pytest.MonkeyPatch) -> None:
    """No series row runs in Python: every candidate goes through one compiled call."""
    calls: list[int] = []
    serial = compiled.theta_series_serial

    def counted(rows, *arguments):
        calls.append(len(rows))
        return serial(rows, *arguments)

    monkeypatch.setattr(compiled, "theta_series_serial", counted)
    # The series' candidates are the array route's; the compiled rows take them in the kernel.
    monkeypatch.setattr(nb_kernel, "_compiled_rows", lambda *args, **kwargs: None)
    counts, mean, theta = _stress_rows(3, 7000, max_count=500.0)
    nb_kernel.evaluate_negative_binomial_rows(counts, mean, theta, np.ones(len(counts)), "prior")
    candidates = np.maximum(mean, np.maximum(counts - 1.0, 0.0)) / theta <= nb_kernel._SERIES_RATIO
    expected = int(np.count_nonzero(candidates))
    block = compiled._PARALLEL_BLOCK
    whole = [expected] if expected < nb_kernel._PARALLEL_MIN_ROWS else None
    assert calls == (whole or [min(block, expected - start) for start in range(0, expected, block)])


@pytest.mark.parametrize("prior", (True, False), ids=("prior", "frequency"))
def test_a_count_zero_row_in_the_window_is_the_rows_own_direct_channels(prior: bool) -> None:
    """The closed form's premise and result on the window's corners: ``_row`` serves every
    count-0 row there, and the closed form is its value to the bit, its mean channels to the
    bit, and its size channels to the bit where ``_row``'s recurrence route takes them (a ratio
    past the series' start, or a Poisson limit), else to the series' rounding. Mutation check:
    any change to the closed form's arithmetic or its Poisson limit."""
    window = compiled._ZERO_ROW_WINDOW
    axis = (-window, -60.0, -3.0, -1e-3, 0.0, 2.0, 60.0, window)
    weights = (math.exp(-window), 1e-3, 1.0, math.exp(window)) if prior else (1.0, 3.0, 2.0**53)
    scratch = tuple(np.empty(nb_kernel._SERIES_ORDER) for _ in range(3))
    tables = (nb_kernel._SERIES_EXPONENTS, nb_kernel._SERIES_BERNOULLI)
    exact = 0
    for eta_mean, eta_theta, weight in itertools.product(axis, axis, weights):
        mean, theta = math.exp(eta_mean), math.exp(eta_theta)
        row = compiled._row(0, mean, theta, weight, prior, 2, *tables, *scratch)
        closed = compiled._zero_count_row(mean, theta, weight, prior, 2)
        assert row[0] and closed[0], (eta_mean, eta_theta, weight)
        direct = row[7:]
        assert closed[1] == row[1]
        assert (closed[2], closed[4], closed[5]) == (direct[0], direct[2], direct[3])
        if mean / theta > nb_kernel._SERIES_RATIO or closed[3] == 0.0:
            assert (closed[3], closed[6]) == (direct[1], direct[4])
            exact += 1
        else:
            np.testing.assert_allclose((closed[3], closed[6]), (direct[1], direct[4]), rtol=1e-13)
    assert 0 < exact < len(axis) ** 2 * len(weights)


def test_a_blocks_likelihood_is_the_sum_of_its_rows_whatever_they_cancel() -> None:
    """Two rows of a frequency weight ``2^51`` whose values cancel, ``-2^51 log(1.875)`` and
    ``2^51 log(5!/2^6)``, around 254 small ones: the block's value is the sum of the values its
    rows form, within ``u`` of itself and ``gamma_n^2`` of their magnitudes (compensated
    summation), where a plain running sum leaves the small rows below the large rows' last place.
    Mutation check: sum the rows with plain adds."""
    n = 256
    eta_mean = np.full(n, math.log(0.01))
    eta_mean[0], eta_mean[-1] = math.log(0.875), 0.0
    counts = np.zeros(n)
    counts[-1] = 5.0
    weights = np.ones(n)
    weights[[0, -1]] = 2.0**51
    rows = nb_kernel.negative_binomial_predictor_rows(counts, weights, "frequency", 0.0)

    def block(first: int, last: int) -> float:
        stack = np.zeros((7, n))
        stack[0] = eta_mean
        completed, value = rows.evaluate(0, first, last, stack, 0)
        assert completed
        return value

    values = [block(i, i + 1) for i in range(n)]
    exact = math.fsum(values)
    gamma = n * 2.0**-53 / (1.0 - n * 2.0**-53)
    bound = 2.0**-53 * abs(exact) + gamma**2 * math.fsum(map(abs, values))
    assert abs(exact) < 2.0**-40 * math.fsum(map(abs, values))
    assert abs(block(0, n) - exact) <= bound
