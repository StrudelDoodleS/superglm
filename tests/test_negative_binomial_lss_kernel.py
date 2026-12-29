"""Behavioral mathematics for the normalized NB2 LSS row kernel."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest

from tests import _nb_series_reference as series_reference
from tests._distributional_family_kernels import negative_binomial as nb_kernel
from tests._negative_binomial_lss_oracles import (
    NEGATIVE_BINOMIAL_LSS_CASES,
    NegativeBinomialLSSOracleCase,
)

NegativeBinomialDerivativeRepresentationError = (
    nb_kernel.NegativeBinomialDerivativeRepresentationError
)
NegativeBinomialNumericalDomainError = nb_kernel.NegativeBinomialNumericalDomainError
evaluate_negative_binomial_rows = nb_kernel.evaluate_negative_binomial_rows


def test_nb2_initializer_and_poisson_evidence_accept_only_primitive_rows() -> None:
    response = np.array([0.0, 1.0, 2.0, 4.0])
    counts = response.astype(np.int64)
    weights = np.ones(4)

    theta = nb_kernel.initialize_negative_binomial(
        response,
        counts,
        weights,
        "frequency",
    )

    assert theta.shape == (4, 2)
    assert np.all(np.isfinite(theta))
    assert np.all(theta > 0.0)
    assert not theta.flags.writeable
    assert isinstance(
        nb_kernel.has_resolved_poisson_boundary(
            response,
            counts,
            weights,
            "frequency",
        ),
        bool,
    )


@pytest.mark.parametrize(
    ("weights", "rows_checked"),
    [(np.ones(400), 9), (np.arange(400) % 3 + 1.0, 400)],
    ids=["equal-weights", "varying-weights"],
)
def test_nb2_start_check_reads_one_row_per_count_when_weights_are_equal(
    monkeypatch: pytest.MonkeyPatch, weights: np.ndarray, rows_checked: int
) -> None:
    """Kills reading every row when one per count decides it, or dropping a row's own weight."""
    counts = np.arange(400) % 9
    response = counts.astype(np.float64)
    evaluate = nb_kernel.evaluate_negative_binomial_rows
    seen = []

    def spy(rows, *args, **kwargs):
        seen.append(len(rows))
        return evaluate(rows, *args, **kwargs)

    monkeypatch.setattr(nb_kernel, "evaluate_negative_binomial_rows", spy)
    theta = nb_kernel.initialize_negative_binomial(response, counts, weights, "frequency")

    assert seen == [rows_checked]
    assert theta.shape == (400, 2)


def test_nb2_start_rounds_its_exact_sums_once() -> None:
    """Kills a running sum of numbers that are not whole, or that add up past 2**53, and one
    product of a size that is not the number of rows."""
    rng = np.random.default_rng(3)
    for values in (
        rng.integers(0, 9, 5000).astype(np.float64),
        rng.random(5000),
        np.array([2.0**53, 1.0, 1.0]),
        np.array([2.0**53, 1.0, 1.0, -(2.0**53)]),
    ):
        assert nb_kernel._exact_sum(values) == math.fsum(values)
    mean = 0.1 + rng.random()
    response = rng.poisson(0.3, 5000) / rng.uniform(0.2, 1.0, 5000)
    weights = rng.uniform(0.2, 1.0, 5000)
    terms = weights * (response - mean) * (response - mean) - mean
    expected = math.fsum([mean * mean] * 5000) / math.fsum(terms)
    assert nb_kernel._moment_theta_candidate(response, weights, "prior", mean) == expected


def test_nb2_start_falls_back_when_the_check_refuses_its_first_candidate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    counts = np.arange(400) % 9
    response = counts.astype(np.float64)
    weights = np.ones(400)
    first = nb_kernel.initialize_negative_binomial(response, counts, weights, "frequency")
    evaluate = nb_kernel.evaluate_negative_binomial_rows
    candidates = []

    def refuse_the_first(rows, mean, theta, *args, **kwargs):
        candidates.append(theta[0])
        if len(candidates) == 1:
            raise ValueError("refused")
        return evaluate(rows, mean, theta, *args, **kwargs)

    monkeypatch.setattr(nb_kernel, "evaluate_negative_binomial_rows", refuse_the_first)
    fallback = nb_kernel.initialize_negative_binomial(response, counts, weights, "frequency")

    assert len(candidates) == 2
    assert candidates[0] == first[0, 1]
    assert np.all(fallback[:, 1] == candidates[1])
    assert candidates[1] != candidates[0]


def test_nb2_start_refuses_a_sample_past_the_recurrence_budget_by_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One row per count is under this budget, and the fit's first evaluation would then refuse
    with no remedy to offer. Mutation check: a start that always reads one row per count passes."""
    monkeypatch.setattr(nb_kernel, "_MAX_RECURRENCE_CELLS", 100)
    counts = np.arange(400) % 9
    response = counts.astype(np.float64)
    with pytest.raises(nb_kernel.NegativeBinomialInitializationError) as refused:
        nb_kernel.initialize_negative_binomial(response, counts, np.ones(400), "frequency")
    remedy = str(refused.value.__cause__)
    assert "recurrence cells" in remedy and "frequency weights" in remedy and "offset" in remedy


@pytest.mark.parametrize(
    ("response", "counts", "weights"),
    [
        ([0.0, 1.0, 2.0, 4.0], np.array([0, 1, 2, 4]), np.ones(4)),
        (np.array([0.0, 1.0, 2.0, 4.0], dtype=np.float32), np.array([0, 1, 2, 4]), np.ones(4)),
        (np.array([0.0, 1.0, 2.0, 4.0]), [0, 1, 2, 4], np.ones(4)),
        (
            np.array([0.0, 1.0, 2.0, 4.0]),
            np.array([0.0, 1.0, 2.0, 4.0], dtype=np.float32),
            np.ones(4),
        ),
        (np.array([0.0, 1.0, 2.0, 4.0]), np.array([0, 1, 2, 4]), [1.0, 1.0, 1.0, 1.0]),
        (np.array([0.0, 1.0, 2.0, 4.0]), np.array([0, 1, 2, 4]), np.ones(4, dtype=np.int64)),
    ],
    ids=(
        "response-list",
        "response-float32",
        "count-list",
        "count-float32",
        "weight-list",
        "weight-int64",
    ),
)
def test_nb2_initialization_primitives_require_literal_numpy_rows(
    response: object,
    counts: object,
    weights: object,
) -> None:
    with pytest.raises(ValueError, match="NumPy|float64"):
        nb_kernel.initialize_negative_binomial(response, counts, weights, "frequency")
    with pytest.raises(ValueError, match="NumPy|float64"):
        nb_kernel.has_resolved_poisson_boundary(response, counts, weights, "frequency")


def _evaluate_case(
    case: NegativeBinomialLSSOracleCase,
    *,
    derivative_order: int = 2,
):
    return evaluate_negative_binomial_rows(
        np.array([case.count]),
        np.array([case.mean]),
        np.array([case.theta]),
        np.array([case.weight]),
        case.semantics,
        derivative_order=derivative_order,
    )


def _assert_enclosed(
    actual: np.ndarray,
    expected: tuple[float, ...],
    rtol: tuple[float, ...],
    atol: tuple[float, ...],
) -> None:
    actual_values = np.asarray(actual)
    expected_values = np.asarray(expected)
    error = np.abs(actual_values - expected_values)
    bound = np.asarray(atol) + np.asarray(rtol) * np.abs(expected_values)
    assert np.all(error <= bound), f"error {error!r} exceeds bound {bound!r}"


@pytest.mark.parametrize(
    "case",
    NEGATIVE_BINOMIAL_LSS_CASES,
    ids=lambda case: case.id,
)
def test_row_kernel_matches_independent_normalized_oracle(
    case: NegativeBinomialLSSOracleCase,
) -> None:
    """A wrong NB2 law, exposure transform, or large-theta sign fails here."""

    assert len(NEGATIVE_BINOMIAL_LSS_CASES) == 4
    result = _evaluate_case(case)

    np.testing.assert_allclose(
        result.optimizing_log_likelihood,
        [case.optimizing_log_likelihood],
        rtol=0.0,
        atol=case.value_atol,
    )
    np.testing.assert_allclose(
        result.optimizing_log_likelihood + case.factorial_carrier,
        [case.full_log_likelihood],
        rtol=0.0,
        atol=case.value_atol,
    )
    assert result.score is not None
    _assert_enclosed(
        result.score[0],
        case.natural_score,
        case.score_rtol,
        case.score_atol,
    )
    assert result.hessian_packed is not None
    _assert_enclosed(
        result.hessian_packed[0],
        case.natural_hessian_packed,
        case.hessian_rtol,
        case.hessian_atol,
    )
    assert result.valid.tolist() == [True]


def test_well_conditioned_score_and_hessian_match_finite_differences() -> None:
    """Missing chain factors or the observed cross channel fail this check."""

    point = np.array([2.4, 1.8])
    count = np.array([6])
    weight = np.array([0.75])

    def evaluate(candidate: np.ndarray, order: int):
        return evaluate_negative_binomial_rows(
            count,
            np.array([candidate[0]]),
            np.array([candidate[1]]),
            weight,
            "prior",
            derivative_order=order,
        )

    analytic = evaluate(point, 2)
    assert analytic.score is not None and analytic.hessian_packed is not None
    steps = np.cbrt(np.finfo(np.float64).eps) * np.maximum(1.0, point)
    score_difference = np.empty(2)
    hessian_difference = np.empty((2, 2))
    for coordinate, step in enumerate(steps):
        upper = point.copy()
        lower = point.copy()
        upper[coordinate] += step
        lower[coordinate] -= step
        upper_value = evaluate(upper, 1)
        lower_value = evaluate(lower, 1)
        score_difference[coordinate] = (
            upper_value.optimizing_log_likelihood[0] - lower_value.optimizing_log_likelihood[0]
        ) / (2.0 * step)
        assert upper_value.score is not None and lower_value.score is not None
        hessian_difference[:, coordinate] = (upper_value.score[0] - lower_value.score[0]) / (
            2.0 * step
        )

    expected_hessian = np.array(
        [
            [analytic.hessian_packed[0, 0], analytic.hessian_packed[0, 1]],
            [analytic.hessian_packed[0, 1], analytic.hessian_packed[0, 2]],
        ]
    )
    np.testing.assert_allclose(analytic.score[0], score_difference, rtol=3.0e-7, atol=3.0e-8)
    np.testing.assert_allclose(expected_hessian, hessian_difference, rtol=3.0e-7, atol=3.0e-8)


def test_derivative_order_controls_the_returned_channels() -> None:
    case = NEGATIVE_BINOMIAL_LSS_CASES[2]
    order_zero = _evaluate_case(case, derivative_order=0)
    order_one = _evaluate_case(case, derivative_order=1)
    order_two = _evaluate_case(case, derivative_order=2)

    np.testing.assert_array_equal(
        order_zero.optimizing_log_likelihood, order_two.optimizing_log_likelihood
    )
    assert order_zero.score is None and order_zero.hessian_packed is None
    assert order_one.score is not None and order_one.hessian_packed is None
    np.testing.assert_array_equal(order_one.score, order_two.score)
    assert order_two.hessian_packed is not None


@pytest.mark.parametrize(
    ("counts", "mean", "theta", "weights", "semantics", "message"),
    [
        ([0.5], [1.0], [1.0], [1.0], "prior", "counts"),
        ([0], [0.0], [1.0], [1.0], "prior", "strictly positive"),
        ([0], [1.0], [np.nan], [1.0], "prior", "finite"),
        ([0], [1.0], [1.0], [-1.0], "prior", "strictly positive"),
        ([0], [1.0], [1.0], [1.5], "frequency", "frequency weights"),
    ],
)
def test_invalid_row_states_are_refused_before_evaluation(
    counts: list[float],
    mean: list[float],
    theta: list[float],
    weights: list[float],
    semantics: str,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_negative_binomial_rows(
            np.array(counts),
            np.array(mean),
            np.array(theta),
            np.array(weights),
            semantics,  # type: ignore[arg-type]
        )


def test_unsupported_exponent_ratio_has_typed_numerical_domain_refusal() -> None:
    """A finite input can still lie outside the supported numerical domain."""

    with pytest.raises(FloatingPointError) as caught:
        evaluate_negative_binomial_rows(
            np.array([0]),
            np.array([1.0e308]),
            np.array([1.0e-308]),
            np.ones(1),
            "prior",
            derivative_order=0,
        )

    assert caught.type.__name__ == "NegativeBinomialNumericalDomainError"
    assert "numerical domain" in str(caught.value).lower()


_DOMAIN_LOW = math.ldexp(1.0, -450)
_DOMAIN_HIGH = math.ldexp(1.0, 450)


@pytest.mark.parametrize(
    ("count", "mean", "theta", "weight", "expected_error"),
    [
        (0, _DOMAIN_LOW, _DOMAIN_LOW, 1.0, None),
        (0, _DOMAIN_HIGH, _DOMAIN_HIGH, 1.0, None),
        (0, 1.0, 1.0, _DOMAIN_LOW, None),
        (0, 1.0, 1.0, _DOMAIN_HIGH, None),
        (0, 1.0, 2.0**26, 1.0, None),
        (0, 2.0**26, 1.0, 1.0, None),
        (1, _DOMAIN_LOW, 16.0 * _DOMAIN_LOW, 1.0, None),
        (0, np.nextafter(_DOMAIN_LOW, 0.0), _DOMAIN_LOW, 1.0, NegativeBinomialNumericalDomainError),
        (0, _DOMAIN_LOW, np.nextafter(_DOMAIN_LOW, 0.0), 1.0, NegativeBinomialNumericalDomainError),
        (
            0,
            np.nextafter(_DOMAIN_HIGH, np.inf),
            _DOMAIN_HIGH,
            1.0,
            NegativeBinomialNumericalDomainError,
        ),
        (
            0,
            _DOMAIN_HIGH,
            np.nextafter(_DOMAIN_HIGH, np.inf),
            1.0,
            NegativeBinomialNumericalDomainError,
        ),
        (0, 1.0, 1.0, np.nextafter(_DOMAIN_LOW, 0.0), NegativeBinomialNumericalDomainError),
        (0, 1.0, 1.0, np.nextafter(_DOMAIN_HIGH, np.inf), NegativeBinomialNumericalDomainError),
        (0, 1.0, np.nextafter(2.0**26, np.inf), 1.0, None),
        (0, 1.0, 2.0**52, 1.0, None),
        # Past the Poisson limit a size of any magnitude is valid.
        (0, 1.0, np.nextafter(2.0**52, np.inf), 1.0, None),
        (0, 1.0, np.nextafter(_DOMAIN_HIGH, np.inf), 1.0, None),
        (3, 1.0, 1.0e300, 1.0, None),
        (0, np.nextafter(2.0**26, np.inf), 1.0, 1.0, None),
        (2, 2.0**40, 1.0, 1.0, None),
    ],
)
def test_numerical_domain_endpoints_and_ratio_boundary(
    count: int,
    mean: float,
    theta: float,
    weight: float,
    expected_error: type[NegativeBinomialNumericalDomainError] | None,
) -> None:
    arguments = (
        np.array([count]),
        np.array([mean]),
        np.array([theta]),
        np.array([weight]),
        "prior",
    )
    with np.errstate(all="raise"):
        if expected_error is None:
            result = evaluate_negative_binomial_rows(*arguments, derivative_order=2)
            assert result.score is not None and result.hessian_packed is not None
            assert all(
                np.all(np.isfinite(values))
                for values in (
                    result.optimizing_log_likelihood,
                    result.score,
                    result.hessian_packed,
                )
            )
            return
        with pytest.raises(expected_error) as caught:
            evaluate_negative_binomial_rows(*arguments, derivative_order=0)
    assert caught.type is expected_error


def test_series_candidate_boundary_is_accurate_and_conditioned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    theta = np.array([np.nextafter(20.0, 0.0), np.nextafter(20.0, np.inf), 25.0])
    counts, means = np.full(3, 2, dtype=np.int64), np.full(3, 1.25)
    _, remainder_error, remainder_scale = nb_kernel._ratio_remainder(means / theta)
    use, _, _ = nb_kernel._theta_series(counts, means, theta, remainder_error, remainder_scale, 2)
    np.testing.assert_array_equal(use, [[False, False], [True, True], [True, False]])

    observed = np.empty((3, 2))
    for row, value in enumerate(theta):
        result = evaluate_negative_binomial_rows(
            np.array([2]), np.array([1.25]), np.array([value]), np.ones(1), "prior"
        )
        assert result.score is not None and result.hessian_packed is not None
        observed[row] = result.score[0, 1], result.hessian_packed[0, 2]

    # Frozen from a 100-digit evaluation of the combined recurrence formulas.
    expected = np.array(
        [
            [0.0017003081555539536, -0.00016549757157765076],
            [0.0017003081555539523, -0.00016549757157765057],
            [0.0010999457206778871, -0.00008609266191683774],
        ]
    )
    tolerance = 8.0 * np.finfo(np.float64).eps
    np.testing.assert_allclose(observed, expected, rtol=0.0, atol=tolerance)
    np.testing.assert_allclose(
        np.diff(observed[:2], axis=0),
        np.diff(expected[:2], axis=0),
        rtol=0.0,
        atol=2.0 * tolerance,
    )

    arguments = (
        counts[-1:],
        means[-1:],
        theta[-1:],
        remainder_error[-1:],
        remainder_scale[-1:],
        2,
    )
    # The compiled series is the reference loop bit for bit
    # (test_negative_binomial_compiled_kernel), so the reference shows the
    # power-sum conditioning deciding this row.
    for computed, expected in zip(
        nb_kernel._theta_series(*arguments), series_reference._theta_series(*arguments), strict=True
    ):
        np.testing.assert_array_equal(computed, expected)
    scaled_power_sums = series_reference._scaled_power_sums

    def omit_conditioning(count: int):
        values, errors = scaled_power_sums(count)
        return values, np.zeros_like(errors)

    monkeypatch.setattr(series_reference, "_scaled_power_sums", omit_conditioning)
    np.testing.assert_array_equal(series_reference._theta_series(*arguments)[0], [[True, True]])


@pytest.mark.parametrize("raw_count", [2, 7, 100_000])
def test_scaled_power_sums_are_fixed_width_and_enclose_roundoff(raw_count: int) -> None:
    class NoPowerInt(int):
        def __pow__(self, exponent: object, modulo: object = None) -> int:
            del exponent, modulo
            raise AssertionError("integer exponentiation must not be used")

    count = NoPowerInt(raw_count)
    values, errors = series_reference._scaled_power_sums(count)
    compiled_values, compiled_errors = np.empty(12), np.empty(12)
    nb_kernel._compiled._scaled_power_sums(
        raw_count, nb_kernel._SERIES_BERNOULLI, compiled_values, compiled_errors, np.empty(12)
    )

    assert values.dtype == errors.dtype == np.dtype(np.float64)
    assert np.all(np.isfinite(values)) and np.all(np.isfinite(errors))
    np.testing.assert_array_equal(compiled_values, values)
    np.testing.assert_array_equal(compiled_errors, errors)
    expected = np.array(
        [
            math.fsum((float(offset) / count) ** power for offset in range(count)) / count
            for power in range(12)
        ]
    )
    assert np.all(np.abs(values - expected) <= errors)


def test_recurrence_tiles_never_exceed_the_cell_budget() -> None:
    counts = np.full(257, 256, dtype=np.int64)
    tiles = list(nb_kernel._iter_recurrence_tiles(counts))
    cells = [len(rows) * width for rows, _, width in tiles]

    assert max(cells) == 65_536
    assert sum(cells) == int(np.sum(counts, dtype=np.int64))


def test_requested_derivative_orders_are_actually_lazy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise AssertionError("unrequested derivative work was entered")

    monkeypatch.setattr(nb_kernel, "_theta_series", unexpected)
    result = evaluate_negative_binomial_rows(
        np.array([1]),
        np.array([1.0]),
        np.array([1.0]),
        np.ones(1),
        "prior",
        derivative_order=0,
    )
    assert result.score is None and result.hessian_packed is None

    monkeypatch.undo()
    for order in (0, 1):
        _, natural, direct = nb_kernel._recurrences(
            np.array([1]),
            np.ones(1),
            np.ones(1),
            order,
            np.ones(1, dtype=np.bool_),
        )
        assert natural.shape == direct.shape == (1, order)

    monkeypatch.setattr(series_reference, "_series_hessian_step", unexpected)
    theta = np.array([np.nextafter(20.0, np.inf)])
    _, remainder_error, remainder_scale = nb_kernel._ratio_remainder(np.array([1.25]) / theta)
    arguments = (np.array([2]), np.array([1.25]), theta, remainder_error, remainder_scale, 1)
    expected = series_reference._theta_series(*arguments)
    for computed, reference in zip(nb_kernel._theta_series(*arguments), expected, strict=True):
        assert computed.shape == (1, 1)
        np.testing.assert_array_equal(computed, reference)


def test_compiled_series_writes_only_the_requested_order() -> None:
    """At ``derivative_order=1`` the compiled kernel writes one column and nothing else.

    Numba does not bounds-check, so an order-2 write into an ``(n, 1)`` output
    would land on the next row or past the end without raising.  The outputs
    sit inside sentinel-filled buffers; the sentinels must survive, and the one
    written column must equal the order-2 call's first column bit for bit.
    """
    counts = np.array([2, 0, 5, 1], dtype=np.int64)
    mean = np.array([1.25, 0.4, 3.0, 0.9])
    theta = np.full(4, np.nextafter(400.0, np.inf))
    _, remainder_error, remainder_scale = nb_kernel._ratio_remainder(mean / theta)
    candidate_scale = np.maximum(mean, np.maximum(counts - 1.0, 0.0))
    rows = np.flatnonzero(candidate_scale / theta <= nb_kernel._SERIES_RATIO).astype(np.int64)
    assert rows.size == 4
    pad, n_rows = 8, len(counts)

    def framed(dtype, sentinel, width):
        buffer = np.full(2 * pad + n_rows * width, sentinel, dtype=dtype)
        return buffer, buffer[pad : pad + n_rows * width].reshape(n_rows, width)

    outputs = {}
    for order in (1, 2):
        use_buffer, use = framed(np.bool_, True, order)
        use[:] = False
        natural_buffer, natural = framed(np.float64, -7.25, order)
        direct_buffer, direct = framed(np.float64, -7.25, order)
        nb_kernel._compiled.theta_series_serial(
            rows,
            counts,
            mean,
            theta,
            candidate_scale,
            remainder_error,
            remainder_scale,
            order,
            nb_kernel._SERIES_ORDER,
            nb_kernel._SERIES_EXPONENTS,
            nb_kernel._SERIES_BERNOULLI,
            use,
            natural,
            direct,
        )
        for buffer, sentinel in (
            (use_buffer, True),
            (natural_buffer, -7.25),
            (direct_buffer, -7.25),
        ):
            assert np.all(buffer[:pad] == sentinel) and np.all(buffer[-pad:] == sentinel)
        outputs[order] = (use.copy(), natural.copy(), direct.copy())
    for first, second in zip(outputs[1], outputs[2], strict=True):
        np.testing.assert_array_equal(first[:, 0], second[:, 0])
    assert np.all(outputs[1][0])


def test_public_evaluator_wires_direct_log_channel_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class RetentionReachedError(Exception):
        pass

    def reached(*args: object, **kwargs: object) -> None:
        del args, kwargs
        raise RetentionReachedError

    monkeypatch.setattr(nb_kernel, "_retain_log_channels", reached)
    # The array route's wiring: the compiled rows apply the same check in the kernel.
    monkeypatch.setattr(nb_kernel, "_compiled_rows", lambda *args, **kwargs: None)
    with pytest.raises(RetentionReachedError):
        evaluate_negative_binomial_rows(
            np.array([0]), np.ones(1), np.ones(1), np.ones(1), "prior", derivative_order=1
        )


def test_direct_log_channel_adversary_has_typed_representation_refusal() -> None:
    assert issubclass(
        NegativeBinomialDerivativeRepresentationError,
        NegativeBinomialNumericalDomainError,
    )
    with pytest.raises(NegativeBinomialDerivativeRepresentationError, match="log-link"):
        nb_kernel._retain_log_channels(
            np.zeros(1, dtype=np.int64),
            np.ones(1),
            np.ones(1),
            np.zeros((1, 2)),
            None,
            np.array([[0.0, 1.0]]),
            None,
            np.zeros((1, 2)),
            None,
        )


def test_book_shaped_counts_are_accepted() -> None:
    """No clock in this test: wall time is not a property of the code on a shared runner.
    The exact recurrence-cell cost model is asserted instead."""
    rng = np.random.default_rng(2)
    n = 2_000_000
    counts = rng.negative_binomial(0.8, 0.8 / (0.6 + 0.8), size=n).astype(np.float64)
    assert counts.sum() > 1_000_000  # the old ceiling refused this
    assert nb_kernel.recurrence_cells(counts) == int(counts.sum())
    assert nb_kernel.recurrence_cells(counts) <= nb_kernel._MAX_RECURRENCE_CELLS
    mean = np.full(n, 0.6)
    theta = np.full(n, 0.8)
    weights = np.ones(n)
    out = evaluate_negative_binomial_rows(counts, mean, theta, weights, "prior", derivative_order=2)
    assert np.all(np.isfinite(out.optimizing_log_likelihood))


def test_ceiling_message_names_the_budget_and_the_alternatives() -> None:
    counts = np.array([3.0e9])
    ones = np.ones(1)
    with pytest.raises(ValueError) as info:
        evaluate_negative_binomial_rows(counts, ones, ones, ones, "prior", derivative_order=0)
    text = str(info.value)
    assert "recurrence cells" in text and "frequency weights" in text and "offset" in text
    assert f"{nb_kernel._MAX_RECURRENCE_CELLS:.0e}" in text
    assert "1_000_000" not in text and "100_000" not in text


def test_a_single_large_count_is_no_longer_refused_below_the_budget() -> None:
    counts = np.array([250_000.0])
    ones = np.ones(1)
    out = evaluate_negative_binomial_rows(
        counts, ones * 10.0, ones, ones, "prior", derivative_order=2
    )
    assert np.isfinite(out.optimizing_log_likelihood[0])


def test_public_warmup_compiles_the_expected_information_kernel() -> None:
    """The negative binomial warmup unit compiles the NB2 Fisher kernel for the signature fits use.

    Full warmup dispatch and kernel coverage are checked in ``test_warmup_workers.py`` and
    ``test_import_compat.py``.
    """
    script = r"""
import numpy as np
from superglm import _warmup
from superglm.distributional.kernels import _negative_binomial_numba as compiled
from superglm.distributional.kernels.negative_binomial import (
    negative_binomial_expected_information,
)

kernel = compiled._size_information_rows
assert not kernel.nopython_signatures
_warmup._run(_warmup._units()["negative_binomial"])
signatures = tuple(kernel.nopython_signatures)
assert len(signatures) == 1, signatures
negative_binomial_expected_information(
    np.array([0.1, 2.0]), np.array([1.5, 30.0]), np.ones(2), "prior"
)
assert tuple(kernel.nopython_signatures) == signatures
"""
    completed = subprocess.run(
        [sys.executable, "-c", script], check=False, capture_output=True, text=True
    )
    assert completed.returncode == 0, completed.stderr


def test_a_quotient_cell_raises_no_divide_warning_from_the_discarded_log1p():
    """Count 1, mean 1 and size 2^-100 put log1p's argument at exactly -1.

    The quotient form is the one kept there; the discarded log1p(-1) = -inf
    must not surface as a divide-by-zero under warnings-as-errors.
    """
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with np.errstate(divide="raise"):
            evaluated = evaluate_negative_binomial_rows(
                np.array([1.0]), np.array([1.0]), np.array([2.0**-100]), np.ones(1), "prior"
            )
    assert np.all(np.isfinite(evaluated.optimizing_log_likelihood))
