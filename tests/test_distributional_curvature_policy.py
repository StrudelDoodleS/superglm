from __future__ import annotations

import json

import numpy as np
import pytest

from superglm.distributional.solver.curvature import (
    CurvaturePolicyError,
    CurvaturePolicyState,
    RepeatedCurvatureIndefinitenessError,
    resolve_curvature,
)
from superglm.distributional.telemetry import CurvatureTelemetry

from ._telemetry import assert_no_fallback


@pytest.mark.parametrize("source", ["observed", "fisher", "hybrid"])
def test_each_curvature_request_accepts_a_valid_family_supplied_matrix(source: str) -> None:
    decision = resolve_curvature(
        source,  # ty: ignore[invalid-argument-type]
        np.array([[3.0, 0.2], [0.2, 1.5]]),
    )

    assert decision.retry_required is False
    assert decision.matrix is not None
    assert decision.decomposition is not None
    assert decision.telemetry.requested_source == source
    assert decision.telemetry.actual_source == source
    assert decision.telemetry.reason is None
    assert decision.telemetry.rank == 2
    assert decision.telemetry.fallback_count == 0
    assert_no_fallback(decision.telemetry)


def test_curvature_is_symmetrized_before_diagnostics_and_publication() -> None:
    decision = resolve_curvature("observed", np.array([[2.0, 1.4], [0.6, 2.0]]))

    assert decision.matrix is not None
    np.testing.assert_allclose(decision.matrix, np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert not decision.matrix.flags.writeable
    assert decision.telemetry.minimum_eigenvalue == pytest.approx(1.0)


@pytest.mark.parametrize(
    "matrix",
    [
        np.array([[1.0, np.nan], [0.0, 1.0]]),
        np.array([[1.0, np.inf], [0.0, 1.0]]),
    ],
)
def test_nonfinite_curvature_is_a_hard_failure(matrix: np.ndarray) -> None:
    with pytest.raises(CurvaturePolicyError, match="non-finite"):
        resolve_curvature("observed", matrix)


def test_rank_tolerance_accepts_negligible_negative_eigenvalue_without_clipping() -> None:
    curvature = np.diag([-1.0e-15, 2.0])

    decision = resolve_curvature("observed", curvature)

    assert decision.retry_required is False
    assert decision.telemetry.actual_source == "observed"
    assert decision.telemetry.minimum_eigenvalue == pytest.approx(-1.0e-15)
    assert decision.telemetry.rank == 1
    np.testing.assert_array_equal(decision.matrix, curvature)


def test_material_observed_indefiniteness_requires_one_retry_before_fallback() -> None:
    observed = np.array([[1.0, 2.0], [2.0, 1.0]])
    fisher = np.diag([2.0, 8.0])

    first = resolve_curvature("observed", observed, fisher_matrix=fisher)

    assert first.retry_required is True
    assert first.matrix is None
    assert first.state == CurvaturePolicyState(retry_attempted=True, fallback_count=0)
    assert first.telemetry.actual_source == "observed"
    assert first.telemetry.reason == "material_indefiniteness_retry_required"
    assert first.telemetry.minimum_eigenvalue == pytest.approx(-1.0)

    second = resolve_curvature(
        "observed",
        observed,
        fisher_matrix=fisher,
        state=first.state,
    )

    assert second.retry_required is False
    np.testing.assert_array_equal(second.matrix, fisher)
    assert second.telemetry.actual_source == "fisher"
    assert second.telemetry.reason == "material_indefiniteness_after_retry"
    assert second.telemetry.minimum_eigenvalue == pytest.approx(-1.0)
    assert second.telemetry.rank == 2
    # Shared rank policy equilibrates the diagonal scale before conditioning.
    assert second.telemetry.condition_estimate == pytest.approx(1.0)
    assert second.telemetry.fallback_count == 1
    assert second.state == CurvaturePolicyState(retry_attempted=False, fallback_count=1)
    with pytest.raises(RuntimeError, match="fallback"):
        assert_no_fallback(second.telemetry)


def test_tighter_retry_can_accept_observed_curvature_without_fallback() -> None:
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
    first = resolve_curvature("observed", indefinite)

    second = resolve_curvature(
        "observed",
        np.array([[2.0, 0.1], [0.1, 1.0]]),
        state=first.state,
    )

    assert second.retry_required is False
    assert second.telemetry.actual_source == "observed"
    assert second.telemetry.reason == "accepted_after_retry"
    assert second.telemetry.fallback_count == 0
    assert_no_fallback(second.telemetry)


@pytest.mark.parametrize("source", ["observed", "hybrid"])
def test_second_non_fisher_material_failure_has_a_narrow_cause(source: str) -> None:
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
    state = CurvaturePolicyState(retry_attempted=True)

    with pytest.raises(
        RepeatedCurvatureIndefinitenessError,
        match="Fisher.*required",
    ) as caught:
        resolve_curvature(source, indefinite, state=state)  # ty: ignore[invalid-argument-type]

    assert type(caught.value) is RepeatedCurvatureIndefinitenessError


def test_second_material_failure_requires_valid_fisher_curvature() -> None:
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
    state = CurvaturePolicyState(retry_attempted=True)

    with pytest.raises(CurvaturePolicyError, match="Fisher.*materially indefinite"):
        resolve_curvature(
            "observed",
            indefinite,
            state=state,
            fisher_matrix=np.array([[1.0, 3.0], [3.0, 1.0]]),
        )


def test_material_fisher_request_is_a_hard_failure_without_retry() -> None:
    with pytest.raises(CurvaturePolicyError, match="Fisher.*materially indefinite"):
        resolve_curvature("fisher", np.array([[1.0, 3.0], [3.0, 1.0]]))


def test_fallback_count_is_cumulative_across_policy_state() -> None:
    state = CurvaturePolicyState(retry_attempted=True, fallback_count=2)
    decision = resolve_curvature(
        "hybrid",
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        fisher_matrix=np.eye(2),
        state=state,
    )

    assert decision.telemetry.requested_source == "hybrid"
    assert decision.telemetry.actual_source == "fisher"
    assert decision.telemetry.fallback_count == 3
    assert decision.state.fallback_count == 3


def test_telemetry_serializes_exact_required_benchmark_fields() -> None:
    telemetry = CurvatureTelemetry(
        requested_source="observed",
        actual_source="fisher",
        reason="material_indefiniteness_after_retry",
        minimum_eigenvalue=-0.012,
        rank=17,
        condition_estimate=2.1e8,
        fallback_count=1,
    )

    record = telemetry.to_dict()
    assert record == {
        "requested_source": "observed",
        "actual_source": "fisher",
        "reason": "material_indefiniteness_after_retry",
        "minimum_eigenvalue": -0.012,
        "rank": 17,
        "condition_estimate": 2.1e8,
        "fallback_count": 1,
    }
    assert json.loads(json.dumps(record)) == record


@pytest.mark.parametrize("matrix_kind", ["data", "penalized"])
def test_curvature_scope_survives_retry_and_fisher_fallback(matrix_kind) -> None:
    matrix = np.array([[1.0, 2.0], [2.0, 1.0]])
    first = resolve_curvature("observed", matrix, matrix_kind=matrix_kind)
    second = resolve_curvature(
        "observed",
        matrix,
        fisher_matrix=np.eye(2),
        state=first.state,
        matrix_kind=matrix_kind,
    )
    assert first.retry_required
    assert second.telemetry.actual_source == "fisher"
    for decision in (first, second):
        assert decision.telemetry.matrix_kind == matrix_kind
        assert decision.telemetry.to_dict()["matrix_kind"] == matrix_kind


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum_eigenvalue": np.nan},
        {"condition_estimate": np.inf},
        {"condition_estimate": -1.0},
        {"rank": -1},
        {"fallback_count": -1},
    ],
)
def test_telemetry_rejects_nonserializable_or_invalid_diagnostics(kwargs: dict) -> None:
    values = {
        "requested_source": "observed",
        "actual_source": "observed",
        "reason": None,
        "minimum_eigenvalue": 0.1,
        "rank": 2,
        "condition_estimate": 3.0,
        "fallback_count": 0,
    }
    values.update(kwargs)
    with pytest.raises((TypeError, ValueError)):
        CurvatureTelemetry(**values)  # type: ignore[arg-type]


def test_curvature_policy_rejects_bad_source_and_shape() -> None:
    with pytest.raises(ValueError, match="curvature source"):
        resolve_curvature("automatic", np.eye(2))  # ty: ignore[invalid-argument-type]
    with pytest.raises(CurvaturePolicyError, match="square"):
        resolve_curvature("observed", np.ones((2, 3)))


def test_repeated_indefiniteness_without_fisher_accepts_the_nearest_semidefinite_matrix() -> None:
    """Kills the refusal: after the retry the caller's projected curvature is accepted."""
    indefinite = np.array([[1.0, 2.0], [2.0, 1.0]])
    projected = np.array([[1.5, 1.5], [1.5, 1.5]])
    calls = []

    def fallback() -> np.ndarray:
        calls.append(None)
        return projected

    first = resolve_curvature("observed", indefinite, semidefinite_fallback=fallback)
    assert first.retry_required and not calls
    second = resolve_curvature(
        "observed",
        indefinite,
        semidefinite_fallback=fallback,
        state=first.state,
        matrix_kind="penalized",
    )

    assert len(calls) == 1
    np.testing.assert_array_equal(second.matrix, projected)
    assert second.telemetry.requested_source == "observed"
    assert second.telemetry.actual_source == "nearest_semidefinite"
    assert second.telemetry.reason == "material_indefiniteness_after_retry"
    assert second.telemetry.minimum_eigenvalue == pytest.approx(-1.0)
    assert second.telemetry.rank == 1
    assert second.telemetry.fallback_count == 1
    assert second.telemetry.to_dict()["actual_source"] == "nearest_semidefinite"
    with pytest.raises(RuntimeError, match="fallback"):
        assert_no_fallback(second.telemetry)


def test_semidefinite_fallback_is_not_built_when_fisher_is_usable() -> None:
    state = CurvaturePolicyState(retry_attempted=True)

    def fallback() -> np.ndarray:
        raise AssertionError("Fisher was usable; the projection must not be built")

    decision = resolve_curvature(
        "observed",
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        fisher_matrix=np.eye(2),
        semidefinite_fallback=fallback,
        state=state,
    )
    assert decision.telemetry.actual_source == "fisher"


def test_materially_indefinite_fisher_falls_through_to_the_semidefinite_matrix() -> None:
    decision = resolve_curvature(
        "observed",
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        fisher_matrix=np.array([[1.0, 3.0], [3.0, 1.0]]),
        semidefinite_fallback=lambda: np.eye(2),
        state=CurvaturePolicyState(retry_attempted=True),
    )
    assert decision.telemetry.actual_source == "nearest_semidefinite"
    np.testing.assert_array_equal(decision.matrix, np.eye(2))


def test_a_nearest_matrix_that_rounding_made_indefinite_is_kept() -> None:
    """Pin that a rounding-indefinite nearest-semidefinite matrix is kept without error.

    Without this, rounding on a sum of semidefinite rows raises ``CurvaturePolicyError``.
    """
    rounded = np.array([[1.0, 1.0], [1.0, 1.0 - 1e-9]])
    decision = resolve_curvature(
        "observed",
        np.array([[1.0, 2.0], [2.0, 1.0]]),
        semidefinite_fallback=lambda: rounded,
        state=CurvaturePolicyState(retry_attempted=True),
    )
    assert decision.telemetry.actual_source == "nearest_semidefinite"
    assert decision.telemetry.rank == 1
    np.testing.assert_array_equal(decision.matrix, rounded)


def test_row_projection_keeps_semidefinite_rows_and_clips_the_rest() -> None:
    """Higham's Frobenius projection per row: exact rows untouched, negative spectrum dropped."""
    from superglm.distributional.solver.derivatives import nearest_semidefinite_curvature

    packed = np.array(
        [
            [2.0, 0.5, 1.0],  # positive definite
            [1.0, 1.0, 1.0],  # singular, semidefinite
            [1.0, 2.0, 1.0],  # eigenvalues 3 and -1
            [-1.0, 0.0, -2.0],  # negative definite
        ]
    )
    projected = nearest_semidefinite_curvature(packed)
    np.testing.assert_array_equal(projected[:2], packed[:2])
    # [[1, 2], [2, 1]] keeps only its eigenvalue 3 on (1, 1)/sqrt(2).
    np.testing.assert_allclose(
        projected[2], [1.5, 1.5, 1.5], rtol=0.0, atol=8 * np.finfo(float).eps
    )
    np.testing.assert_array_equal(projected[3], [0.0, 0.0, 0.0])
    blocks = np.array([[[row[0], row[1]], [row[1], row[2]]] for row in projected])
    assert np.all(np.linalg.eigvalsh(blocks) >= -8 * np.finfo(float).eps)

    three = np.array([[1.0, 0.0, 0.0, -1.0, 0.0, 2.0]])  # diag(1, -1, 2)
    np.testing.assert_allclose(
        nearest_semidefinite_curvature(three), [[1.0, 0.0, 0.0, 0.0, 0.0, 2.0]], atol=1e-15
    )


def test_zero_diagonal_with_coupling_is_indefinite_not_a_policy_crash() -> None:
    """A zero diagonal entry beside a nonzero off-diagonal one makes the matrix indefinite.

    The rank decomposition refuses such a matrix outright ("nonzero offdiagonal
    entry on a zero diagonal"); the policy used to turn that refusal into a
    CurvaturePolicyError that ended the fit. It is ordinary indefiniteness: a
    semidefinite matrix with a zero diagonal entry has that whole row zero.
    """
    observed = np.array([[1.0, 0.5], [0.5, 0.0]])

    first = resolve_curvature("observed", observed, fisher_matrix=np.eye(2))
    assert first.retry_required is True
    assert first.telemetry.reason == "material_indefiniteness_retry_required"

    second = resolve_curvature("observed", observed, fisher_matrix=np.eye(2), state=first.state)
    assert second.telemetry.actual_source == "fisher"
    np.testing.assert_array_equal(second.matrix, np.eye(2))


def test_curvature_does_not_classify_plain_value_error_by_message_text(monkeypatch) -> None:
    """Only typed ``_IndefiniteGramError`` triggers the indefinite fallback; plain ``ValueError``
    whose text happens to mention 'materially' or 'zero diagonal' raises ``CurvaturePolicyError``."""
    import superglm.distributional.solver.curvature as curvature_mod

    def fake_decompose(*_args, **_kwargs):
        raise ValueError("synthetic bug mentioning materially and zero diagonal")

    monkeypatch.setattr(curvature_mod, "_decompose_gram", fake_decompose)
    with pytest.raises(CurvaturePolicyError, match="curvature rank analysis failed"):
        resolve_curvature("observed", np.eye(2))
