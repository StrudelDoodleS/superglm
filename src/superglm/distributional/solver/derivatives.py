"""Chain-rule transformation from natural to predictor derivatives.

Families apply observation weights exactly once in
``NaturalLikelihoodEvaluation``.  This layer never receives weights and
therefore cannot apply them again.  It forms the complete signed predictor
Hessian first, then negates exactly once to publish negative curvature.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np
import numpy.random
from numba import njit
from numpy.typing import NDArray

from superglm._parallel import pooled_row_blocks
from superglm._row_arrays import row_array, row_blocks
from superglm.distributional.family import (
    DistributionalFamily,
    FamilyLikelihoodPlan,
    NaturalLikelihoodEvaluation,
    expected_information_provider,
    family_label,
    plan_observation,
)
from superglm.distributional.kernels._common import _NumericalEvaluationError
from superglm.distributional.solver.packing import (
    LEAST_PIVOT,
    congruent,
    packed_pairs,
    row_cholesky,
)
from superglm.links import Link, LogLink

# The chain rule's row block; rows that fill four blocks or less stay on the calling thread,
# which reads them in about a millisecond.
_CHAIN_BLOCK_ROWS = 2**14


def _readonly_float_array(value: NDArray, *, name: str) -> NDArray[np.float64]:
    array = np.array(value, dtype=np.float64, copy=True)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain only finite values")
    array.setflags(write=False)
    return array


@dataclass(frozen=True)
class PredictorLikelihoodEvaluation:
    """Weighted likelihood state expressed in predictor coordinates."""

    optimizing_log_likelihood: NDArray[np.float64]
    parameter_independent_carrier: NDArray[np.float64]
    score_eta: NDArray[np.float64]
    hessian_eta_packed: NDArray[np.float64]
    curvature_packed: NDArray[np.float64]
    valid: NDArray[np.bool_] | None = None

    def __post_init__(self) -> None:
        optimizing = _readonly_float_array(
            self.optimizing_log_likelihood,
            name="optimizing_log_likelihood",
        )
        carrier = _readonly_float_array(
            self.parameter_independent_carrier,
            name="parameter_independent_carrier",
        )
        score = _readonly_float_array(self.score_eta, name="score_eta")
        hessian = _readonly_float_array(self.hessian_eta_packed, name="hessian_eta_packed")
        curvature = _readonly_float_array(self.curvature_packed, name="curvature_packed")
        if optimizing.ndim != 1 or carrier.ndim != 1 or score.ndim != 2:
            raise ValueError("predictor likelihood arrays have invalid dimensions")
        n_observations, k_parameters = score.shape
        n_channels = k_parameters * (k_parameters + 1) // 2
        if (
            len(optimizing) != n_observations
            or len(carrier) != n_observations
            or hessian.shape != (n_observations, n_channels)
            or curvature.shape != (n_observations, n_channels)
        ):
            raise ValueError("predictor likelihood arrays have inconsistent shapes")
        if not np.array_equal(curvature, -hessian):
            raise ValueError("curvature_packed must negate hessian_eta_packed exactly once")

        valid = self.valid
        if valid is not None:
            valid = np.array(valid, dtype=np.bool_, copy=True)
            if valid.shape != (n_observations,):
                raise ValueError("valid must have shape (n_observations,)")
            valid.setflags(write=False)

        object.__setattr__(self, "optimizing_log_likelihood", optimizing)
        object.__setattr__(self, "parameter_independent_carrier", carrier)
        object.__setattr__(self, "score_eta", score)
        object.__setattr__(self, "hessian_eta_packed", hessian)
        object.__setattr__(self, "curvature_packed", curvature)
        object.__setattr__(self, "valid", valid)

    @classmethod
    def _formed(
        cls,
        evaluation: NaturalLikelihoodEvaluation,
        score_eta: NDArray[np.float64],
        hessian_eta_packed: NDArray[np.float64],
        curvature_packed: NDArray[np.float64],
    ) -> PredictorLikelihoodEvaluation:
        """Publish arrays the chain rule owns and has already checked, without a copy."""
        result = object.__new__(cls)
        fields = (
            ("optimizing_log_likelihood", evaluation.optimizing_log_likelihood),
            ("parameter_independent_carrier", evaluation.parameter_independent_carrier),
            ("score_eta", score_eta),
            ("hessian_eta_packed", hessian_eta_packed),
            ("curvature_packed", curvature_packed),
            ("valid", evaluation.valid),
        )
        for name, value in fields:
            if value is not None:
                value.setflags(write=False)
            object.__setattr__(result, name, value)
        return result

    @property
    def reported_log_likelihood(self) -> NDArray[np.float64]:
        """Normalized row likelihood, including its fixed carrier."""

        return _readonly_float_array(
            self.optimizing_log_likelihood + self.parameter_independent_carrier,
            name="reported_log_likelihood",
        )


def _inverse_link_derivatives(
    link: Link,
    eta: NDArray[np.float64],
    *,
    parameter_index: int,
    theta: NDArray[np.float64] | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    if not isinstance(link, Link):
        raise TypeError(f"link {parameter_index} does not implement Link")
    second_derivative = getattr(link, "deriv2_inverse", None)
    if not callable(second_derivative):
        raise NotImplementedError(
            f"link {parameter_index} must implement deriv2_inverse for observed derivatives"
        )
    if theta is not None and type(link) is LogLink and not vars(link):
        first = second = theta  # exp(eta), unless a subclass or the instance overrides a method
    else:
        first = np.asarray(link.deriv_inverse(eta), dtype=np.float64)
        second = np.asarray(second_derivative(eta), dtype=np.float64)
    expected = eta.shape
    if first.shape != expected:
        raise ValueError(
            f"link {parameter_index} deriv_inverse returned shape {first.shape}; expected {expected}"
        )
    if second.shape != expected:
        raise ValueError(
            f"link {parameter_index} deriv2_inverse returned shape {second.shape}; expected {expected}"
        )
    if not np.all(np.isfinite(first)):
        raise ValueError(f"finite values required from link {parameter_index} deriv_inverse")
    if not np.all(np.isfinite(second)):
        raise ValueError(f"finite values required from link {parameter_index} deriv2_inverse")
    return first, second


def _scaled_triple_product(
    left: NDArray[np.float64],
    middle: NDArray[np.float64],
    right: NDArray[np.float64],
) -> NDArray[np.float64]:
    """Multiply finite row vectors without losing range in an intermediate.

    Normal mantissa products incur at most the usual two-multiply relative
    error. Exact rounding at the exponent boundaries preserves subnormals and
    distinguishes final overflow without assuming a wider floating dtype.
    """
    tiny = np.finfo(np.float64).tiny
    upper_boundary = np.finfo(np.float64).max / 2.0
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        intermediate = left * middle
        result = intermediate * right
    nonzero = (left != 0.0) & (middle != 0.0) & (right != 0.0)
    result[~nonzero] = 0.0
    exceptional = nonzero & (
        ~np.isfinite(intermediate)
        | (np.abs(intermediate) < tiny)
        | ~np.isfinite(result)
        | (np.abs(result) < tiny)
        | (np.abs(result) >= upper_boundary)
    )
    if not np.any(exceptional):
        return result

    left_values = left[exceptional]
    middle_values = middle[exceptional]
    right_values = right[exceptional]
    left_mantissa, left_exponent = np.frexp(left_values)
    middle_mantissa, middle_exponent = np.frexp(middle_values)
    right_mantissa, right_exponent = np.frexp(right_values)
    mantissa = left_mantissa * middle_mantissa * right_mantissa
    exponent = left_exponent + middle_exponent + right_exponent
    with np.errstate(over="ignore", under="ignore"):
        scaled = np.ldexp(mantissa, exponent)
    boundary = ~np.isfinite(scaled) | (np.abs(scaled) < tiny) | (np.abs(scaled) >= upper_boundary)
    for index in np.flatnonzero(boundary):
        exact = (
            Fraction.from_float(float(left_values[index]))
            * Fraction.from_float(float(middle_values[index]))
            * Fraction.from_float(float(right_values[index]))
        )
        try:
            scaled[index] = float(exact)
        except OverflowError as exc:
            raise _NumericalEvaluationError(
                "inverse-link derivative product has no finite floating-point result"
            ) from exc
    result[exceptional] = scaled
    return result


@njit(cache=True, nogil=True)
def _chain_rule_rows(
    score, hessian, first, second, left, right, tiny, upper, score_eta, hessian_eta, curvature
):  # pragma: no cover - compiled
    """The chain rule's rows; ``False`` at the first product :func:`_scaled_triple_product` rescales.

    Each channel multiplies and adds in the order ``transform_natural_derivatives``
    writes, so a row this finishes holds the same bits as that route's.
    """
    for i in range(hessian.shape[0]):
        for q in range(score.shape[1]):
            value = score[i, q] * first[i, q]
            if not np.isfinite(value):
                return False
            score_eta[i, q] = value
        for c in range(hessian.shape[1]):
            x = hessian[i, c]
            y = first[i, left[c]]
            z = first[i, right[c]]
            partial = x * y
            value = partial * z
            if x != 0.0 and y != 0.0 and z != 0.0:
                if not (tiny <= abs(partial) <= upper * 2.0 and tiny <= abs(value) < upper):
                    return False
            else:
                value = 0.0
            if left[c] == right[c]:
                value = value + score[i, left[c]] * second[i, left[c]]
                if not np.isfinite(value):
                    return False
            hessian_eta[i, c] = value
            curvature[i, c] = -value
    return True


_POOLED_ROW_KERNELS = (_chain_rule_rows,)


def _warmup_chain_rule() -> None:
    """Compile the chain rule's rows for the operands a fit passes: empty, read-only family arrays."""
    frozen = np.zeros((0, 0), dtype=np.float64)
    frozen.setflags(write=False)
    rows = np.zeros((0, 0), dtype=np.float64)
    pairs = np.zeros(0, dtype=np.int64)
    _chain_rule_rows(frozen, frozen, rows, rows, pairs, pairs, 1.0, 1.0, rows, rows, rows)


def transform_natural_derivatives(
    evaluation: NaturalLikelihoodEvaluation,
    eta: NDArray,
    links: Sequence[Link],
    *,
    theta: NDArray | None = None,
) -> PredictorLikelihoodEvaluation:
    """Apply inverse-link chain rules to one weighted family evaluation.

    ``theta`` is the parameters the links give at ``eta``, for a caller that holds them: a
    log link's are its derivatives too, so neither is evaluated again.
    """
    if not isinstance(evaluation, NaturalLikelihoodEvaluation):
        raise TypeError("evaluation must be a NaturalLikelihoodEvaluation")
    if evaluation.derivative_order != 2:
        raise ValueError("natural derivative transformation requires derivative order 2")
    assert evaluation.score is not None
    assert evaluation.hessian_packed is not None
    eta_array = np.asarray(eta, dtype=np.float64)
    if eta_array.shape != evaluation.score.shape:
        raise ValueError(
            f"eta shape {eta_array.shape} does not match natural score shape {evaluation.score.shape}"
        )
    if not np.all(np.isfinite(eta_array)):
        raise ValueError("eta must contain only finite values")
    theta_array = None if theta is None else np.asarray(theta, dtype=np.float64)
    if theta_array is not None and theta_array.shape != eta_array.shape:
        raise ValueError(f"theta shape {theta_array.shape} does not match eta {eta_array.shape}")

    link_tuple = tuple(links)
    n_observations, k_parameters = eta_array.shape
    if len(link_tuple) != k_parameters:
        raise ValueError("one link per parameter is required")

    first = np.empty((n_observations, k_parameters), dtype=np.float64)
    second = np.empty_like(first)
    for parameter_index, link in enumerate(link_tuple):
        first[:, parameter_index], second[:, parameter_index] = _inverse_link_derivatives(
            link,
            eta_array[:, parameter_index],
            parameter_index=parameter_index,
            theta=None if theta_array is None else theta_array[:, parameter_index],
        )

    pairs = packed_pairs(k_parameters)
    natural_score = np.ascontiguousarray(evaluation.score)
    natural_hessian = np.ascontiguousarray(evaluation.hessian_packed)
    score_eta = np.empty_like(first)
    hessian_eta = np.empty_like(natural_hessian)
    curvature = np.empty_like(natural_hessian)
    finite = np.finfo(np.float64)
    channel_left = np.array([pair[0] for pair in pairs], dtype=np.int64)
    channel_right = np.array([pair[1] for pair in pairs], dtype=np.int64)

    def chain(start: int, stop: int) -> bool:
        return _chain_rule_rows(
            natural_score[start:stop],
            natural_hessian[start:stop],
            first[start:stop],
            second[start:stop],
            channel_left,
            channel_right,
            float(finite.tiny),
            float(finite.max) / 2.0,
            score_eta[start:stop],
            hessian_eta[start:stop],
            curvature[start:stop],
        )

    if n_observations <= 4 * _CHAIN_BLOCK_ROWS:
        served = chain(0, n_observations)
    else:
        served = all(
            pooled_row_blocks(chain, n_observations, _CHAIN_BLOCK_ROWS, kernels=(_chain_rule_rows,))
        )
    if served:
        return PredictorLikelihoodEvaluation._formed(evaluation, score_eta, hessian_eta, curvature)

    score_eta = evaluation.score * first
    for packed_index, (left, right) in enumerate(pairs):
        transformed = _scaled_triple_product(
            evaluation.hessian_packed[:, packed_index], first[:, left], first[:, right]
        )
        if left == right:
            transformed = transformed + evaluation.score[:, left] * second[:, left]
        hessian_eta[:, packed_index] = transformed

    return PredictorLikelihoodEvaluation(
        optimizing_log_likelihood=evaluation.optimizing_log_likelihood,
        parameter_independent_carrier=evaluation.parameter_independent_carrier,
        score_eta=score_eta,
        hessian_eta_packed=hessian_eta,
        curvature_packed=-hessian_eta,
        valid=evaluation.valid,
    )


def transform_natural_information(
    information_packed: NDArray,
    eta: NDArray,
    links: Sequence[Link],
) -> NDArray[np.float64]:
    """Map natural Fisher information to predictor coordinates.

    Expected scores vanish, so only products of first inverse-link
    derivatives enter this congruence transform; there is no observed-score
    diagonal chain term.
    """
    eta_array = np.asarray(eta, dtype=np.float64)
    if eta_array.ndim != 2 or not np.all(np.isfinite(eta_array)):
        raise ValueError("eta must be a finite two-dimensional array")
    n_observations, k_parameters = eta_array.shape
    link_tuple = tuple(links)
    if len(link_tuple) != k_parameters:
        raise ValueError("one link per parameter is required")
    information = np.asarray(information_packed, dtype=np.float64)
    expected_shape = (n_observations, k_parameters * (k_parameters + 1) // 2)
    if information.shape != expected_shape or not np.all(np.isfinite(information)):
        raise ValueError(f"information_packed must be finite with shape {expected_shape}")

    transformed = row_array(*expected_shape)
    for rows in row_blocks(n_observations):
        first = np.empty((rows.stop - rows.start, k_parameters), dtype=np.float64)
        for parameter_index, link in enumerate(link_tuple):
            if not isinstance(link, Link):
                raise TypeError(f"link {parameter_index} does not implement Link")
            derivative = np.asarray(
                link.deriv_inverse(eta_array[rows, parameter_index]),
                dtype=np.float64,
            )
            if derivative.shape != (len(first),) or not np.all(np.isfinite(derivative)):
                raise ValueError(
                    f"link {parameter_index} deriv_inverse must return a finite row vector"
                )
            first[:, parameter_index] = derivative
        for packed_index, (left, right) in enumerate(packed_pairs(k_parameters)):
            transformed[rows, packed_index] = _scaled_triple_product(
                information[rows, packed_index], first[:, left], first[:, right]
            )
    if not np.all(np.isfinite(transformed)):
        raise ValueError("predictor_information_packed must contain only finite values")
    transformed.setflags(write=False)
    return transformed


def nearest_semidefinite_curvature(curvature_packed: NDArray) -> NDArray[np.float64]:
    """Project each row's packed predictor curvature onto the semidefinite cone.

    Each row's ``K x K`` block is replaced by its nearest positive semidefinite
    matrix in the Frobenius norm, which keeps its eigenvectors and sets its
    negative eigenvalues to zero (Higham, *Linear Algebra Appl.* 103, 1988).
    Rows whose block has no negative eigenvalue are returned bit for bit.
    A Gram ``X'WX`` of semidefinite row blocks is semidefinite, so this is
    the per-observation form of the substitution Wood, Pya and Saefken (JASA
    111, 2016, section 3.3.1) make when observed curvature is not positive
    definite; it is used only as the terminal policy's last fallback.
    """
    curvature = np.asarray(curvature_packed, dtype=np.float64)
    k_parameters = int((np.sqrt(8 * curvature.shape[1] + 1) - 1) // 2)
    pairs = packed_pairs(k_parameters)
    blocks = np.empty((len(curvature), k_parameters, k_parameters), dtype=np.float64)
    for packed_index, (left, right) in enumerate(pairs):
        blocks[:, left, right] = curvature[:, packed_index]
        blocks[:, right, left] = curvature[:, packed_index]
    values = np.linalg.eigvalsh(blocks)
    rows = np.flatnonzero(values[:, 0] < 0.0)
    projected = np.array(curvature, dtype=np.float64, copy=True)
    if rows.size:
        row_values, row_vectors = np.linalg.eigh(blocks[rows])
        clipped = np.einsum(
            "rik,rk,rjk->rij", row_vectors, np.maximum(row_values, 0.0), row_vectors
        )
        for packed_index, (left, right) in enumerate(pairs):
            projected[rows, packed_index] = 0.5 * (
                clipped[:, left, right] + clipped[:, right, left]
            )
    projected.setflags(write=False)
    return projected


def _semidefinite_rows(
    curvature: NDArray[np.float64], size: NDArray[np.float64] | None = None
) -> NDArray[np.float64]:
    """NEON: ``nearest_semidefinite_curvature`` with every parameter measured in its ``size``, asked
    only of the rows that a Cholesky factor does not show to be positive: a factor is a tenth of the
    work of a row's eigenvalues."""
    found, at = np.array(curvature), np.flatnonzero(~row_cholesky(curvature)[2])
    unit = np.ones((len(at), found.shape[1]))
    if size is not None:
        left, right = np.array(packed_pairs(size.shape[1])).T
        unit = size[at][:, left] * size[at][:, right]
    found[at] = nearest_semidefinite_curvature(found[at] / unit) * unit
    return found


def _with_the_same_total(curvature: NDArray[np.float64]) -> NDArray[np.float64]:
    """NEON: Return each row's nearest non-negative matrix, moved so that the rows add up as before.

    Nearest where their sum is the identity, so that no linear change of the predictors decides
    anything: another unit of the response mixes a Tweedie's dispersion and power.
    """
    width = int((np.sqrt(8 * curvature.shape[1] + 1) - 1) // 2)
    (left, right), total = np.array(packed_pairs(width)).T, np.zeros((width, width))
    total[left, right] = total[right, left] = np.sum(curvature, axis=0)
    size = np.sqrt(np.diag(total), out=np.ones(len(total)), where=np.diag(total) > 0.0)
    values, axes = np.linalg.eigh(total / np.outer(size, size))
    values = np.sqrt(np.maximum(values, LEAST_PIVOT))
    found = _semidefinite_rows(congruent(curvature, (axes / values).T / size))
    total[left, right] = total[right, left] = np.sum(found, axis=0)
    more, turn = np.linalg.eigh(total)
    back = (size[:, None] * axes * values) @ (turn / np.sqrt(more)) @ turn.T
    return congruent(found, back)


def require_cluster_curvature(family: DistributionalFamily, plan: FamilyLikelihoodPlan) -> None:
    """NEON: Raise ``ValueError`` where ``cluster_curvature`` has nothing sound to give.

    A family needs expected information, on complete rows. ``TweedieLSS`` has none and is served by
    its observed curvature, rescaled: its noise factors came within 8% of the right ones.
    """
    name = family_label(family)
    if not plan_observation(plan).is_complete:
        raise ValueError(
            f"NEON: cluster= does not yet support truncated or censored rows in {name}: it needs "
            "the expected curvature of every row. Fit without cluster=."
        )
    if expected_information_provider(family, plan) is None and name != "TweedieLSS":
        raise ValueError(
            f"NEON: cluster= does not yet support {name}, which has no expected curvature. Fit "
            "without cluster=, or use a family that has one."
        )


def cluster_curvature(
    family: DistributionalFamily,
    plan: FamilyLikelihoodPlan,
    evaluation: PredictorLikelihoodEvaluation,
    theta: NDArray,
    eta: NDArray,
    links: Sequence[Link],
) -> NDArray[np.float64]:
    """NEON: Return each row's packed predictor curvature for ``cluster=``, never negative.

    Expected curvature; between the first parameter and those of the spread (``is_spread``) its mean
    with the observed one, in ``evaluation``: the average information of Gilmour, Thompson and
    Cullis (*Biometrics* 51, 1995). Leaving a cluster out of a constant log spread changes it by
    ``-log(1 - x) / 2``; a step with expected curvature gives ``x / 2``, with observed
    ``(x + x^2) / 2 + ...``, with their mean ``(x + x^2 / 2) / 2 + ...``, right to second order. Classes
    and shares (``layout.labelled``) are all alike and keep the expected one. A row that
    comes out negative takes its nearest non-negative matrix, every parameter measured in its own
    expected curvature so that units decide nothing. ``TweedieLSS`` takes the nearest matrix to its
    observed rows, each parameter scaled to keep its total. Raises as ``require_cluster_curvature``.
    """
    from superglm.distributional.layout import is_spread, labelled

    require_cluster_curvature(family, plan)
    pairs, provider = packed_pairs(len(links)), expected_information_provider(family, plan)
    left, right = np.array(pairs).T
    own = np.flatnonzero(left == right)
    if provider is None:
        return _with_the_same_total(evaluation.curvature_packed)
    natural = provider.expected_information_natural(theta, plan)
    expected = transform_natural_information(natural, eta, links)
    averaged = np.array([k == 0 or is_spread(each) for k, each in enumerate(family.parameters)])
    averaged &= not labelled(family)
    share = 0.5 * (averaged[left] & averaged[right])
    size = np.sqrt(expected[:, own])
    mixed = expected + share * (evaluation.curvature_packed - expected)
    return _semidefinite_rows(mixed, np.where(size > 0.0, size, 1.0))
