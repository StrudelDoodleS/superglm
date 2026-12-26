"""Plumbing shared by the family adapters: immutability, digests, plan checks."""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from functools import partial
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._row_arrays import row_array
from superglm.distributional.weights import (
    ResolvedLikelihoodWeights,
    UnsupportedLikelihoodContractError,
)
from superglm.links import _own_deriv4_inverse, outside_eta_domain

FLOAT = np.float64


def immutable(values: NDArray) -> NDArray[np.float64]:
    """A read-only float64 copy whose buffer cannot be re-armed by a caller."""
    array = np.ascontiguousarray(values, dtype=FLOAT)
    return np.frombuffer(array.tobytes(order="C"), dtype=FLOAT).reshape(array.shape)


def readonly(values: NDArray) -> NDArray[np.float64]:
    result = np.array(values, dtype=FLOAT, copy=True)
    result.setflags(write=False)
    return result


def array_digest(domain: bytes, values: NDArray[np.float64]) -> str:
    digest = hashlib.sha256()
    digest.update(domain)
    digest.update(values.dtype.str.encode("ascii"))
    digest.update(repr(values.shape).encode("ascii"))
    digest.update(memoryview(values).cast("B"))
    return digest.hexdigest()


def response_row_count(y: NDArray) -> int:
    """Count axis zero of an already shape-validated, row-first response."""
    shape = np.shape(y)
    if len(shape) == 0 or shape[0] == 0:
        raise ValueError("y must be a non-empty row-first array")
    return shape[0]


def scalar_response_row_count(y: NDArray) -> int:
    """Validate that ``y`` is a non-empty 1-D vector and return its length.

    Used by scalar family plans that own their prepared response values and
    only need a 1-D shape check rather than the general row-first check in
    :func:`response_row_count`.
    """
    shape = np.shape(y)
    if len(shape) != 1 or shape[0] == 0:
        raise ValueError("y must be a non-empty row vector")
    return shape[0]


def validated_float_response(
    y: NDArray,
    *,
    message: str,
    lower: float | None = None,
    lower_inclusive: bool = True,
) -> NDArray[np.float64]:
    """A finite float64 response vector satisfying an optional lower bound.

    ``message`` is the family's own wording; every rejection raises it.
    """
    try:
        response = np.asarray(y, dtype=FLOAT)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(message) from exc
    if response.ndim != 1 or len(response) == 0 or not np.all(np.isfinite(response)):
        raise ValueError(message)
    if lower is not None:
        below = response < lower if lower_inclusive else response <= lower
        if np.any(below):
            raise ValueError(message)
    return response


def validated_response(
    y: NDArray,
    observation: Any = None,
    weights: Any = None,
    *,
    message: str,
    lower: float | None = None,
    lower_inclusive: bool = True,
) -> NDArray[np.float64]:
    """Return finite float64 responses for uncensored rows, naming the first bad input row on refusal.

    Censored rows (when ``observation`` carries bounds) are checked separately
    as finite limits. ``weights.input_positions`` maps reported row numbers
    back to the caller's input order.
    """
    exact = partial(
        validated_float_response, message=message, lower=lower, lower_inclusive=lower_inclusive
    )
    bounds = getattr(observation, "bounds", None)
    if bounds is None:
        try:
            return exact(y)
        except ValueError:
            pass  # Fall through so validated_observation_response reports the first bad row.
    return validated_observation_response(
        y,
        censored=None if bounds is None else bounds.side != 0,
        exact_validator=exact,
        input_positions=getattr(weights, "input_positions", None),
    )


def validated_observation_response(
    y: NDArray,
    *,
    censored: NDArray[np.bool_] | None,
    exact_validator: Callable[[NDArray], NDArray[np.float64]],
    input_positions: NDArray[np.integer] | None = None,
) -> NDArray[np.float64]:
    """Validate exact scalar realizations separately from finite censoring limits.

    ``censored`` is a boolean row mask (or ``None`` for all exact). The family
    receives the original exact values/dtype, before float conversion; its
    support and lossless-count checks remain authoritative. Censored values
    need only be finite real numbers here; the binder checks whether their
    observed windows intersect support. No density placeholder replaces them.
    Refusals use ``input_positions``, including after a permuted row take.
    """
    source = np.asarray(y, dtype=object if isinstance(y, list | tuple) else None)
    if source.ndim != 1 or len(source) == 0:
        raise ValueError("y must be a non-empty scalar response vector")
    n_rows = len(source)
    positions = np.arange(n_rows) if input_positions is None else np.asarray(input_positions)
    if positions.shape != (n_rows,) or positions.dtype.kind not in "iu":
        raise ValueError("input_positions must contain one integer per response row")
    mask = np.zeros(n_rows, dtype=bool) if censored is None else np.asarray(censored)
    if mask.shape != (n_rows,) or mask.dtype != np.bool_:
        raise ValueError("censored must be a boolean mask with one entry per response row")
    result = row_array(n_rows)

    def validate_subset(rows, validator):
        if len(rows) == 0:
            return
        whole = len(rows) == n_rows
        try:
            values = validator(source if whole else source[rows])
        except (ValueError, TypeError, OverflowError, FloatingPointError) as exc:
            # Only on failure: recover the first offending source position
            # without adding per-row work to successful validation.
            for row in rows:
                try:
                    validator(source[row : row + 1])
                except (ValueError, TypeError, OverflowError, FloatingPointError) as row_exc:
                    raise ValueError(f"{row_exc} (first at input row {positions[row]})") from exc
            raise ValueError(f"{exc} (input rows {positions[rows].tolist()})") from exc
        values = np.asarray(values, dtype=FLOAT)
        if values.shape != (len(rows),) or not np.all(np.isfinite(values)):
            raise ValueError("response validator must return one finite value per selected row")
        result[slice(None) if whole else rows] = values

    def validate_limits(limits):
        message = "censoring limits must be finite real numbers (not bool or complex)"
        if limits.dtype.kind not in "fiuO":
            raise ValueError(message)
        if limits.dtype.kind == "O" and any(
            isinstance(v, bool | np.bool_ | complex | np.complexfloating)
            or not isinstance(v, int | float | np.integer | np.floating)
            for v in limits
        ):
            raise ValueError(message)
        with np.errstate(over="raise", invalid="raise"):
            return validated_float_response(limits, message=message)

    if not np.any(mask):
        validate_subset(range(n_rows), exact_validator)
    else:
        validate_subset(np.flatnonzero(~mask), exact_validator)
        validate_subset(np.flatnonzero(mask), validate_limits)
    return result


def typed_plan[PlanT](
    plan: object,
    plan_type: type[PlanT],
    weights_length: int,
    *,
    family_name: str,
) -> PlanT:
    if not isinstance(plan, plan_type):
        raise UnsupportedLikelihoodContractError(
            f"{family_name} received a likelihood prepared for another family"
        )
    weights = getattr(plan, "weights", None)
    if not isinstance(weights, ResolvedLikelihoodWeights) or weights.values.shape != (
        weights_length,
    ):
        raise UnsupportedLikelihoodContractError(
            f"{family_name} likelihood rows do not match the fitted response"
        )
    return plan


def natural_curvature_direction(
    family,
    y: NDArray,
    eta: NDArray,
    eta_direction: NDArray,
    links,
    plan,
    hessian_direction,
) -> NDArray[np.float64]:
    """Packed predictor-curvature direction from a family's natural ``dH(v)``.

    ``hessian_direction(theta, v)`` returns the packed derivative of the
    family's weighted natural Hessian along the natural direction ``v``.
    Every inverse link must supply three derivatives.  A stacked
    ``eta_direction`` ``(m, n, K)`` reaches ``hessian_direction`` stacked too,
    so the state's links and natural derivatives are evaluated once for all
    ``m``; the result has the direction's shape with packed channels last.
    """

    def evaluate(theta, natural):
        evaluation = family.evaluate_natural(y, theta, plan, derivative_order=2)
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            return evaluation, hessian_direction(theta, natural)

    return curvature_direction_from_rows(
        y, eta, eta_direction, links, len(family.parameters), evaluate
    )


def curvature_direction_from_rows(y, eta, eta_direction, links, k_parameters, evaluate):
    """Compose the natural evaluation and Hessian direction produced together at one state."""
    from superglm.distributional.kernels._curvature_direction import (
        predictor_curvature_direction,
    )

    try:
        predictors = np.asarray(eta, dtype=FLOAT)
        direction = np.asarray(eta_direction, dtype=FLOAT)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("predictor state and direction must be finite arrays") from exc
    link_tuple = tuple(links)
    expected = (response_row_count(y), k_parameters)
    if (
        predictors.shape != expected
        or direction.ndim not in (2, 3)
        or direction.shape[-2:] != expected
        or len(link_tuple) != k_parameters
        or not np.all(np.isfinite(predictors))
        or not np.all(np.isfinite(direction))
    ):
        raise ValueError("predictor state and direction must be finite n-by-K arrays")
    derivatives = []
    for index, link in enumerate(link_tuple):
        third = getattr(link, "deriv3_inverse", None)
        if not callable(third):
            raise UnsupportedLikelihoodContractError(
                f"link {index} has no third inverse-link derivative"
            )
        column = predictors[:, index]
        outside = outside_eta_domain(link)
        if outside is not None and np.any(outside(column)):
            raise ValueError(f"linear predictor {index} left link domain")
        derivatives.append(
            tuple(
                np.asarray(values, dtype=FLOAT)
                for values in (
                    link.inverse(column),
                    link.deriv_inverse(column),
                    link.deriv2_inverse(column),
                    third(column),
                )
            )
        )
    theta, first, second, third_derivative = (
        np.column_stack([row[order] for row in derivatives]) for order in range(4)
    )
    natural = first * direction
    evaluation, hessian_direction = evaluate(theta, natural)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        result = predictor_curvature_direction(
            np.asarray(evaluation.score, dtype=FLOAT),
            np.asarray(evaluation.hessian_packed, dtype=FLOAT),
            np.asarray(hessian_direction, dtype=FLOAT),
            first,
            second,
            third_derivative,
            direction,
        )
    # A row the family flags invalid publishes zero curvature, so its
    # derivative is zero too.
    valid = np.asarray(evaluation.valid, dtype=np.bool_)
    result[..., ~valid, :] = 0.0
    if not np.all(np.isfinite(result)):
        raise ValueError("the predictor-curvature derivative is not representable at this state")
    return readonly(result)


def second_direction_arrays(
    y: NDArray,
    eta: NDArray,
    direction_a: NDArray,
    direction_b: NDArray,
    k_parameters: int,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Validated ``(eta, a, b)`` for a second curvature direction; ``a`` and ``b`` stacked.

    ``a`` and ``b`` are ``(n, K)`` or ``(m, n, K)``, a pair the same on every
    row also ``(m, 1, K)``; both are returned stacked, ``(m, n, K)`` or
    ``(m, 1, K)`` (``m = 1`` for a single pair).
    """
    try:
        predictors = np.asarray(eta, dtype=FLOAT)
        first = np.asarray(direction_a, dtype=FLOAT)
        second = np.asarray(direction_b, dtype=FLOAT)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("predictor state and directions must be finite arrays") from exc
    expected = (response_row_count(y), k_parameters)
    if (
        predictors.shape != expected
        or first.shape != second.shape
        or first.shape[-1] != k_parameters
        or first.ndim not in (2, 3)
        or first.shape[-2] not in ((expected[0],) if first.ndim == 2 else (expected[0], 1))
        or not np.all(np.isfinite(predictors))
        or not np.all(np.isfinite(first))
        or not np.all(np.isfinite(second))
    ):
        raise ValueError(
            "predictor state must be a finite n-by-K array and the directions finite "
            "n-by-K or m-by-n-by-K arrays of one shape"
        )
    if first.ndim == 2:
        first, second = first[None], second[None]
    return predictors, first, second


def link_derivative_columns(
    predictors: NDArray[np.float64], links, order: int
) -> tuple[NDArray[np.float64], ...]:
    """``(theta, g', ..., g^(order))`` column-stacked from each link, each ``(n, K)``.

    A link without the derivative a family needs is refused with
    ``UnsupportedLikelihoodContractError``, so the caller differences instead;
    so is an inherited ``deriv4_inverse`` below an overridden ``inverse`` or
    lower derivative (``links._own_deriv4_inverse``).
    """
    names = ("deriv_inverse", "deriv2_inverse", "deriv3_inverse", "deriv4_inverse")
    columns = []
    for index, link in enumerate(links):
        methods = [link.inverse]
        for name in names[:order]:
            method = (
                _own_deriv4_inverse(link) if name == "deriv4_inverse" else getattr(link, name, None)
            )
            if not callable(method):
                raise UnsupportedLikelihoodContractError(f"link {index} has no {name}")
            methods.append(method)
        column = predictors[:, index]
        outside = outside_eta_domain(link)
        if outside is not None and np.any(outside(column)):
            raise ValueError(f"linear predictor {index} left link domain")
        columns.append(tuple(np.asarray(method(column), dtype=FLOAT) for method in methods))
    return tuple(np.column_stack([row[k] for row in columns]) for k in range(order + 1))


def contract_second_direction(
    fourth: NDArray[np.float64], first: NDArray[np.float64], second: NDArray[np.float64]
) -> NDArray[np.float64]:
    """Packed second curvature direction ``-sum_kl l_ijkl a_k b_l`` from predictor fourth derivatives."""
    from superglm.distributional.kernels._curvature_direction import curvature_second_direction

    return curvature_second_direction(fourth, first, second)


def composed_second_direction(
    outer: dict[int, NDArray[np.float64]],
    inner,
    first: NDArray[np.float64],
    second: NDArray[np.float64],
) -> NDArray[np.float64]:
    """The second curvature direction of ``L(phi(eta))`` from ``L``'s derivatives and ``phi``'s.

    ``outer`` holds ``L``'s packed derivatives of orders one to four and
    ``inner`` the map's structural nonzeros (``compose_derivatives``).
    """
    from superglm.distributional.kernels._curvature_direction import (
        compose_derivatives,
        curvature_second_direction,
    )

    fourth = compose_derivatives(outer, inner, 4, first.shape[-1])
    return curvature_second_direction(fourth, first, second)


def link_inner_derivatives(*derivatives: NDArray[np.float64]):
    """``inner`` for the separable links from their derivatives, each ``(n, K)``."""
    from superglm.distributional.kernels._curvature_direction import separable_inner_derivatives

    return separable_inner_derivatives(*derivatives)


def natural_third_from_direction(hessian_direction, n_rows: int, k_parameters: int):
    """Packed natural third derivatives from ``dH(v, rows)`` on the stacked natural axes, per row block."""
    from superglm.distributional.kernels._curvature_direction import (
        third_from_hessian_direction,
    )

    return third_from_hessian_direction(hessian_direction, n_rows, k_parameters)


def natural_curvature_second_direction(
    family,
    y: NDArray,
    eta: NDArray,
    direction_a: NDArray,
    direction_b: NDArray,
    links,
    plan,
    natural_derivatives,
) -> NDArray[np.float64]:
    """Packed second direction of predictor curvature from a family's natural derivatives.

    ``natural_derivatives(theta, natural_a, natural_b)`` returns the packed
    ``(third, fourth)`` derivatives of the family's weighted natural
    log-likelihood; ``natural_a = g' a`` and ``natural_b = g' b`` (stacked
    ``(m, n, K)``) let a family refuse rows the path cannot cross.  Every
    inverse link must supply four derivatives.  Rows the family flags invalid
    publish zero curvature, so their derivatives are zero; the result has the
    directions' leading shape.
    """

    def evaluate(theta, natural_a, natural_b):
        evaluation = family.evaluate_natural(y, theta, plan, derivative_order=2)
        return evaluation, *natural_derivatives(theta, natural_a, natural_b)

    return curvature_second_direction_from_rows(
        y, eta, direction_a, direction_b, links, len(family.parameters), evaluate
    )


def curvature_second_direction_from_rows(
    y, eta, direction_a, direction_b, links, k_parameters, evaluate
):
    """Compose natural derivatives through fourth order produced together at one state."""
    from superglm.distributional.kernels._curvature_direction import (
        predictor_curvature_second_direction,
    )

    link_tuple = tuple(links)
    if len(link_tuple) != k_parameters:
        raise ValueError("one link per natural parameter is required")
    single = np.ndim(direction_a) == 2
    predictors, first, second = second_direction_arrays(
        y, eta, direction_a, direction_b, k_parameters
    )
    theta, *derivatives = link_derivative_columns(predictors, link_tuple, 4)
    evaluation, third, fourth = evaluate(theta, derivatives[0] * first, derivatives[0] * second)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        result = predictor_curvature_second_direction(
            (
                np.asarray(evaluation.score, dtype=FLOAT),
                np.asarray(evaluation.hessian_packed, dtype=FLOAT),
                np.asarray(third, dtype=FLOAT),
                np.asarray(fourth, dtype=FLOAT),
            ),
            tuple(derivatives),
            first,
            second,
        )
    valid = np.asarray(evaluation.valid, dtype=np.bool_)
    result[:, ~valid] = 0.0
    if not np.all(np.isfinite(result)):
        raise ValueError(
            "the predictor-curvature second derivative is not representable at this state"
        )
    return readonly(result[0] if single else result)


__all__ = [
    "FLOAT",
    "array_digest",
    "composed_second_direction",
    "contract_second_direction",
    "curvature_direction_from_rows",
    "curvature_second_direction_from_rows",
    "immutable",
    "link_inner_derivatives",
    "link_derivative_columns",
    "natural_curvature_direction",
    "natural_curvature_second_direction",
    "natural_third_from_direction",
    "readonly",
    "response_row_count",
    "second_direction_arrays",
    "typed_plan",
    "validated_float_response",
]
