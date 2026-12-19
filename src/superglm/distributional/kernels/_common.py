"""Primitive helpers shared by the numerical kernels.

A sibling numerical module is the one package-internal dependency the
primitive-kernel rule permits; nothing here imports a distributional
contract.
"""

from __future__ import annotations

import operator
from collections.abc import Callable
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from superglm._parallel import on_pool_thread, pool_workers, pooled_row_blocks, section_threads

WeightSemantics = Literal["prior", "frequency", "case"]
DerivativeOrder = Literal[0, 1, 2]
FLOAT = np.float64

_DERIVATIVE_ORDER_MESSAGE = "derivative_order must be an integer from zero through two"
# Dekker's split of a float64 into two 26-bit halves.
_DEKKER_FACTOR = 2.0**27 + 1.0
# Below this many rows a batch runs as one serial block; above it, blocks of
# PARALLEL_BLOCK rows run on the worker pool.
PARALLEL_MIN_ROWS = 5_000
PARALLEL_BLOCK = 1024


class _NumericalEvaluationError(ValueError):
    """Valid primitive inputs have no representable numerical result."""


class UnrepresentableLawError(ValueError):
    """A family refuses its law at parameters each inside its own support.

    Together they leave the family's joint domain, so no law exists there; a value of the law
    (a quantile, distribution function, mean, variance, expected information or expected
    shortfall) lies past float64's range; or
    evaluating the law passes the family's work budget, as a series that needs more terms than
    the family allows does. Each family's refusal of any of these kinds is a subclass and keeps
    its own type and message; no other refusal is one.
    """


def readonly(
    values: object,
    *,
    dtype: np.dtype | type = FLOAT,
    shape: tuple[int, ...] | None = None,
) -> NDArray:
    """A C-ordered read-only copy, optionally checked against an expected shape."""
    result = np.array(values, dtype=dtype, copy=True, order="C")
    if shape is not None and result.shape != shape:
        raise ValueError(f"result array shape {result.shape} does not match {shape}")
    result.setflags(write=False)
    return result


def readonly_bool(values: object, *, shape: tuple[int, ...] | None = None) -> NDArray[np.bool_]:
    return readonly(values, dtype=np.bool_, shape=shape)


def validated_semantics(value: object) -> WeightSemantics:
    if value not in ("prior", "frequency", "case"):
        raise ValueError("semantics must be 'prior', 'frequency', or 'case'")
    return cast(WeightSemantics, value)


def float64_vector(values: object, name: str) -> NDArray[np.float64]:
    """The caller's non-empty finite one-dimensional float64 array, uncopied."""
    if (
        not isinstance(values, np.ndarray)
        or values.dtype != np.dtype(FLOAT)
        or values.ndim != 1
        or len(values) == 0
        or not np.all(np.isfinite(values))
    ):
        raise ValueError(f"{name} must be a non-empty finite one-dimensional float64 NumPy array")
    return values


def positive_weights(values: object, weight_semantics: WeightSemantics) -> NDArray[np.float64]:
    weights = float64_vector(values, "weights")
    if np.any(weights <= 0.0):
        raise ValueError("weights must be finite and strictly positive")
    if weight_semantics == "frequency" and np.any(weights != np.floor(weights)):
        raise ValueError("frequency weights must be exact positive integers")
    return weights


def whole_rows(mask: NDArray[np.bool_]) -> NDArray[np.bool_] | np.bool_:
    """The rows of an ``(n, k)`` mask true throughout, or one True for them all.

    The whole-array test costs a fraction of the row reduction it mostly saves.
    """
    everywhere = mask.all()
    return everywhere if everywhere else mask.all(axis=1)


def stacked_direction(
    direction: object,
    n_rows: int,
    k_parameters: int,
    error: type[Exception],
    message: str,
) -> NDArray[np.float64]:
    """A finite float64 direction ``(n, K)``, or ``(m, n, K)`` for ``m`` stacked directions."""
    values = np.asarray(direction, dtype=FLOAT)
    if (
        values.ndim not in (2, 3)
        or values.shape[-2:] != (n_rows, k_parameters)
        or not np.all(np.isfinite(values))
    ):
        raise error(message)
    return values


def validated_derivative_order(value: object) -> DerivativeOrder:
    if isinstance(value, bool | np.bool_):
        raise ValueError(_DERIVATIVE_ORDER_MESSAGE)
    try:
        order = operator.index(value)  # ty: ignore[invalid-argument-type] -- runtime protocol check
    except TypeError as exc:
        raise ValueError(_DERIVATIVE_ORDER_MESSAGE) from exc
    if order not in (0, 1, 2):
        raise ValueError(_DERIVATIVE_ORDER_MESSAGE)
    return order


def pooled_rows(kernel: Callable[[int, int], tuple[int, int]], n_rows: int) -> tuple[int, int]:
    """Run ``kernel(start, stop)`` over the rows: one block below ``PARALLEL_MIN_ROWS``,
    else blocks of ``PARALLEL_BLOCK`` on the worker pool.  The first failure in
    row order, ``(status, row)``, or ``(0, -1)``; status 0 is success."""
    if n_rows < PARALLEL_MIN_ROWS:
        return kernel(0, n_rows) if n_rows else (0, -1)
    for status, row in pooled_row_blocks(kernel, n_rows, PARALLEL_BLOCK):
        if status != 0:
            return status, row
    return 0, -1


def blocked_rows(
    kernel: Callable[[int, int], object],
    n_rows: int,
    block_rows: int = PARALLEL_BLOCK,
    *,
    item_bytes: int = 1 << 12,
    long_items: bool = False,
) -> None:
    """Run ``kernel(start, stop)``, which reads and writes each row alone, over the rows: in one
    call below ``PARALLEL_MIN_ROWS`` rows, inside a pool thread, or where one worker would run
    them, else in blocks of ``block_rows`` on the worker pool. A row's output never depends on
    the rows it is read with, so the outputs are the same at any thread setting."""
    blocks = -(-n_rows // block_rows)
    if (
        n_rows < PARALLEL_MIN_ROWS
        or on_pool_thread()
        or min(pool_workers(blocks, item_bytes), section_threads()) <= 1
    ):
        if n_rows:
            kernel(0, n_rows)
        return
    pooled_row_blocks(kernel, n_rows, block_rows, item_bytes=item_bytes, long_items=long_items)


def one_plus_product(a: NDArray, b: NDArray) -> NDArray[np.float64]:
    """``1 + a b`` with one rounding where ``fl(a b)`` lies in ``[-1, -1/2]``, else ``1 + fl(a b)``.

    There ``a b = p + e`` exactly, by TwoProduct on the factors' ``frexp`` mantissas, which
    keeps Dekker's split and the partial products inside the normal range (Ogita, Rump and
    Oishi, SIAM J. Sci. Comput. 26(6), 2005, Algorithms 3.2-3.3 and Theorem 3.4); ``1 + p``
    is exact (Sterbenz), so ``(1 + p) + e`` rounds once.  ``1 + fl(a b)`` would carry the
    product's rounding, up to ``u``, against a result that can be as small as ``u``.
    """
    a_values, b_values = np.broadcast_arrays(np.asarray(a, dtype=FLOAT), np.asarray(b, dtype=FLOAT))
    product = a_values * b_values
    one = 1.0 + product
    near = (product >= -1.0) & (product <= -0.5)
    if np.any(near):
        a_mantissa, a_exponent = np.frexp(a_values[near])
        b_mantissa, b_exponent = np.frexp(b_values[near])
        head = a_mantissa * b_mantissa
        a_high, a_low = _dekker_split(a_mantissa)
        b_high, b_low = _dekker_split(b_mantissa)
        tail = a_low * b_low - (((head - a_high * b_high) - a_low * b_high) - a_high * b_low)
        exponent = a_exponent + b_exponent
        one[near] = (1.0 + np.ldexp(head, exponent)) + np.ldexp(tail, exponent)
    return one


def _dekker_split(x: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """``x = high + low`` with 26 significant bits in each part."""
    c = _DEKKER_FACTOR * x
    high = c - (c - x)
    return high, x - high


__all__ = [
    "FLOAT",
    "PARALLEL_BLOCK",
    "PARALLEL_MIN_ROWS",
    "DerivativeOrder",
    "WeightSemantics",
    "blocked_rows",
    "float64_vector",
    "one_plus_product",
    "pooled_rows",
    "positive_weights",
    "readonly",
    "readonly_bool",
    "stacked_direction",
    "validated_derivative_order",
    "validated_semantics",
]
