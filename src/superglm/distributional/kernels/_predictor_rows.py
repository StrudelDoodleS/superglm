"""A law's rows in its predictors' coordinates, which a fit's passes evaluate on every core.

A block of rows goes through three compiled steps, none of which holds the GIL: its predictors
through their links (``_link_rows``), the law's own kernel in its natural parameters, and the
chain rule back to the predictors (``_chain_rows``, ``_third_chain_rows``). The law's kernel is
the one its natural route calls, at the same signature, so nothing compiles a second time and
the two routes read one set of natural derivatives; the other steps serve every law.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from importlib import import_module
from typing import NamedTuple

import numpy as np
import numpy.random
from numba import njit
from numpy.typing import NDArray

import superglm.distributional.kernels._declared as _declared
from superglm.distributional.kernels._declared import (
    _MAX_INPUT,
    _MIN_INPUT,
    _column,
    _within_range,
)

# Rows evaluated at a time: their scratch stays in a core's own cache.
BLOCK_ROWS = 2**11
_IDENTITY, _LOG, _LOGIT = 0, 1, 2
_KINDS = {"identity": _IDENTITY, "log": _LOG, "logit": _LOGIT}
# The highest derivative a block has room for.
_TOP_ORDER = 3


@njit(cache=True, nogil=True, error_model="numpy")
def _link_rows(eta, first, last, kinds, walls, links):
    """Columns ``first..last`` of ``eta``'s rows through the inverse links; whether all are served.

    ``links[d, k, i]`` takes the ``d``-th derivative of predictor ``k``'s inverse link, ``d = 0``
    its value: ``eta``, ``low + exp(eta)``, or ``low + (high - low) expit(eta)`` held strictly
    inside ``walls[k]``'s ``(low, high, next above low, next below high)``. A row is not
    served where a predictor is not finite, or a value is on its wall or, unless zero, outside
    the compiled densities' range.
    """
    inside = True
    count = last - first
    for k in range(kinds.shape[0]):
        kind = kinds[k]
        low = walls[k, 0]
        span = walls[k, 1] - low
        for i in range(count):
            predictor = eta[k, first + i]
            if kind == _IDENTITY:
                value, one, two, three = predictor, 1.0, 0.0, 0.0
            elif kind == _LOG:
                one = math.exp(predictor)
                two = three = one
                value = low + one
                inside &= value > low
            else:
                decay = math.exp(-abs(predictor))
                larger = 1.0 / (1.0 + decay)
                smaller = decay * larger
                below, above = (larger, smaller) if predictor >= 0.0 else (smaller, larger)
                product = below * above
                one = span * product
                two = one * (above - below)
                three = one * (1.0 - 6.0 * product)
                value = min(max(low + span * below, walls[k, 2]), walls[k, 3])
            size = abs(value)
            inside &= (size == 0.0) | ((size >= _MIN_INPUT) & (size <= _MAX_INPUT))
            inside &= abs(predictor) < math.inf
            links[0, k, i] = value
            links[1, k, i] = one
            links[2, k, i] = two
            links[3, k, i] = three
    return inside


@njit(cache=True, nogil=True, error_model="numpy")
def _chain_rows(stack, first, last, order, value, constant, score, hessian, links):
    """``(served, log-likelihood)`` of columns ``first..last``, their channels into ``stack``.

    At order 2 the leading rows take the packed curvature, the negated predictor Hessian
    ``H[l, r] g'_l g'_r + (l == r) s_l g''_l``, and the rows after them the scores
    ``s_k g'_k``. Not served where a channel or the sum is not finite. The rows' values, each
    plus its ``constant``, are added by compensated summation (Ogita, Rump and Oishi's Sum2).
    """
    parameters = links.shape[1]
    total = 0.0
    carry = 0.0
    inside = True
    for i in range(last - first):
        term = value[i] + constant[i]
        raised = total + term
        part = raised - total
        carry += (total - (raised - part)) + (term - part)
        total = raised
        if order == 0:
            continue
        column = first + i
        channel = 0
        for left in range(parameters):
            one = links[1, left, i]
            for right in range(left, parameters):
                entry = hessian[i, channel] * one * links[1, right, i]
                if left == right:
                    entry += score[i, left] * links[2, left, i]
                inside &= abs(entry) < math.inf
                stack[channel, column] = -entry
                channel += 1
        for k in range(parameters):
            entry = score[i, k] * links[1, k, i]
            inside &= abs(entry) < math.inf
            stack[channel + k, column] = entry
    total += carry
    return inside and math.isfinite(total), total


@njit(cache=True, nogil=True, error_model="numpy")
def _third_chain_rows(score, hessian, third, links, values, first, last):
    """Rows ``first..last`` of ``values`` ``(K, n, C)``; whether every entry is finite.

    ``values[q, i]`` takes row ``i``'s packed curvature differentiated along predictor ``q``,
    ``-l[l, r, q]`` with, over ``a <= b <= c``,

        l[a, b, c] = T[a, b, c] g'_a g'_b g'_c
                     + (a == b) H[a, c] g''_a g'_c + (b == c) H[a, b] g'_a g''_b
                     + (a == c) (H[a, a] g'_a g''_a + s_a g'''_a).
    """
    parameters = links.shape[1]
    count = last - first
    inside = True
    entry_at = 0
    for a in range(parameters):
        row_a = a * parameters - a * (a + 1) // 2
        for b in range(a, parameters):
            row_b = b * parameters - b * (b + 1) // 2
            for c in range(b, parameters):
                ab, ac, bc = row_a + b, row_a + c, row_b + c
                for i in range(count):
                    one_a, one_b, one_c = links[1, a, i], links[1, b, i], links[1, c, i]
                    entry = third[i, entry_at] * one_a * one_b * one_c
                    if a == b:
                        entry += hessian[i, ac] * links[2, a, i] * one_c
                    if b == c:
                        entry += hessian[i, ab] * one_a * links[2, b, i]
                    if a == c:
                        entry += hessian[i, ab] * one_a * links[2, a, i]
                        entry += score[i, a] * links[3, a, i]
                    inside &= abs(entry) < math.inf
                    values[c, first + i, ab] = -entry
                    values[b, first + i, ac] = -entry
                    values[a, first + i, bc] = -entry
                entry_at += 1
    return inside


_POOLED_ROW_KERNELS = (_link_rows, _chain_rows, _third_chain_rows)


class _Law(NamedTuple):
    """A law's natural kernel, over ``columns`` (response, data, multiplier).

    ``evaluate(count, columns, parameters, order, jets)`` is whether it served every row.
    """

    evaluate: Callable[..., bool]
    kernel: object
    parameters: int


def _declared_law(name: str) -> _Law:
    module = import_module(f"{_declared.__name__}.{name}")

    def evaluate(count, columns, parameters, order, jets) -> bool:
        response, *data, multiplier = columns
        module.density(
            response[:count], *parameters, *data, multiplier, order, *jets[: module.MAX_ORDER + 1]
        )
        return True

    return _Law(evaluate, module.density, len(module.PARAMETERS))


def _generalized_gamma_law(mean_form: bool) -> _Law:
    import superglm.distributional.kernels._generalized_gamma_numba as kernels

    def evaluate(count, columns, parameters, order, jets) -> bool:
        response, multiplier = columns
        first, sigma, shape = parameters
        value, score, hessian, third = jets[:4]
        valid = np.zeros(count, dtype=np.bool_)
        status, _ = kernels._evaluate_rows(
            response, first, sigma, shape, multiplier, mean_form, order, 0, count,
            value, score, hessian, third, valid,
        )  # fmt: skip
        return status == kernels.KERNEL_OK and bool(valid.all())

    return _Law(evaluate, kernels._evaluate_rows, 3)


def _gb2_law(mean_form: bool) -> _Law:
    from superglm.distributional.kernels._gb2_rows import gb2_rows

    def evaluate(count, columns, parameters, order, jets) -> bool:
        response, multiplier = (column[:count] for column in columns)
        first, sigma, shape, tail = parameters[:, :count]
        j0, j1, j2, j3, j4 = jets
        gb2_rows(
            response, first, sigma, shape, tail, multiplier, mean_form, order, j0, j1, j2, j3, j4
        )
        return True

    return _Law(evaluate, gb2_rows, 4)


def _table_law(name: str, parameters: int) -> _Law:
    """Return the row-kernel adapter for ``"beta"``, ``"dirichlet"`` or ``"multinomial"`` table responses."""
    if name == "beta":
        from superglm.distributional.kernels.beta import _rows, evaluate_rows
    elif name == "dirichlet":
        from superglm.distributional.kernels._dirichlet_numba import _rows
    else:
        from superglm.distributional.kernels.multinomial import _rows
    read = evaluate_rows if name == "beta" else _rows

    def evaluate(count, columns, parameters, order, jets) -> bool:
        table, multiplier = columns
        read(table, multiplier, parameters, 0, count, order, *jets[:4])
        return True

    return _Law(evaluate, _rows, parameters)


class _Block(threading.local):
    """One thread's scratch for a block of rows, its columns of one value filled."""

    def __init__(self, parameters: int, columns: Sequence) -> None:
        self.eta = np.empty((parameters, BLOCK_ROWS))
        self.links = np.empty((4, parameters, BLOCK_ROWS))
        self.theta = self.links[0]
        self.columns = [
            np.empty((*column.shape[:-1], BLOCK_ROWS))
            if isinstance(column, np.ndarray)
            else np.full(BLOCK_ROWS, column)
            for column in columns
        ]
        # A level past ``_TOP_ORDER`` is never read: no rows keep the kernels' one signature.
        self.jets = [np.empty(BLOCK_ROWS)] + [
            np.empty(
                (BLOCK_ROWS if level <= _TOP_ORDER else 0, math.comb(parameters + level - 1, level))
            )
            for level in range(1, 5)
        ]


class LawRows(NamedTuple):
    """A fit's rows of one law: each column an array of its rows, or the one value they share.

    ``law`` names a module of ``kernels._declared``, the beta, the Dirichlet, the multinomial, or the
    generalised gamma's mean or location form; ``data`` and ``multiplier`` are that kernel's.
    ``constant`` is added to each row's value, and ``carrier`` is the total of what no parameter
    moves. The Dirichlet's and the multinomial's ``response`` is ``(K, n)``, with one row per
    component; beta uses the table built by ``kernels.beta.share_table``.
    """

    law: str
    response: NDArray[np.float64]
    carrier: float
    data: tuple[NDArray[np.float64] | float, ...] = ()
    multiplier: NDArray[np.float64] | float = 1.0
    constant: NDArray[np.float64] | float = 0.0


class PredictorRows:
    """A fit's rows of one law in predictor coordinates.

    Owner: the fit session (``PassFactors``), or the gradient pass for its third derivatives. It
    holds the rows' response and weights, which no later pass changes, the links' walls, and
    each thread's scratch for one block. :meth:`evaluate` and the blocks of :meth:`blocks`
    decline with False where any row needs the natural route.
    """

    certified = None  # no entry carries an error bound

    def __init__(self, law: _Law, links: Sequence[tuple], rows: LawRows) -> None:
        self._law = law
        self._columns = (rows.response, *rows.data, rows.multiplier, rows.constant)
        self._block = _Block(law.parameters, self._columns)
        self._kinds = np.array([_KINDS[kind] for kind, _, _ in links], dtype=np.int64)
        self._walls = np.array(
            [
                (low, high, np.nextafter(low, high), np.nextafter(high, low))
                for _, low, high in links
            ],
            dtype=np.float64,
        )
        self.carrier = rows.carrier
        self.kernels = (_link_rows, law.kernel, _third_chain_rows)

    def _jets(self, block, row: int, eta, first: int, last: int, order: int) -> bool:
        """The links and natural derivatives of the rows from ``row``, into ``block``; all served."""
        count = last - first
        for held, column in zip(block.columns, self._columns, strict=True):
            if isinstance(column, np.ndarray):
                held[..., :count] = column[..., row : row + count]
        return _link_rows(
            eta, first, last, self._kinds, self._walls, block.links
        ) and self._law.evaluate(count, block.columns[:-1], block.theta, order, block.jets)

    def evaluate(self, row_start, first, last, stack, derivative_order) -> tuple[bool, float]:
        """Columns ``first..last`` of ``stack``: ``(served, their log-likelihood)``, carrier aside.

        ``stack``'s leading rows hold the predictors on entry, column ``0`` being row
        ``row_start``; at order 2 its columns leave as ``_chain_rows`` fills them.
        """
        block = self._block
        total = 0.0
        for start in range(first, last, BLOCK_ROWS):
            stop = min(start + BLOCK_ROWS, last)
            if not self._jets(block, row_start + start, stack, start, stop, derivative_order):
                return False, 0.0
            value, score, hessian = block.jets[:3]
            served, part = _chain_rows(
                stack, start, stop, derivative_order, value, block.columns[-1], score, hessian,
                block.links,
            )  # fmt: skip
            if not served:
                return False, 0.0
            total += part
        return True, total

    def blocks(self, eta, values, error=None) -> Callable[[int, int], bool]:
        """``evaluate(first, last)`` writing the third derivatives of rows ``first..last`` of
        ``eta`` ``(n, K)`` into ``values`` ``(K, n, C)``; False where it declines. ``error`` is
        not written (``certified``). See ``_third_chain_rows``.
        """

        def evaluate(first: int, last: int) -> bool:
            block = self._block
            for start in range(first, last, BLOCK_ROWS):
                stop = min(start + BLOCK_ROWS, last)
                block.eta[:, : stop - start] = eta[start:stop].T
                if not self._jets(block, start, block.eta, 0, stop - start, 3):
                    return False
                _, score, hessian, third = block.jets[:4]
                if not _third_chain_rows(score, hessian, third, block.links, values, start, stop):
                    return False
            return True

        return evaluate


def _shared(column: NDArray[np.float64] | float) -> NDArray[np.float64] | float:
    """``column``, or the one value it holds on every row."""
    if isinstance(column, np.ndarray) and np.all(column == column[0]):
        return float(column[0])
    return column


def predictor_rows(links: Sequence[tuple], rows: LawRows) -> PredictorRows | None:
    """The fit's rows, or None where a response, weight or datum is outside the compiled range.

    ``links`` gives each predictor's ``(kind, low, high)``; see ``_link_rows``.
    """
    read = (np.ravel(column, order="K") for column in (rows.response, *rows.data, rows.multiplier))
    if not _within_range(tuple(_column(column, np.size(column)) for column in read)):
        return None
    rows = rows._replace(
        data=tuple(map(_shared, rows.data)),
        multiplier=_shared(rows.multiplier),
        constant=_shared(rows.constant),
    )
    form = rows.law.removeprefix("generalized_gamma_")
    if form != rows.law:
        law = _generalized_gamma_law(form == "mean")
    elif form.startswith("gb2_"):
        law = _gb2_law(form == "gb2_mean")
    else:
        table = form in ("beta", "dirichlet", "multinomial")
        law = _table_law(form, len(links)) if table else _declared_law(form)
    return PredictorRows(law, links, rows)


def _warmup_predictor_rows() -> None:
    """Compile the link and chain-rule kernels on one row, with the normal law's."""
    whole = ("identity", -math.inf, math.inf)
    rows = predictor_rows([whole, whole], LawRows("normal", np.zeros(1), 0.0, data=(1.0,)))
    assert rows is not None
    rows.evaluate(0, 0, 1, np.ones((5, 1)), 2)
    rows.blocks(np.ones((1, 2)), np.empty((2, 1, 3)))(0, 1)


__all__ = ["LawRows", "PredictorRows", "predictor_rows"]
