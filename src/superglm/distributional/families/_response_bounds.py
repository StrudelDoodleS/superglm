"""Truncated and censored rows on top of a family's complete-row channels.

A family evaluates every row as complete, then :func:`bounded_channels`
replaces each censored row by ``m log P(observed window)`` and subtracts
``m log P(truncation window)`` from each truncated row, where ``m`` is the
row's replication mass.  The family supplies only ``window(lower, upper,
rows)``: the unit-mass log window probability with its natural-parameter
score and packed Hessian at those rows' parameters.

A censored row has no density, so its parameter-independent carrier is zero
(:func:`censored_carrier`).  Each family's window supplies packed jets to
order four, and its complete-row third and fourth derivatives are adjusted
the same way with :func:`bounded_higher_derivatives` (or
:func:`bounded_share` with :func:`contract_third` for a directional hook).
"""

from __future__ import annotations

from collections.abc import Callable
from math import comb

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.family import (
    COMPLETE_OBSERVATION,
    ObservationContract,
    bounded_observation,
)
from superglm.distributional.kernels._curvature_direction import packed_tuples
from superglm.distributional.kernels._response_tails import Jet, TailChannels
from superglm.distributional.observation import (
    LEFT_CENSORED,
    ResponseBounds,
    validate_response_bounds,
)
from superglm.distributional.weights import UnsupportedLikelihoodContractError

WindowFunction = Callable[[NDArray, NDArray, NDArray[np.intp]], TailChannels]
#: ``window_jets(lower, upper, rows, order)``: the unit-mass log window
#: probability's packed jet to ``order`` at those rows' parameters.
WindowJetFunction = Callable[[NDArray, NDArray, NDArray[np.intp], int], Jet]
NormalizedFunction = Callable[[NDArray[np.intp], int], TailChannels]


def bind_observation(
    observation: ObservationContract,
    response: NDArray,
    weights: object,
    *,
    support_lower: float,
    family_name: str,
    atom_at_lower: bool = False,
) -> ObservationContract:
    """The contract a bounds-aware family stores: complete, or bounds on its support.

    Bounds left with no effect once read on the support make the contract
    complete, so the plan is the complete one.  Refusals name input rows
    through the resolved weights' ``input_positions``.
    """
    if observation == COMPLETE_OBSERVATION:
        return observation
    n_rows = len(response)
    if (
        not isinstance(observation, ObservationContract)
        or observation.kind != "censored_truncated"
        or observation.bounds is None
    ):
        raise UnsupportedLikelihoodContractError(
            f"{family_name} supports complete and censored/truncated observations only"
        )
    if observation.bounds.n_rows != n_rows:
        raise UnsupportedLikelihoodContractError(
            f"{family_name} response rows do not match the response-bound rows"
        )
    positions = getattr(weights, "input_positions", None)
    if positions is None or len(positions) != n_rows:
        positions = np.arange(n_rows)
    validate_response_bounds(response, observation.bounds, positions)
    bounds = observation.bounds.on_support(support_lower, atom_at_lower=atom_at_lower)
    values = np.asarray(response)
    if atom_at_lower:
        impossible = (bounds.upper < support_lower) | (
            (bounds.side == LEFT_CENSORED) & (values < support_lower)
        )
    else:
        impossible = (bounds.upper <= support_lower) | (
            (bounds.side == LEFT_CENSORED) & (values <= support_lower)
        )
    if np.any(impossible):
        first = int(positions[np.flatnonzero(impossible)[0]])
        raise ValueError(
            f"{int(np.count_nonzero(impossible))} row(s) are censored or truncated at or below "
            f"the start of the {family_name} response support, so they have zero probability "
            f"(first at input row {first}); drop those bounds or those rows"
        )
    if len(bounds.truncated_rows()) == 0 and len(bounds.censored_rows()) == 0:
        return COMPLETE_OBSERVATION
    return bounded_observation(bounds)


def _window_side(values: object, n_rows: int, name: str) -> NDArray[np.float64]:
    array = np.asarray(values, dtype=np.float64)
    if array.ndim > 1 or array.size not in (1, n_rows):
        raise ValueError(f"{name} must be a number or one number per row ({n_rows} rows)")
    if np.any(np.isnan(array)):
        raise ValueError(f"{name} must not be NaN; use -inf or inf for an open end")
    return np.broadcast_to(array.reshape(-1), (n_rows,))


def log_window_values(
    lower: NDArray,
    upper: NDArray,
    n_rows: int,
    window: WindowFunction,
    *,
    support_lower: float,
    atom_at_lower: bool = False,
) -> NDArray[np.float64]:
    """``log P(lower < Y <= upper)`` per row; zero where the window holds the whole support.

    Each end is a number or one number per row, with ``lower <= upper``.
    For continuous support, a lower end below its start reads as that start.
    With an atom there, strictly lower ends read as ``-inf`` and equality is
    retained to exclude the atom. Empty windows have log probability ``-inf``.
    """
    lo = _window_side(lower, n_rows, "lower")
    hi = _window_side(upper, n_rows, "upper")
    if np.any(lo > hi):
        raise ValueError("each window must have lower <= upper")
    if atom_at_lower:
        lo = np.where(lo < support_lower, -np.inf, lo)
        empty = (lo >= hi) | (hi < support_lower)
        partial = (lo >= support_lower) | (hi < np.inf)
    else:
        lo = np.maximum(lo, support_lower)
        empty = lo >= hi
        partial = (lo > support_lower) | (hi < np.inf)
    values = np.where(empty, -np.inf, 0.0)
    rows = np.flatnonzero(~empty & partial)
    if len(rows):
        values[rows] = window(lo[rows], hi[rows], rows)[0]
    return values


def refuse_bounded(observation: ObservationContract, what: str) -> None:
    """Refuse a complete-row-only operation on a bounded plan.

    The exact error type matters: the LAML derivative ladder reads it as "no
    analytic derivative" and differences the bounded Hessian instead.
    """
    if not observation.is_complete:
        raise UnsupportedLikelihoodContractError(
            f"{what} is for complete rows; censored or truncated rows have none"
        )


def censored_carrier(carrier: NDArray, bounds: ResponseBounds | None) -> NDArray[np.float64]:
    """The complete-row carrier with censored rows, which have no density, set to zero."""
    values = np.asarray(carrier, dtype=np.float64)
    if bounds is None or len(bounds.censored_rows()) == 0:
        return values
    return np.where(bounds.side != 0, 0.0, values)


def bounded_channels(
    optimizing: NDArray,
    score: NDArray | None,
    hessian: NDArray | None,
    valid: NDArray,
    *,
    response: NDArray,
    bounds: ResponseBounds,
    multiplier: NDArray,
    window: WindowFunction | Callable[[NDArray, NDArray, NDArray[np.intp]], Jet],
    derivative_order: int,
    normalized_rows: NDArray | None = None,
    normalized: NormalizedFunction | None = None,
    carrier: NDArray | None = None,
    higher: tuple[NDArray, ...] = (),
) -> tuple[NDArray[np.float64], NDArray | None, NDArray | None, NDArray[np.bool_]]:
    """Adjust complete-row channels, optionally replacing selected normalized rows.

    ``normalized_rows`` is a boolean mask or unique integer indices. Its
    callback ``normalized(rows, order)`` supplies the complete *unit-mass*
    normalized log contribution, score and packed Hessian. These rows never
    enter either ordinary window call; their values and requested derivatives
    are multiplied once by ``multiplier``. The callback owns parameter validity:
    finite requested channels replace even an invalid complete-density seed.
    Unresolved channels give finite placeholders and ``valid=False``.

    Overrides require an explicitly supplied row-shaped ``carrier`` exactly
    zero on selected rows. No carrier is subtracted or added to the callback's
    complete contribution. Defaults preserve the existing continuous path.

    For a curvature direction, ``higher`` contains caller-owned packed
    third and optionally fourth derivatives. The same window call supplies
    these extra channels and adjusts them in place. Their representability
    is checked separately from the order-two likelihood by the caller.
    """
    optimizing = np.array(optimizing, dtype=np.float64, copy=True)
    score = None if score is None else np.array(score, dtype=np.float64, copy=True)
    hessian = None if hessian is None else np.array(hessian, dtype=np.float64, copy=True)
    valid = np.array(valid, dtype=bool, copy=True)
    mass = np.asarray(multiplier, dtype=np.float64)
    override = None
    selected = np.empty(0, dtype=np.intp)
    if normalized_rows is not None or normalized is not None:
        if higher:
            raise ValueError("normalized row overrides supply derivatives only through order two")
        if normalized_rows is None or normalized is None:
            raise ValueError("normalized_rows and normalized must be supplied together")
        if (
            isinstance(derivative_order, bool | np.bool_)
            or not isinstance(derivative_order, int | np.integer)
            or derivative_order not in (0, 1, 2)
        ):
            raise ValueError("normalized derivative order must be an integer from 0 through 2")
        rows = np.asarray(normalized_rows)
        if rows.dtype == np.bool_ and rows.shape == valid.shape:
            selected = np.flatnonzero(rows)
        elif rows.ndim == 1 and rows.dtype.kind in "iu":
            if np.any(rows < 0) or np.any(rows >= len(valid)) or len(np.unique(rows)) != len(rows):
                raise ValueError("normalized_rows must select unique in-range rows")
            selected = rows.astype(np.intp, copy=False)
        else:
            raise ValueError("normalized_rows must be a row-shaped boolean mask or integer indices")
        if len(selected):
            if carrier is None:
                raise ValueError("normalized rows require an explicit zero carrier")
            fixed = np.asarray(carrier)
            if fixed.shape != valid.shape or np.any(fixed[selected] != 0.0):
                raise ValueError("carrier must be row-shaped and exactly zero on normalized rows")
            override = np.zeros(len(valid), dtype=bool)
            override[selected] = True

    censored = bounds.censored_rows()
    if override is not None:
        censored = censored[~override[censored]]
    if len(censored):
        low, high = bounds.observed_window(response, censored)
        value, *partials = window(low, high, censored)
        m = mass[censored]
        optimizing[censored] = m * value
        for target, derivative in zip((score, hessian, *higher), partials, strict=True):
            if target is not None and derivative is not None:
                target[censored] = m[:, None] * derivative
        valid[censored] = np.isfinite(value)

    truncated = bounds.truncated_rows()
    if override is not None:
        truncated = truncated[~override[truncated]]
    if len(truncated):
        value, *partials = window(bounds.lower[truncated], bounds.upper[truncated], truncated)
        m = mass[truncated]
        optimizing[truncated] -= m * value
        for target, derivative in zip((score, hessian, *higher), partials, strict=True):
            if target is not None and derivative is not None:
                target[truncated] -= m[:, None] * derivative
        valid[truncated] &= np.isfinite(value)

    if len(selected):
        assert normalized is not None
        value, row_score, row_hessian = normalized(selected, derivative_order)
        value = np.asarray(value, dtype=np.float64)
        if value.shape != (len(selected),):
            raise ValueError("normalized values must have one entry per selected row")
        with np.errstate(over="ignore", invalid="ignore"):
            optimizing[selected] = mass[selected] * value
            for degree, target, channel in ((1, score, row_score), (2, hessian, row_hessian)):
                if derivative_order < degree:
                    if target is not None:
                        target[selected] = 0.0
                    continue
                if target is None or channel is None:
                    raise ValueError(
                        f"normalized callback and density seed need order-{degree} channels"
                    )
                channel = np.asarray(channel, dtype=np.float64)
                if channel.shape != target[selected].shape:
                    raise ValueError(f"normalized order-{degree} channels have the wrong shape")
                target[selected] = mass[selected, None] * channel
        valid[selected] = np.isfinite(value)

    # Invalid rows still carry finite placeholders, as the evaluation requires.
    finite = np.isfinite(optimizing)
    for channels in (score, hessian):
        if channels is not None and derivative_order >= 1:
            finite &= np.all(np.isfinite(channels), axis=1)
    if not np.all(finite):
        valid &= finite
        optimizing[~finite] = 0.0
        for channels in (score, hessian):
            if channels is not None:
                channels[~finite] = 0.0
    return optimizing, score, hessian, valid


def bounded_higher_derivatives(
    third: NDArray | None,
    fourth: NDArray | None,
    *,
    response: NDArray,
    bounds: ResponseBounds,
    multiplier: NDArray,
    window_jets: WindowJetFunction,
) -> tuple[NDArray | None, NDArray | None]:
    """Complete-row packed third and fourth derivatives adjusted for bounded rows.

    The adjustment is :func:`bounded_channels`' one order up: a censored row's
    derivatives become ``m`` times the observed window's, and a truncated row
    loses ``m`` times its truncation window's.  The window jets must be in the
    coordinates of ``third`` and ``fourth``.  Adjusted derivatives that are not
    finite are refused (:func:`require_finite_higher_derivatives`).
    """
    arrays = [
        None if a is None else np.array(a, dtype=np.float64, copy=True) for a in (third, fourth)
    ]
    present = [(degree, channel) for degree, channel in enumerate(arrays, 3) if channel is not None]
    if not present:
        return None, None
    order = present[-1][0]
    mass = np.asarray(multiplier, dtype=np.float64)

    censored = bounds.censored_rows()
    if len(censored):
        low, high = bounds.observed_window(response, censored)
        jets = window_jets(low, high, censored, order)
        m = mass[censored][:, None]
        for degree, channel in present:
            channel[censored] = m * jets[degree]

    truncated = bounds.truncated_rows()
    if len(truncated):
        jets = window_jets(bounds.lower[truncated], bounds.upper[truncated], truncated, order)
        m = mass[truncated][:, None]
        for degree, channel in present:
            channel[truncated] -= m * jets[degree]

    require_finite_higher_derivatives(tuple(channel for _, channel in present))
    return arrays[0], arrays[1]


def require_finite_higher_derivatives(channels: tuple[NDArray, ...]) -> None:
    """Refuse third or fourth derivatives that a row cannot represent.

    The row's order-two likelihood can still hold there, so no placeholder is
    right: the refusal sends the LAML derivatives to differences of the
    order-two curvature, as the higher-derivative protocol prescribes.
    """
    if not all(np.all(np.isfinite(channel)) for channel in channels):
        raise UnsupportedLikelihoodContractError(
            "a bounded row's third or fourth derivatives are not representable at this "
            "state; difference the order-two curvature instead"
        )


def bounded_share(
    order: int,
    k_parameters: int,
    *,
    response: NDArray,
    bounds: ResponseBounds,
    multiplier: NDArray,
    window_jets: WindowJetFunction,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Bounded rows' packed derivatives of ``order`` (3 or 4), each window formed once.

    Returns what :func:`bounded_higher_derivatives` adds to complete-row
    derivatives of zero, and the rows whose complete-row derivatives stay (all
    but the censored).
    """
    n_rows = len(response)
    zeros = np.zeros((n_rows, comb(k_parameters + order - 1, order)))
    third, fourth = bounded_higher_derivatives(
        zeros if order == 3 else None,
        zeros if order == 4 else None,
        response=response,
        bounds=bounds,
        multiplier=multiplier,
        window_jets=window_jets,
    )
    share = third if order == 3 else fourth
    assert share is not None
    return share, bounds.side == 0


def contract_third(third: NDArray, direction: NDArray) -> NDArray[np.float64]:
    """Packed ``sum_k T_ijk v_k`` from packed third derivatives and a direction ``(n, K)``.

    A stacked direction ``(m, n, K)`` gives ``(m, n, K(K+1)/2)``.
    """
    k_parameters = direction.shape[-1]
    column = {key: index for index, key in enumerate(packed_tuples(k_parameters, 3))}
    return np.stack(
        [
            sum(
                third[:, column[tuple(sorted((i, j, k)))]] * direction[..., k]
                for k in range(k_parameters)
            )
            for i, j in packed_tuples(k_parameters, 2)
        ],
        axis=-1,
    )


__all__ = [
    "LEFT_CENSORED",
    "Jet",
    "NormalizedFunction",
    "ResponseBounds",
    "TailChannels",
    "WindowFunction",
    "WindowJetFunction",
    "bind_observation",
    "bounded_channels",
    "bounded_higher_derivatives",
    "bounded_share",
    "censored_carrier",
    "contract_third",
    "log_window_values",
    "refuse_bounded",
    "require_finite_higher_derivatives",
]
