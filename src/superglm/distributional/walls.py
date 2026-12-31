"""Rows of a bounded parameter near its walls, and how a coefficient step moves them."""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.family import WallDisclosingFamily
from superglm.distributional.layout import PredictorState, StackedLayout, predictor_values
from superglm.links import outside_eta_domain

# Within this fraction of the distance between its walls, of either one, a
# bounded logit is in its exponential tail.
LINK_TAIL = 1.0e-2
# Link-scale SE above which a parameter near an end of its range, or a row's law near a limit, has
# no estimate: a level with one zero and one positive response has logit SE below 1.5, whereas
# above 2 normal draws spill far away from that end. Away from the ends any SE is drawn.
LOOSE_END = 2.0
# In that tail an exact Newton step moves a row the data press outward by up
# to one unit of its linear predictor, and by about one half or more even when
# the data's optimum lies just beyond the wall; at a finite optimum the step
# vanishes as the fit settles.
PRESSED_STEP = 0.25
# Fraction of the wall span at which every bounded link still resolves its tail rate.
_RESOLVED = 2.0**-40


class WallRows(NamedTuple):
    """The bounded parameter's fitted values, and which rows lie in the link's tail."""

    state: PredictorState
    lower: float
    upper: float
    values: NDArray[np.float64]
    upper_side: NDArray[np.bool_]
    near: NDArray[np.bool_]
    # Linear predictor values of ``state`` per row.
    eta: NDArray[np.float64]
    # Optional second predictor moving a tied bounded quantity, paired with its per-row log-odds multiplier.
    slope: tuple[PredictorState, NDArray[np.float64]] | None = None

    @property
    def tail_rate(self) -> NDArray[np.float64] | float:
        """Return the decay rate of log distance to the nearer wall per unit of each row's linear predictor.

        Approaches 1 in a logit tail and grows with the predictor magnitude in a probit tail;
        returns 1 for a tied predictor. Rows on the wall or at the last float before it use the
        link's rate at ``_RESOLVED`` of the wall span inside, where its size and sign remain
        resolved.
        """
        if self.slope is not None:
            return 1.0
        link, edge = self.state.link, _RESOLVED * (self.upper - self.lower)
        ends = link.link(np.array([self.lower + edge, self.upper - edge]))
        wall = np.where(self.upper_side, self.upper, self.lower)
        distance = np.abs(wall - self.values)
        rounded = distance <= np.spacing(np.abs(wall))
        eta = np.where(rounded, np.where(self.upper_side, ends[1], ends[0]), self.eta)
        with np.errstate(over="ignore", invalid="ignore"):
            return link.deriv_inverse(eta) / np.where(rounded, edge, distance)

    @property
    def coefficients(self) -> slice:
        """Return the coefficient slice covering the predictor(s) that move the bounded parameter."""
        last = self.state if self.slope is None else self.slope[0]
        return slice(self.state.coefficient_slice.start, last.coefficient_slice.stop)


def limited_slope(family: Any, layout: StackedLayout) -> tuple[int, int, float] | None:
    """Return ``(level_index, slope_index, slope_limit)`` for constant tied predictors, or ``None``.

    Returns ``None`` when the family declares no ``slope_limit`` or either predictor carries terms.
    """
    if (limit := getattr(family, "slope_limit", None)) is None:
        return None
    level, slope = (layout.predictors[i].coefficient_slice for i in family.vanishes_at_walls)
    return (level.start, slope.start, limit) if slope.stop - level.start == 2 else None


def wall_rows(
    family: WallDisclosingFamily,
    layout: StackedLayout,
    coefficients: NDArray,
    theta: NDArray | None,
) -> WallRows | None:
    """The bounded parameter's rows, or ``None`` when none lies within ``LINK_TAIL`` of a wall.

    ``theta`` holds the fitted parameters when the fit kept them; otherwise the
    bounded parameter is evaluated from its predictor and offset.
    """
    parameter_index, lower, upper = family.walls()
    states = {state.parameter_index: state for state in layout.predictors}
    state, slope = states[parameter_index], None

    def predictor(state: PredictorState) -> NDArray[np.float64]:
        return predictor_values(state, coefficients[state.coefficient_slice]) + state.offset

    def fitted(state: PredictorState) -> NDArray[np.float64]:
        if theta is not None:
            return np.asarray(theta[:, state.parameter_index], dtype=np.float64)
        eta = predictor(state)
        outside = outside_eta_domain(state.link)
        if outside is not None and np.any(outside(eta)):
            raise ValueError(f"linear predictor {state.name!r} left link domain")
        return np.asarray(state.link.inverse(eta), dtype=np.float64)

    if (tied := getattr(family, "tied_chance", None)) is None:
        values = fitted(state)
    else:
        values, moves = tied(np.column_stack([fitted(states[at]) for at in sorted(states)]))
        slope = states[parameter_index + 1], moves
    upper_side = upper - values <= values - lower
    distance = np.where(upper_side, upper - values, values - lower) / (upper - lower)
    near = distance <= LINK_TAIL
    if not np.any(near):
        return None
    return WallRows(state, lower, upper, values, upper_side, near, predictor(state), slope)


def outward_step(rows: WallRows, step: NDArray) -> NDArray[np.float64]:
    """How far a full coefficient step moves each row's linear predictor towards its nearer wall."""
    move = predictor_values(rows.state, step[rows.state.coefficient_slice])
    if rows.slope is not None:
        state, each = rows.slope
        move = move + each * predictor_values(state, step[state.coefficient_slice])
    return np.where(rows.upper_side, move, -move)
