"""Release the arrays of past smoothing fits that nothing reads again."""

from collections.abc import Sequence
from copy import copy

from superglm.distributional.results.iteration import (
    DistributionalEFSConfig,
    DistributionalEFSIteration,
)
from superglm.distributional.results.solver import DenseSolverResult


def compact_coefficient_history(
    coefficient_fits: list[DenseSolverResult],
    history: Sequence[DistributionalEFSIteration],
    *,
    terminal_fit_index: int,
    config: DistributionalEFSConfig,
) -> None:
    """Keep the arrays the terminal fit and the plateau's replay read, replacing only old entries.

    The terminal fit keeps all of its arrays, at every entry that holds it, and the fits the
    plateau replays their rows.
    Any other fit of the search keeps its coefficients, score, ranks and telemetry, and not
    its rows or coefficient-square matrices. Live solver and endpoint/retry references remain
    full results: this changes only the history's references, never an object a caller might
    still use.
    """
    if config.retain_history_rows:
        return
    terminal = coefficient_fits[terminal_fit_index]
    replayed = {terminal_fit_index}
    for item in history[-config.plateau_iterations :]:
        replayed.add(item.source_fit_index)
        if item.accepted_fit_index is not None:
            replayed.add(item.accepted_fit_index)
    for index, fit in enumerate(coefficient_fits):
        released: dict[str, object] = {}
        if index not in replayed and fit.eta is not None:
            released.update(eta=None, theta=None)
        if fit is not terminal and fit.penalty is not None:
            released.update(
                penalty=None,
                terminal_data_curvature=None,
                terminal_penalized_curvature=None,
                terminal_rank=fit.terminal_rank.estimability_only(),
            )
            if fit.terminal_reduced_rank is not None:
                released["terminal_reduced_rank"] = fit.terminal_reduced_rank.estimability_only()
        if released:
            # The solver already validated this frozen result and published its
            # arrays with immutable byte backing. Only private history references
            # lose arrays; rebuilding would copy geometry and recertify the stop.
            compact = copy(fit)
            for name, value in released.items():
                object.__setattr__(compact, name, value)
            coefficient_fits[index] = compact
