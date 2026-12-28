"""Release the arrays of past smoothing fits that nothing reads again."""

from collections.abc import Sequence
from copy import copy

from superglm.distributional.results.iteration import (
    DistributionalEFSConfig,
    DistributionalEFSIteration,
)
from superglm.distributional.results.smoothing import DistributionalEFSResult
from superglm.distributional.results.solver import DenseSolverResult


def _released(fit: DenseSolverResult, **released: object) -> DenseSolverResult:
    """Return a shallow copy of ``fit`` with the named attributes replaced."""
    # The solver already validated this frozen result and published its
    # arrays with immutable byte backing. Only private history references
    # lose arrays; rebuilding would copy geometry and recertify the stop.
    compact = copy(fit)
    for name, value in released.items():
        object.__setattr__(compact, name, value)
    return compact


def release_rows(
    fit: DenseSolverResult, smoothing: DistributionalEFSResult | None
) -> tuple[DenseSolverResult, DistributionalEFSResult | None]:
    """Return copies of ``fit`` and ``smoothing`` with per-row ``eta`` and ``theta`` arrays cleared.

    When ``smoothing`` has ``retain_history_rows=True``, both objects are returned unchanged.
    """
    if smoothing is None:
        return _released(fit, eta=None, theta=None), None
    if smoothing.config.retain_history_rows:
        return fit, smoothing
    searched = smoothing.coefficient_fits
    bare = {id(each): _released(each, eta=None, theta=None) for each in (fit, *searched)}
    smoothing = copy(smoothing)
    object.__setattr__(smoothing, "coefficient_fits", tuple(bare[id(each)] for each in searched))
    return bare[id(fit)], smoothing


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
            coefficient_fits[index] = _released(fit, **released)
