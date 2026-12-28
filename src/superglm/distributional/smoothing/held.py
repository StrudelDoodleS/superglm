"""Outer-level estimation of unpenalised boundary-prone family parameters in ``SuperLSS``.

A ``SuperLSS`` smoothing search holds these coefficients fixed inside each
inner coefficient fit and steps them alongside the log smoothing parameters
on the negative LAML criterion. Entry points: ``determinant_inverse`` removes
the held columns from a terminal pseudo-inverse; ``held_response`` computes
their total mode directions, score and Schur curvature; ``held_step`` and
``HeldStep`` build their Newton step, coupling response and Hessian
reduction; ``HeldPace`` and ``least_held_step`` scale and accelerate steps
along flat tails; and ``slopes_left`` records the terminal likelihood slopes
(or ``nan`` at a limit) for the final covariance refit.

Not here: selecting which columns are held and scaling their link moves
(``distributional.layout.with_held``), holding or tilting them inside the
inner solver (``distributional.solver.solver._holding``), and integrating
their steps into the smoothing search (``loop.py`` and ``newton.py``).

Method: standard Laplace approximate marginal likelihood (LAML) integrates
over all model coefficients ``beta`` and requires a regular interior peak in
every integrated direction (Wood, Pya and Säfken, *JASA* 111, 2016, sec. 3.1).
Unpenalised columns of a family parameter whose likelihood flattens towards
a simpler limiting family — such as a negative binomial size tending to the
Poisson limit, or a tail shape tending to an exponential tail — can have no
finite peak: their curvature vanishes, so keeping them inside ``log|H|``
makes the negative LAML fall without bound regardless of the smoothing
parameters. Following Wood, Pya and Säfken (2016, sec. 3.3) and the adjusted
profile likelihood of Cox and Reid (*JRSS B* 49, 1987), those columns ``t``
are excluded from the Laplace determinant and estimated beside the log
smoothing parameters ``rho`` on
``V(rho, t) = -l_p(b(t), t) + 0.5 * log|H_bb| - 0.5 * log|S|_+``, where
``b(t)`` maximises the penalised log-likelihood ``l_p`` at fixed ``t`` and
``H_bb`` is the penalised Hessian over the integrated coefficients ``b`` only.
Letting ``d = (db/dt, I)`` be the total coefficient direction per unit change
in ``t``, ``s`` and ``h`` the profile score and Schur curvature of ``l_p`` in
``t``, and ``v`` the gradient of ``log|H_bb|`` with respect to all
coefficients, the criterion gradient is ``dV/dt = -s + 0.5 * v' d``. A
gradient pass steps ``t`` using the profile curvature ``h``; a Hessian pass
forms the joint second derivatives of ``V`` in ``(rho, t)`` and eliminates
``t`` by Schur complement so ``rho`` and ``t`` step together.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray

from superglm.distributional.family import DistributionalFamily
from superglm.distributional.layout import StackedLayout
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverResult
from superglm.solvers._structured.arrow import Matrix, without

# Maximum Newton step for a held coefficient, measured on the link scale.
_LONGEST_STEP = 2.0
# Minimum held step taken at the default reml_tol, in local standard errors (scaled by least_held_step).
_LEAST_STEP = 0.001
# Information threshold (variance > 10, link-scale SE > sqrt(10)) below which an unbounded held
# coefficient is treated as at its limit. Near a flat limit l(t) ≈ a + b*exp(-t) - c*exp(-2t)
# (b, c > 0), the information at a finite peak is twice its log-likelihood gain over the limit,
# so 0.1 corresponds to at most 0.05 log-likelihood units above the limit.
_NO_INFORMATION = 0.1
# Fraction of the previous step below which Newton steps are judged to be contracting towards a peak.
_SHRINKS = 0.5


@dataclass(frozen=True, eq=False)
class HeldStep:
    """Newton step for the held coefficients on the LAML criterion and its coupling to smoothing.

    ``step`` is the held step at fixed smoothing parameters, ``directions`` gives
    the total coefficient movement ``(db/dt, I)`` per unit held change, ``gradient``
    is ``dV/dt``, and ``length`` is the unclipped step norm in local standard errors.
    ``response`` gives ``dt/drho`` and ``reduction`` is the Schur-complement term
    subtracted from the smoothing Hessian when ``t`` follows ``rho`` (both zero on
    a gradient-only pass). ``axes`` holds the curvature eigenvectors mapped back
    through ``StackedLayout.held_moves``, by column.
    """

    axes: NDArray[np.float64]
    directions: NDArray[np.float64]
    step: NDArray[np.float64]
    response: NDArray[np.float64]
    gradient: NDArray[np.float64]
    length: float
    reduction: NDArray[np.float64]

    def moves(self, log_steps: NDArray[np.float64]) -> NDArray[np.float64]:
        """Return the held-coefficient part of a joint step whose smoothing part is ``log_steps``."""
        return self.step + self.response @ log_steps


@dataclass
class HeldPace:
    """Step-length memory across held-coefficient updates.

    ``least`` is the stopping step threshold in local standard errors; ``ratio``
    stores the per-axis ratio of the exact-Hessian step to the likelihood-curvature
    step from the last Hessian pass; ``last`` stores the previous gradient-pass
    step and the step actually taken.
    """

    least: float = _LEAST_STEP
    ratio: NDArray[np.float64] | None = None
    last: tuple[NDArray[np.float64], NDArray[np.float64]] | None = None

    def step(self, held: HeldStep, likelihood: HeldStep) -> HeldStep:
        """Adjust ``held`` using past step ratios and flat-tail acceleration.

        ``held`` is either the gradient pass's ``likelihood`` step or a Hessian-pass
        step. A gradient-only step no longer than ``least`` is zeroed so the trial
        reuses the accepted fit. Along an axis where successive Newton steps fail to
        contract (as on an exponential tail ``exp(-t)`` approaching a limit), the step
        doubles the previous taken step, capped where the local standard-error length
        reaches ``_LEAST_STEP``.
        """
        if held is likelihood and held.length <= self.least:
            self.last = None
            return replace(held, step=np.zeros_like(held.step))
        step, now = (np.linalg.solve(held.axes, x.step) for x in (held, likelihood))
        if held is not likelihood:
            self.ratio = np.where(step * now > 0.0, step / np.where(now == 0.0, 1.0, now), 1.0)
        elif self.ratio is not None:
            step = np.clip(self.ratio * now, -_LONGEST_STEP, _LONGEST_STEP)
        if self.last is not None and held.length > _LEAST_STEP:
            before, taken = (np.linalg.solve(held.axes, x) for x in self.last)
            tail = (now * before > _SHRINKS * before**2) & (step * taken > 0.0)
            enough = 2.0 * np.log(held.length / _LEAST_STEP) + _LONGEST_STEP
            longer = np.sign(step) * np.maximum(
                np.abs(step), np.minimum(2.0 * np.abs(taken), enough)
            )
            step = np.where(tail, longer, step)
        self.last = None
        return replace(held, step=held.axes @ step)


def least_held_step(tolerance: float) -> float:
    """Return the minimum held-coefficient step (in local standard errors) for ``tolerance``."""
    return _LEAST_STEP * min(1.0, tolerance / DistributionalEFSConfig.tolerance)


def determinant_inverse(layout: StackedLayout, fit: DenseSolverResult) -> Matrix:
    """Return the inverse of the penalised Hessian over integrated coefficients only, zero on held columns."""
    inverse: Matrix = fit.terminal_pseudo_inverse()
    return without(inverse, np.array(layout.held)) if layout.held else inverse


def held_response(
    layout: StackedLayout, fit: DenseSolverResult, inverse: Matrix
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return ``(directions, score, curvature)`` for the layout's held coefficients.

    ``directions`` holds ``(db/dt, I)`` by column using the determinant inverse
    ``inverse``; ``score`` is the total score of the penalised log-likelihood
    along ``directions`` (including any residual score on integrated coefficients);
    ``curvature`` is the symmetric Schur-complement curvature in the held block.
    """
    held = list(layout.held)
    if not held:
        return np.zeros((layout.n_coefficients, 0)), np.zeros(0), np.zeros((0, 0))
    score, columns = fit.held or (np.zeros(len(held)), fit.terminal_data_curvature[:, held])
    across = np.array(columns)
    across[held] = 0.0
    directions = -(inverse @ across)
    directions[held, np.arange(len(held))] = 1.0
    curvature = columns[held] + across.T @ directions
    score = score + directions.T @ fit.terminal_score
    return directions, score, 0.5 * (curvature + curvature.T)


def slopes_left(
    family: DistributionalFamily, layout: StackedLayout, fit: DenseSolverResult
) -> tuple[float, ...]:
    """Return terminal ``held_slopes`` for ``fit``, marking unbounded limit columns as ``nan``.

    For an interior held coefficient, records its raw penalised-likelihood score so
    that refitting with the tilted objective keeps ``fit`` stationary. For a
    parameter with no finite upper support bound, marks a column ``nan`` when its
    uncentred or centred unit-link information falls below ``_NO_INFORMATION``, or
    for an intercept when its residual variance at both zero inputs and input means
    exceeds ``1 / _NO_INFORMATION``. Bounded-support parameters rely on wall checks
    and are never marked ``nan``.
    """
    _, _, curvature = held_response(layout, fit, determinant_inverse(layout, fit))
    slopes = fit.terminal_score[list(layout.held)] if fit.held is None else fit.held[0]
    moves = layout.held_moves
    assert moves is not None
    # A column's own diagonal sees only its rows; the centred move also sees the intercept's rows.
    own = np.diag(curvature) * np.diag(moves) ** 2
    at_limit = np.minimum(own, np.diag(moves.T @ curvature @ moves)) < _NO_INFORMATION
    # A factor's reference level has no indicator column, so its loss shows up in intercept variance.
    seen = ~at_limit
    variance = np.linalg.pinv(curvature * np.outer(seen, seen), hermitian=True)
    at_means = np.linalg.solve(moves, np.linalg.solve(moves, variance).T)
    unknown = np.minimum(np.diag(variance), np.diag(at_means)) * _NO_INFORMATION > 1.0
    at_limit |= unknown & np.isin(
        layout.held, [state.intercept_index for state in layout.predictors]
    )
    for state, parameter in zip(layout.predictors, family.parameters, strict=True):
        if parameter.support.upper is not None:
            columns = state.coefficient_slice
            at_limit &= [not columns.start <= at < columns.stop for at in layout.held]
    return tuple(np.where(at_limit, np.nan, slopes).tolist())


def held_step(
    layout: StackedLayout,
    directions: NDArray[np.float64],
    gradient: NDArray[np.float64],
    curvature: NDArray[np.float64],
    coupling: NDArray[np.float64],
) -> HeldStep:
    """Build a ``HeldStep`` from criterion ``gradient``, ``curvature`` and smoothing ``coupling``.

    Eigendecomposes ``curvature`` in the scaled ``held_moves`` coordinates and drops
    numerically zero directions. Along negative-curvature axes the step descends
    ``gradient`` without coupling to the smoothing parameters ``rho``.
    """
    moves = layout.held_moves
    assert moves is not None
    values, vectors = np.linalg.eigh(moves.T @ curvature @ moves)
    # Drop collinear or zero-curvature directions so they take no step.
    seen = np.abs(values) > len(values) * np.finfo(np.float64).eps * np.max(np.abs(values))
    values, axes = np.where(seen, values, np.inf), moves @ vectors
    along, sizes = axes.T @ gradient, np.abs(values)
    with np.errstate(divide="ignore", invalid="ignore"):
        steps = np.where(along == 0.0, 0.0, -along / sizes)
        length = float(np.sqrt(np.sum(np.where(along == 0.0, 0.0, along**2 / sizes))))
    step = axes @ np.clip(steps, -_LONGEST_STEP, _LONGEST_STEP)
    response = -(axes / np.where(values > 0.0, values, np.inf)) @ (axes.T @ coupling.T)
    reduction = -coupling @ response
    return HeldStep(
        axes, directions, step, response, gradient, length, 0.5 * (reduction + reduction.T)
    )


__all__ = [
    "HeldPace",
    "HeldStep",
    "determinant_inverse",
    "held_response",
    "held_step",
    "least_held_step",
    "slopes_left",
]
