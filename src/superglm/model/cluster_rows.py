"""NEON: ``SuperGLM``'s coefficient fit at given smoothing, as the ``cluster=`` search asks for it.

``Rows`` fits the penalised mode and builds its ``Mode``; ``start_of`` and ``adopted`` read the
search's start from a ``REMLResult`` and write its answer back.

Not here: the search (``model.cluster_search``) and the fitted mode (``reml.cluster_mode``).
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._lambda_box import LAMBDA_FLOOR, LambdaBox
from superglm.distributions import scale_is_known
from superglm.group_matrix import CategoricalGroupMatrix, DesignMatrix
from superglm.model.cluster_search import STRAIGHT, Found, Start, inside_columns
from superglm.reml.cluster_mode import Mode, has_levels
from superglm.reml.cluster_noise import Clusters
from superglm.reml.penalty_algebra import build_penalty_matrix, penalty_component_dense_matrix
from superglm.solvers.centered_system import _FisherDataReuse, _InitialDataReuse
from superglm.solvers.dispersion import dispersion_likelihood_size, model_weight_semantics
from superglm.solvers.irls_direct import fit_irls_direct
from superglm.solvers.mode_score import (
    centred_warm_start,
    linear_predictor,
    mode_certification_bar,
)


@dataclass(frozen=True)
class Rows:
    """Fixed inputs and reuse caches shared across fixed-smoothing coefficient fits."""

    model: Any
    design: DesignMatrix
    y: NDArray[np.float64]
    weights: NDArray[np.float64]
    offset: NDArray[np.float64] | None
    distribution: Any
    link: Any
    groups: list
    penalties: list
    weight_semantics: str
    bar: float
    pirls_tol: float
    max_pirls_iter: int
    #: Cached data cross-products, reused while working weights are bit-for-bit identical.
    kept: _FisherDataReuse = field(default_factory=_FisherDataReuse)
    begun: _InitialDataReuse = field(default_factory=_InitialDataReuse)
    levels_kept: dict = field(default_factory=dict)

    @classmethod
    def of(
        cls, model, y, weights, offset, penalties, *, reml_tol=None, pirls_tol, max_pirls_iter
    ) -> Rows:
        """NEON: ``Rows`` of a ``SuperGLM`` whose design is built, on its solver's rows."""
        return cls(
            model,
            model._dm,
            np.asarray(y, dtype=np.float64),
            np.asarray(weights, dtype=np.float64),
            offset,
            model._distribution,
            model._link,
            model._groups,
            list(penalties),
            model_weight_semantics(model),
            mode_certification_bar(reml_tol),
            pirls_tol,
            max_pirls_iter,
        )

    def fit(self, lambdas: Mapping[str, float], near) -> tuple[Any, Mode]:
        """Fit the penalised mode at ``lambdas`` from ``near`` and return ``(result, Mode)``."""
        cache: dict[str, Any] = {}
        beside = has_levels(self.design)
        solved = fit_irls_direct(
            X=self.design,
            y=self.y,
            weights=self.weights,
            family=self.distribution,
            link=self.link,
            groups=self.groups,
            lambda2=dict(lambdas),
            offset=self.offset,
            reml_penalties=self.penalties,
            beta_init=near.beta,
            intercept_init=float(near.intercept),
            _centred_init=centred_warm_start(near),
            max_iter=self.max_pirls_iter,
            tol=self.pirls_tol,
            convergence="mode_score",
            _mode_bar=self.bar,
            return_xtwx=True,
            cache_out=cache,
            compute_rank_info=False,
            # Beside a random effect Mode builds its own sums; otherwise it uses the solver inverse.
            direct_solve="auto" if beside else "gram",
            separation="record",
            weight_semantics=self.weight_semantics,
            _fisher_data_reuse=self.kept,
            _initial_data_reuse=self.begun,
            # No downstream reader here needs compensated centred-intercept accuracy.
            _compensate_centred_intercept=False,
        )
        mode = self._mode(lambdas, solved[0], None if beside else solved[1], cache)
        return solved[0], mode.without(self.unseen(mode))

    @cached_property
    def _sizes(self) -> list[tuple[slice, float]]:
        """Return ``(slice, penalty_trace)`` in ``(intercept, slopes)`` for each curve component."""
        found = []
        for each in self.penalties:
            matrix = self.design.group_matrices[each.group_index]
            if not isinstance(matrix, CategoricalGroupMatrix):
                size = float(np.trace(penalty_component_dense_matrix(each, matrix)))
                found.append((slice(1 + each.group_sl.start, 1 + each.group_sl.stop), size))
        return found

    def unseen(self, mode: Mode) -> NDArray[np.bool_]:
        """Flag columns of ``(intercept, slopes)`` belonging to curves with no real data variation.

        A curve on a constant column (or crossed with a constant number) is straight even at
        ``LAMBDA_FLOOR``; excluding its columns stops floating-point rounding from driving the
        shared-noise step.
        """
        spread = mode.spread
        rows = dispersion_likelihood_size(self.weights, weight_semantics=self.weight_semantics)
        found, unit = np.zeros(len(spread), dtype=bool), spread[0] / rows
        for at, size in self._sizes:
            found[at] |= np.sum(spread[at]) <= STRAIGHT * LAMBDA_FLOOR * unit * size
        return found

    def inside(self, clusters: Clusters) -> NDArray[np.bool_]:
        """NEON: ``inside_columns`` of the design, over ``(intercept, slopes)``."""
        return inside_columns(self.design, self.groups, clusters)

    def reml_dispersion(self, start: Start, mode: Mode) -> float:
        """Return the dispersion REML used at ``start``, or ``mode.phi`` if none applies."""
        from superglm.model.reml_finalize import profiled_likelihood_scale

        if scale_is_known(self.distribution):
            return mode.phi
        found, _ = profiled_likelihood_scale(
            self.model,
            y=self.y,
            sample_weight=self.weights,
            lambdas=start.lambdas,
            reml_penalties=self.penalties,
            pirls_result=start.fit,
        )
        return mode.phi if found is None else float(found)

    def _mode(self, lambdas, result, slopes, cache) -> Mode:
        """Build a ``Mode`` from the solved fit.

        Uses the solver inverse ``slopes``, or solves out the widest random effect when ``None``.
        """
        width = 1 + int(self.design.p)
        penalty = np.zeros((width, width))
        penalty[1:, 1:] = build_penalty_matrix(
            list(self.design.group_matrices),
            self.groups,
            dict(lambdas),
            width - 1,
            reml_penalties=self.penalties,
        )
        score, curvature = _score_and_curvature(self, result)
        phi = 1.0 if scale_is_known(self.distribution) else float(result.phi)
        beta = np.asarray(result.beta, dtype=np.float64)
        if slopes is None:
            return Mode.beside_levels(
                self.design, score, curvature, beta, penalty, phi, self.levels_kept
            )
        inverse, data = np.zeros((2, width, width))
        inverse[0, 0], data[0, 0] = 1.0 / float(cache["sum_W"]), float(cache["sum_W"])
        inverse[1:, 1:], data[1:, 1:] = slopes, cache["centered_XtWX"]
        centre = cache["centre_pair"]
        return Mode.solved(self.design, centre, score, curvature, beta, inverse, data, penalty, phi)


def _score_and_curvature(rows: Rows, result) -> tuple[NDArray, NDArray]:
    """Compute per-row weighted score and Fisher curvature, zeroing zero-weight rows."""
    from superglm._family_link import working_mean
    from superglm.inference.sandwich import _observed_score_and_curvature
    from superglm.solvers.irls_state import working_eta
    from superglm.solvers.working_rows import fisher_working_weights

    raw = linear_predictor(rows.design, result, rows.offset)
    eta = working_eta(rows.distribution, rows.link, raw, rows.weights)
    mu = np.asarray(working_mean(rows.distribution, rows.link, eta), dtype=np.float64)
    curvature = fisher_working_weights(
        distribution=rows.distribution, link=rows.link, mu=mu, eta=eta, sample_weight=rows.weights
    )
    unit = _observed_score_and_curvature(rows.distribution, rows.link, rows.y, mu, eta)
    if unit is None:
        slope = np.asarray(rows.link.deriv_inverse(eta), dtype=np.float64)
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            each = (rows.y - mu) * slope / np.asarray(rows.distribution.variance(mu))
    else:
        each = unit[0]
    on = (rows.weights > 0.0) & (curvature > 0.0)
    return np.where(on, rows.weights * each, 0.0), np.where(on, curvature, 0.0)


def start_of(best, estimated: Set[str]) -> Start:
    """NEON: where a ``SuperGLM``'s search starts, from its ``REMLResult`` ``best``."""
    box = best.lambda_box if isinstance(best.lambda_box, LambdaBox) else LambdaBox()
    return Start(best.lambdas, best.pirls_result, estimated, best.converged, box)


def adopted(best, found: Found, profile: dict):
    """NEON: ``SuperGLM``'s ``REMLResult`` ``best`` moved to where the search stopped.

    Records step count and settlement status in ``profile``; a search that did not settle marks
    the result unconverged.
    """
    profile["shared_noise_steps"], profile["shared_noise_settled"] = found.steps, found.settled
    return replace(
        best,
        lambdas=found.lambdas,
        pirls_result=found.fit,
        converged=bool(best.converged) and found.settled,
        lambda_history=[*(best.lambda_history or ()), dict(found.lambdas)],
        termination_reason="shared_noise_settled" if found.settled else "shared_noise_unsettled",
        bound_pressure=(),
        objective=None,
        stop_evidence=None,
    )
