"""Fixed-smoothing coefficient refits for ``SuperGLM`` under ``cluster=``.

``Rows`` implements ``cluster_search.Refits`` by solving the penalised mode and building its
``Mode``; ``start_of`` and ``adopted`` convert between ``SuperGLM``'s ``REMLResult`` and the
search's ``Start`` and ``Found`` values.

Not here: the shared smoothing search (``model.cluster_search``) and the fitted mode
(``reml.cluster_mode``).
"""

from __future__ import annotations

from collections.abc import Mapping, Set
from dataclasses import dataclass, field, replace
from functools import cached_property
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm._lambda_box import LambdaBox
from superglm.distributions import scale_is_known
from superglm.features._spline_penalties import knot_stiffness
from superglm.group_matrix import DesignMatrix
from superglm.model.cluster_search import (
    Found,
    Start,
    inside_columns,
    penalty_sizes,
    unseen_columns,
)
from superglm.reml.cluster_levels import wide_terms
from superglm.reml.cluster_mode import Mode
from superglm.reml.cluster_noise import Clusters
from superglm.reml.penalty_algebra import build_penalty_matrix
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
        """Build ``Rows`` from a ``SuperGLM`` with a compiled design on its solver rows."""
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
        beside = bool(self._wide)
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
            # Beside solved-out levels Mode builds its own sums; solver inverse is a fallback.
            direct_solve="auto" if beside else "gram",
            separation="record",
            weight_semantics=self.weight_semantics,
            _fisher_data_reuse=self.kept,
            _initial_data_reuse=self.begun,
            # No downstream reader here needs compensated centred-intercept accuracy.
            _compensate_centred_intercept=False,
        )
        mode = self._mode(lambdas, *solved[:2], cache, beside)
        if mode is None:
            # Drop the rejected factor and clear all reuse caches so the retry starts clean.
            self._wide.pop(0)
            self.kept.clear()
            self.levels_kept.clear()
            self.begun.base = self.begun.latest = None
            return self.fit(lambdas, near)
        return solved[0], mode.without(self.unseen(mode))

    @cached_property
    def _wide(self) -> list[int]:
        """Candidate term indices to solve out (rejected factors are popped by ``fit``)."""
        return wide_terms(self.design)

    def published(self, near, clusters: Clusters) -> None:
        """Return ``None`` because every ``Rows.fit`` solve is already a complete published fit."""

    @cached_property
    def _sizes(self) -> list[tuple[slice, float]]:
        return penalty_sizes(self.design, self.penalties)

    def unseen(self, mode: Mode) -> NDArray[np.bool_]:
        """Flag columns of curves with no real data variation using ``unseen_columns``."""
        spread = mode.spread
        rows = dispersion_likelihood_size(self.weights, weight_semantics=self.weight_semantics)
        unit, specs = np.full(len(spread), spread[0] / rows), self.model._specs
        # Match the search box floor, using each curve's own knot stiffness.
        for group in self.groups:
            own = specs.get(group.feature_name)
            unit[1:][group.sl] /= knot_stiffness(specs.values() if own is None else [own])
        return unseen_columns(spread, self._sizes, unit)

    def inside(self, clusters: Clusters) -> NDArray[np.bool_]:
        """Flag single-cluster level columns in ``(intercept, slopes)`` via ``inside_columns``."""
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

    def _mode(self, lambdas, result, slopes, cache, beside: bool) -> Mode | None:
        """Build a ``Mode`` from the solved fit.

        When ``beside`` is true, solves out the levels of the first of ``_wide`` (passing
        ``slopes`` as a fallback inverse block if rounding drops a direction) and returns ``None``
        where other columns repeat them; otherwise uses ``slopes`` directly.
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
        if beside:
            dense = isinstance(slopes, np.ndarray)
            block = (lambda at: slopes[np.ix_(at, at)]) if dense else slopes.selected_inverse_block
            own = score, curvature, beta, penalty, phi, self.levels_kept, block
            return Mode.beside_levels(self.design, self._wide[0], *own)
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
    """Build a ``Start`` state for ``cluster_search.settle`` from ``SuperGLM``'s ``REMLResult``."""
    box = best.lambda_box if isinstance(best.lambda_box, LambdaBox) else LambdaBox()
    return Start(best.lambdas, best.pirls_result, estimated, best.converged, box)


def adopted(best, found: Found, profile: dict):
    """Return ``best`` updated with the smoothing parameters and terminal fit in ``found``.

    Records step count and settlement status in ``profile``; an unsettled search marks the result
    unconverged.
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
