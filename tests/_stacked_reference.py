"""Test reference helpers for multi-predictor ``cluster=`` measurement and smoothing search.

``StackedFit`` wraps a fitted ``SuperLSS`` as a ``cluster_search.Refits`` provider, while
``Stacked`` builds dense per-cluster score and curvature sums directly from uncentred design rows
and ``K x K`` row curvatures without pseudo-row factorisation.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import numpy as np

from superglm.distributional.layout import predictor_values
from superglm.distributional.results.iteration import DistributionalEFSConfig
from superglm.distributional.results.solver import DenseSolverConfig
from superglm.distributional.smoothing.loop import fit_distributional_efs
from superglm.distributional.solver.derivatives import (
    cluster_curvature,
    transform_natural_derivatives,
)
from superglm.distributional.solver.packing import packed_pairs
from superglm.reml.stacked_rows import stacked_mode
from superglm.types import LambdaPolicy
from tests._cluster_reference import Dense


class StackedFit:
    """``cluster_search.Refits`` adapter around a fitted ``SuperLSS``, keyed by coefficients."""

    def __init__(self, model):
        inner = model._model
        self.layout, self.family = inner.layout, inner.family
        rows = inner.fit_state.retained_rows
        self.y = rows.response
        self.plan = self.family.bind_likelihood(self.y, rows.likelihood_weights, rows.observation)
        self.compiled = [each.compiled for each in inner.fit_state.compiled_predictors]
        self.links = [state.link for state in self.layout.predictors]
        self.penalties = list(self.layout.penalties)
        matrices = [m for state in self.layout.predictors for m in state.design.group_matrices]
        self.design = SimpleNamespace(group_matrices=tuple(matrices))
        self.beta = np.array(inner.result.coefficients, dtype=float)
        self.lambdas = {name: float(inner.lambdas[name]) for name in self.layout.penalty_names}

    def rows_at(self, beta, observed=False):
        """Return ``(score, packed curvature)`` per row at ``beta``.

        Returns ``cluster_curvature`` by default, or raw observed curvature when ``observed=True``.
        """
        eta = np.column_stack(
            [
                predictor_values(state, beta[state.coefficient_slice]) + state.offset
                for state in self.layout.predictors
            ]
        )
        theta = np.column_stack([link.inverse(e) for link, e in zip(self.links, eta.T)])
        value = self.family.evaluate_natural(self.y, theta, self.plan, derivative_order=2)
        found = transform_natural_derivatives(value, eta, self.links)
        if observed:
            return found.score_eta, found.curvature_packed
        return found.score_eta, cluster_curvature(
            self.family, self.plan, found, theta, eta, self.links
        )

    def mode(self, beta, lambdas):
        penalty = self.layout.penalty_matrix(lambdas)
        return stacked_mode(self.layout, *self.rows_at(beta), beta, penalty)

    def fit(self, lambdas, near):
        """Refit at ``lambdas`` with every smoothing parameter fixed, as ``fit_reml`` closes."""
        lambdas = {name: float(value) for name, value in lambdas.items()}
        fixed = [
            replace(part, lambda_policy=LambdaPolicy.fixed(lambdas[part.name]))
            for part in self.penalties
        ]
        layout = replace(
            self.layout,
            penalties=tuple(fixed),
            held_slopes=None,
            held_bend=None,
            lost=None,
            informed=None,
        )
        found = fit_distributional_efs(
            self.family,
            layout,
            self.y,
            self.plan,
            lambdas=lambdas,
            initial=np.array(near),
            solver_config=DenseSolverConfig(),
            efs_config=DistributionalEFSConfig(outer="efs+finish"),
        )
        beta = np.array(found.terminal_fit.coefficients, dtype=float)
        return beta, self.mode(beta, lambdas)

    def published(self, near, clusters):
        """Return ``None`` because ``fit`` already runs a fully closed solve."""

    def unseen(self, mode):
        return np.zeros(1 + self.layout.n_coefficients, dtype=bool)

    inside = unseen

    def reml_dispersion(self, start, mode):
        return mode.phi


class Stacked(Dense):
    """Dense multi-predictor cluster reference over uncentred stacked layout coefficients."""

    def __init__(self, fit: StackedFit, beta, lambdas, label, horizon=1, observed=False):
        layout = fit.layout
        score, packed = fit.rows_at(beta, observed)
        count, width = score.shape
        curvature = np.empty((count, width, width))
        for at, (a, b) in enumerate(packed_pairs(width)):
            curvature[:, a, b] = curvature[:, b, a] = packed[:, at]
        rows = np.zeros((count, width, layout.n_coefficients))
        for k, state in enumerate(layout.predictors):
            columns = np.ones((count, int(state.intercept_index is not None)))
            if state.design.p:
                columns = np.hstack([columns, state.design.toarray()])
            rows[:, k, state.coefficient_slice] = columns
        on = [label == one for one in np.unique(label)]
        Hg = [
            np.einsum("ika,ikl,ilb->ab", rows[at], curvature[at], rows[at], optimize=True)
            for at in on
        ]
        sg = [np.einsum("ika,ik->a", rows[at], score[at]) for at in on]
        self.H, self.S = sum(Hg), layout.penalty_matrix(lambdas)
        scale = 1.0 / np.sqrt(np.diag(self.H + self.S))
        self.B = scale[:, None] * np.linalg.inv(scale[:, None] * (self.H + self.S) * scale) * scale
        self.phi = 1.0
        self._in_runs(Hg, sg, horizon)
        # The map from the mode's coefficients, whose intercepts are at each predictor's means.
        self.raw = np.eye(layout.n_coefficients)
        for k, state in enumerate(layout.predictors):
            own, at = curvature[:, k, k], state.coefficient_slice
            if state.intercept_index is not None:
                centre = own @ rows[:, k, at][:, 1:] / own.sum()
                self.raw[at.start, at.start + 1 : at.stop] = -centre

    def root(self, part):
        """Return ``D`` with ``D'D`` the unscaled penalty of ``part``, over the coefficients."""
        width = part.group_sl.stop - part.group_sl.start
        penalty = np.eye(width) if part.omega_ssp is None else np.asarray(part.omega_ssp)
        values, axes = np.linalg.eigh(penalty)
        on = values > 1e-9 * values[-1]
        root = np.zeros((on.sum(), len(self.B)))
        root[:, part.group_sl] = (axes[:, on] * np.sqrt(values[on])).T
        return root
