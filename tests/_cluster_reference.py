"""Dense reference implementations of ``cluster=`` noise, equal clusters and covariances.

Shares no implementation with ``superglm.reml.cluster_noise``; intended only for small test
fixtures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def components(model):
    """Yield ``(name, slice, unscaled_penalty, smoothing_lambda)`` for each smoothing component."""
    for part in model._reml_penalties:
        columns = part.group_sl
        width = columns.stop - columns.start
        penalty = np.eye(width) if part.omega_ssp is None else np.asarray(part.omega_ssp)
        yield part.name, columns, penalty, model._reml_lambdas[part.name]


def _overlap(days, horizon, run, step):
    """Return the run sums' covariance in a series of ``days`` overlapping responses."""
    lag = np.abs(np.subtract.outer(np.arange(days), np.arange(days)))
    first = np.arange(0, days - run + 1, step)
    runs = (np.arange(days) >= first[:, None]) & (np.arange(days) < first[:, None] + run)
    return runs @ np.maximum(1 - lag / horizon, 0) @ runs.T


class Dense:
    """Dense Gaussian or Poisson fit state with cluster sums and leave-out covariances.

    ``Z`` holds the centred design rows with the intercept first, ``H`` their curvature Gram,
    ``S`` the total smoothing penalty, ``B = (H + S)^-1``, and ``phi`` the Pearson dispersion
    (1 for Poisson). ``Hg`` and ``sg`` hold each cluster's curvature and score sums, or those of
    each run of ``2 * horizon`` labels under overlap.
    """

    def __init__(self, model, label, y, weights, horizon=1, offset=0.0):
        self.raw = raw = np.asarray(model._dm.toarray())
        fit = model._solver_pirls_result()
        poisson = type(model._distribution).__name__ == "Poisson"
        mu = fit.intercept + raw @ fit.beta + offset
        mu = np.exp(mu) if poisson else mu
        self.curvature = weights * (mu if poisson else 1.0)
        self.score = weights * (y - mu)
        self.centre = self.curvature @ raw / self.curvature.sum()
        self.Z = np.column_stack([np.ones(len(y)), raw - self.centre])
        self.H = self.Z.T @ (self.curvature[:, None] * self.Z)
        self.S = np.zeros_like(self.H)
        self.parts = list(components(model))
        for _, columns, penalty, weight in self.parts:
            at = slice(1 + columns.start, 1 + columns.stop)
            self.S[at, at] += weight * penalty
        self.B = np.linalg.inv(self.H + self.S)
        left = (weights > 0).sum() - np.trace(self.B @ self.H)
        self.phi = 1.0 if poisson else self.score @ (y - mu) / left

        labels = np.unique(label[weights > 0])
        each = [(label == one) & (weights > 0) for one in labels]
        Hg = [self.Z[on].T @ (self.curvature[on, None] * self.Z[on]) for on in each]
        sg = [self.Z[on].T @ self.score[on] for on in each]
        self._in_runs(Hg, sg, horizon)

    def _in_runs(self, Hg, sg, horizon):
        """Keep the clusters' curvature and score sums, or those of each run under overlap."""
        self.share = self.cover = self.alike = run = 1
        count = len(Hg)
        if horizon > 1:
            run = 2 * horizon
            step = max(run // 7, 1)  # Runs start at sevenths of their length.
            assert run % step == 0
            self.cover, ends = run // step, range(step, count + run, step)
            spans = [range(max(0, end - run), min(count, end)) for end in ends]
            Hg = [sum(Hg[i] for i in span) for span in spans]
            sg = [sum(sg[i] for i in span) for span in spans]
            lag = np.arange(1, horizon) / horizon
            long_run = 1 + 2 * np.sum(1 - lag)
            self.share = self.cover * (1 + 2 * np.sum((1 - lag) * (1 - lag / 2))) / long_run
            # Overlapping runs tell as much as fewer apart: by their squared correlations with one.
            sums = _overlap(6 * run, horizon, run, step)
            self.alike = np.sum((sums[len(sums) // 2] / sums[0, 0]) ** 2)
        self.Hg, self.sg, self.left = Hg, sg, 1 - run / count

    def judged(self, root):
        """Return noise factor, equal clusters and absorbed share for directions ``root``."""
        U = self.B @ root.T
        carried = np.array([np.trace(U.T @ h @ U) for h in self.Hg])
        gone = np.array([np.trace(U.T @ h @ self.B @ h @ U) for h in self.Hg])
        expected = (carried.sum() - gone.sum()) / self.cover
        shown = sum(np.sum((U.T @ s) ** 2) for s in self.sg) / (self.phi * self.share)
        equal = min(a.sum() ** 2 / (a @ a) for a in (carried, carried - gone)) / self.alike
        told = equal if equal >= 2 else 0.0
        factor = (1 + told * shown / expected) / (1 + told)
        return factor, equal, gone.sum() / carried.sum()

    def root(self, columns, penalty):
        """Return ``D`` with ``D'D = penalty``, over ``(intercept, slopes)``."""
        values, axes = np.linalg.eigh(penalty)
        on = values > 1e-9 * values[-1]
        root = np.zeros((on.sum(), len(self.B)))
        root[:, 1 + columns.start : 1 + columns.stop] = (axes[:, on] * np.sqrt(values[on])).T
        return root

    def left_out(self):
        """Return the covariance from leaving out each cluster, or each run, in full."""
        moved = [np.linalg.solve(self.H + self.S - h, s) for h, s in zip(self.Hg, self.sg)]
        return self.left * sum(np.outer(v, v) for v in moved) / self.share

    def behind(self, rows):
        """Return the equal clusters behind the mean at each of ``rows``, by the clusters' shares."""
        shares = np.abs([rows @ self.B @ h[:, 0] for h in self.Hg]) / self.cover
        squares = np.sum(shares**2, axis=0)
        found = [np.sum(shares, axis=0) / squares, squares**2 / np.sum(shares**4, axis=0)]
        return np.max(found, axis=0) / self.alike


def beside_a_copy(gap, *, clusters=40, rows=30):
    """Return ``(frame, y)`` where ``near = x + gap * u``, with noise that clusters share.

    ``(x, near)`` and ``(x, u)`` span the same columns, so the coefficient of ``near`` and its
    error are those of ``u`` over ``gap``. Every cluster has the same values of ``x``.
    """
    rng, n = np.random.default_rng(0), clusters * rows
    group, x = np.repeat(np.arange(clusters), rows), np.tile(np.linspace(-1, 1, rows), clusters)
    u = rng.normal(size=n)
    frame = pd.DataFrame({"group": group, "x": x, "near": x + gap * u, "u": u})
    y = 0.5 * x + 0.3 * u + 0.4 * rng.normal(size=clusters)[group] + rng.normal(size=n)
    return frame, y
