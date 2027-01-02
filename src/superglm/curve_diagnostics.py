"""Post-fit curve-size diagnostics for smooth terms, and refit checks for curves left straight.

Entry points :func:`glm_curve_check` and :func:`lss_curve_check` build the table
behind ``SuperGLM.curve_check`` and ``SuperLSS.curve_check``. Internally,
``_GlmRows`` and ``_LssRows`` re-read a fitted model's rows at a shifted linear
predictor; ``_Curve`` aggregates each curve onto column cells; ``_Basis`` solves
a candidate basis with smoothing and shape rules; and ``_Prices`` / ``_check``
evaluate candidate remedies and iterate the chosen one to a fixed point.

Method: each row contributes its log-likelihood score and working information
(Fisher expected information where available, observed negative Hessian
otherwise) at the fit. For a curve, rows are summed by cell (the fit's bins, or
up to 1,024 bins for an unbinned fit or a finely binned fit). The curve is
re-solved on each candidate basis holding the rest of the model fixed, except
the intercept and the single categorical factor most tied to the column, which
are profiled out. For a candidate with score vector $u$, information matrix $A$,
solution $g$, empirical score-total covariance $M$ and penalised inverse
$T T^\\top$, the deviance saved on as many new rows is estimated by
$2 u^\\top g - g^\\top A g - 2 \\operatorname{tr}(T^\\top M T)$; the reported
saving is the difference against the fitted curve, with standard error from
Bellec & Zhang (2021), *Second-order Stein: SURE for SURE and other applications
in high-dimensional inference*, *Ann. Statist.* 49(4), 1864–1903
(arXiv:1811.04121), eq. (3.17). Smoothing parameters are re-selected by the
fit's own criterion (REML/LAML or NCV), or kept as given when fixed. Under
fit-time shape rules, degrees of freedom follow the active constraint face
(Meyer & Woodroofe 2000, *Ann. Statist.* 28(4), 1083–1104). Values held off the
curve are found by studentised residuals so that a single displaced value always
ranks largest even after pulling the curve towards itself (Insolia et al. 2020,
arXiv:2007.06114, sec. 2, after Atkinson 1985). All of those run without
refitting. In a converged ``SuperLSS`` REML fit without fit-time ``cluster=`` or an
estimated ``change_point()``,
a curve with one estimated smoothing penalty and no shape rule that came out
straight (under one degree of freedom beyond its smoothing penalty's null space)
is also priced on its own basis at the lowest LAML minimum (Welham & Thompson
2009, *Comput. Statist. Data Anal.* 53(4)); only if the settled saving clears
the thresholds does a confirming refit from that smoothing parameter run,
leaving the fitted estimates unchanged.

Not here: step changes (``.jump(at=)``), basis sizes inside interactions, and
refits to price candidate basis sizes or held-off values (only the straight-curve
check in ``SuperLSS`` confirms by refitting).
"""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cache, cached_property
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
import scipy.linalg
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._blas_threads import solver_blas_threads
from superglm._group_matrix._group_matrix_bins import discretize_positive_support
from superglm._group_matrix._group_matrix_core import CategoricalGroupMatrix
from superglm.dm_builder import knot_geometry_weight, resolve_discrete_n_bins
from superglm.features._spline_knots import QUANTILE_STRATEGIES
from superglm.features._spline_ranges import _REML_RANK_THRESHOLD
from superglm.features.constraint import rules_of
from superglm.features.factor_smooth import FactorSmooth
from superglm.features.interaction import SplineCategorical, TensorInteraction
from superglm.features.missing import reads_average
from superglm.features.ordered_categorical import _spline_kind_name
from superglm.features.random_effect import RandomEffect
from superglm.features.rebuild import (
    even_knots_only,
    interaction_users,
    respaced_spline,
    stated_knots,
)
from superglm.features.spline import CardinalCRSpline, _SplineBase, n_knots_from_k
from superglm.inference._sandwich_core import normalize_clusters, retained_clusters
from superglm.links import IdentityLink, is_multiplicative

#: Minimum saving in standard errors required before reporting a change in ``try``.
_ERRORS = 2.0
#: Minimum saving in dispersion units required before reporting a change.
_DISPERSIONS = 10.0
#: Minimum saving as a share of model deviance (or likelihood row count in SuperLSS).
_DEVIANCE_SHARE = 1e-4
#: Studentised-residual cutoff for a value that stands apart from the fitted curve.
_APART = 4.0
#: Minimum share of a cell's own information retained after curve leverage; prevents division by rounding noise.
_FOLLOWED = 1e-4
#: Within a selection round, keep values whose squared residual reaches this share of the farthest value's.
_ROUND = 0.1
#: Prefer holding values off the curve when they save at least this share of the chosen basis size's saving.
_VALUES_SHARE = 0.8
#: Choose the smallest basis size saving at least this share of the best candidate size's saving.
_NEAR_BEST = 0.9
#: Report the random-levels note when per-value random levels beat the best smooth-majority remedy by this factor.
#: A remedy leaves most values on one curve when four distinct values cover each held-off value or each three functions.
_LEVELS_SHARE = 1.2
_FEW = 4
_TEMPERED = "quantile_tempered"
#: Upper cap on candidate basis functions; compressed binned columns are further limited to one function per three bins.
_MOST_FUNCTIONS = 256
_BINS_PER_FUNCTION = 3
#: Maximum cell count used when aggregating an unbinned or finely binned column.
_CELLS = 1024
#: Minimum excess share of column variance explained beyond chance for a categorical factor to be profiled out.
_TIED = 0.01
#: Maximum (cell, factor-level) pair table size permitted when profiling a tied categorical factor.
_MOST_PAIRS = 1 << 20
#: Maximum row passes to settle a reported saving; settled once saving and standard error both move by less than
#: ``_SETTLED`` times the larger of the standard error and one dispersion.
_READINGS = 10
_SETTLED = 0.1
#: Maximum link-scale move per row pass on non-identity links, keeping sparse tails from diverging.
_STEP = 2.0
#: Number of rows aggregated per streaming block.
_BLOCK = 1 << 16
_TINY = np.finfo(np.float64).tiny

NOT_RETAINED = (
    "{0} discarded the design and response that curve_check() reads; "
    "{1} before calling curve_check()."
)
_LABELS_LOST = (
    "This model was fitted with cluster={!r}, and a restored model does not retain the training "
    "frame holding its labels. Pass cluster= with one label per fitted row{}."
)
_ONE_A_RUN = ", and give every run of {} consecutive labels one shared label (horizon={})"
EDITED = (
    "Model was edited by hand or rescored on other rows, so its scores are not those of a fit; "
    "refit before calling curve_check()."
)
SHRUNK = (
    "A selection penalty shrinks the larger curve too, which curve_check() cannot estimate; "
    "fit without a selection penalty, or call curve_check() on the model returned by "
    "refit_unpenalised()."
)
_REPAIRED = (
    "not checked: post-fit shape repair altered the curve after fitting; "
    "check the curve before repairing, or put the rule into the fit with Constraint.fit"
)
_STRAIGHT = "starting this curve at another smoothing value lowers the REML criterion by {:,.1f}"
_LEFT_OUT = "not checked: the fit left this curve flat"
_LEVELS_TERM = "not checked: random effect has no basis size to choose"
_INTERACTION = "not checked: curve sizes inside an interaction are not estimated"
_UNREAD = "not checked: saved fit keeps no spline basis to read; refit the model"
_LINKED = "not checked: a shape rule on this term constrains jumps, kinks or steps between levels"
_EXPLAINED = "not checked: a categorical factor already absorbs every value of this column"
_ORDERS = (
    "not checked: multiple penalty orders (m=) in SuperLSS can settle on different smoothing on "
    "refit; refit with a larger k to check"
)
_PLACES = (
    "values differ one by one: a random level per value would save {} {:,.0f}; if they are places "
    "or customers, add RandomEffect() on a copy of the column as text, beside the curve"
)
_OTHER = "{} instead would save {:,.0f} ± {:,.0f}"
_OFF_RULE = "values held off the curve do not follow its shape rule"
_FAR_OFF = (
    "new curve differs from the fitted curve by more than a factor of ten at {}: "
    "check its plot there after refitting"
)
_FAILED = "not checked: calculation failed"
_NO_SIZE = "no larger size to try"
_FEW_CLUSTERS = (
    "no estimate: the curve would use degrees of freedom for half the clusters or more, "
    "so the residuals cannot measure cluster noise"
)
_NOT_SETTLED = f"no estimate: the saving did not settle after {_READINGS} passes over the rows"
_PAIRS_FOLLOW = "changing this curve also changes its interactions (not included in saves)"
_ROWS_INDEPENDENT = (
    "fit held out rows via cv= or neighbours=, but this estimate treats rows as independent; "
    "pass cluster= to group them"
)


class _NotCheckedError(ValueError):
    """Reason a single curve cannot be checked, formatted directly into its ``note`` cell."""


# ── Row readers for fitted models ─────────────────────────────────


class _GlmRows:
    """Row-level scores, Fisher working weights and deviance for a fitted ``SuperGLM``."""

    def __init__(self, model: Any) -> None:
        from superglm.solvers.mode_score import linear_predictor

        self.family, self.link = model._distribution, model._link
        self.y = np.asarray(model._fit_data_guard.y_snapshot, dtype=np.float64)
        self.weight = np.asarray(model._fit_weights, dtype=np.float64)
        self.eta = np.asarray(
            linear_predictor(model._dm, model._solver_pirls_result(), model._fit_offset),
            dtype=np.float64,
        )

    def read(self, rows: slice, predictor: int = 0, shift: NDArray | None = None):
        """Return ``([(score, information)], deviance)`` for ``rows`` with optional predictor ``shift``."""
        from superglm.screening._pair_moments import working_score
        from superglm.solvers.irls_state import state_at
        from superglm.solvers.working_rows import fisher_working_weights

        y, weight, eta = self.y[rows], self.weight[rows], self.eta[rows]
        eta = eta if shift is None else eta + shift
        eta, mu, deviance = state_at(self.family, self.link, eta, y, weight)
        information = fisher_working_weights(
            distribution=self.family, link=self.link, mu=mu, eta=eta, sample_weight=weight
        )
        return [(working_score(y, mu, eta, weight, self.family, self.link), information)], deviance

    def beside(self, curve: _Curve, cells: NDArray, above: NDArray) -> list[str]:
        """Format each cell's weighted actual-to-expected ratio, or weighted mean residual on an identity link."""
        rows = np.flatnonzero(np.isin(curve.cell, cells))
        weight, at = self.weight[rows], curve.cell[rows]
        columns = weight * self.y[rows], weight * self.link.inverse(self.eta[rows]), weight
        actual, expected, total = (np.bincount(at, column)[cells] for column in columns)
        if isinstance(self.link, IdentityLink):
            return [f"{value:+.3g}" for value in (actual - expected) / total]
        return [f"{value:.2f}" for value in actual / expected]


class _LssRows:
    """Row-level scores, working information and ``-2 * log_likelihood`` for a fitted ``SuperLSS``.

    Uses expected Fisher information where the family provides it and observed
    negative Hessian otherwise (which may be negative on individual rows).
    """

    def __init__(self, fitted: Any) -> None:
        from superglm.distributional.family import expected_information_provider

        state = fitted.fit_state
        rows = state.retained_rows
        self.family = fitted.family
        self.y, self.eta, self.theta = rows.response, rows.fitted_eta, rows.fitted_parameters
        self.weight = rows.likelihood_weights.values
        self.links = [predictor.link for predictor in state.compiled_predictors]
        self.plan = self.family.bind_likelihood(
            rows.response, rows.likelihood_weights, rows.observation
        )
        self.expected = expected_information_provider(self.family, self.plan)

    def read(
        self, rows: slice | NDArray[np.intp], predictor: int = 0, shift: NDArray | None = None
    ):
        """Return ``([(score, information), ...], -2 * log_likelihood)`` with optional ``shift`` on ``predictor``."""
        from superglm.distributional.solver.packing import packed_pairs

        eta, theta = self.eta[rows], self.theta[rows]
        if shift is not None:
            eta, theta = eta.copy(), theta.copy()
            eta[:, predictor] += shift
            theta[:, predictor] = self.links[predictor].inverse(eta[:, predictor])
        plan = self.plan.take(np.r_[rows])
        observed = self.expected is None
        value = self.family.evaluate_natural(
            self.y[rows], theta, plan, derivative_order=2 if observed else 1
        )
        curvature = (
            value.hessian_packed
            if self.expected is None
            else self.expected.expected_information_natural(theta, plan)
        )
        pairs, parts = packed_pairs(theta.shape[1]), []
        for a, link in enumerate(self.links):
            slope = np.asarray(link.deriv_inverse(eta[:, a]), dtype=np.float64)
            score = value.score[:, a]
            information = curvature[:, pairs.index((a, a))] * slope**2
            if observed:
                information = -(information + score * link.deriv2_inverse(eta[:, a]))
            parts.append((score * slope, information))
        return parts, -2.0 * float(np.sum(value.optimizing_log_likelihood))

    def beside(self, curve: _Curve, cells: NDArray, above: NDArray) -> list[str]:
        """Label each cell ``"above"`` or ``"below"`` the fitted parameter curve."""
        link, eta = self.links[curve.part.index], self.eta[:1, curve.part.index]
        rising = link.deriv_inverse(eta)[0] > 0.0
        return ["above" if side else "below" for side in above == rising]


@dataclass
class _Predictor:
    """One linear predictor's terms, fitted coefficients and smoothing settings."""

    name: str
    index: int
    specs: Mapping[Any, Any]
    interactions: Mapping[Any, Any]
    groups: Sequence[Any]
    matrices: Sequence[Any]
    beta: NDArray
    # Smoothing selection rule used at fit time: "reml", "heldout" (fit_ncv) or "fixed".
    rule: str
    # Fitted smoothing parameter for a group's named penalty ("" for an unnamed single penalty).
    smoothing: Callable[[Any, str], float]
    # Scale parameter used in the smoothing objective.
    scale: float
    link: Any
    # Starting smoothing parameter of a single-search refit for a group's named penalty (0.0 at the
    # flexible end), used when the refit does not search for the lowest minimum.
    start: Callable[[Any, str], float]
    # Whether a refit widened by ``added`` searches for the lowest minimum.
    twice: Callable[[float], bool]


@dataclass
class _Book:
    """Model-agnostic bundle of rows, predictors, thresholds and cluster mapping for ``_table``."""

    rows: _GlmRows | _LssRows
    predictors: list[_Predictor]
    semantics: str
    bins: Any
    # Dispersion scale and minimum saving threshold for reporting in ``try``.
    dispersion: float
    floor: float
    explained: float
    unread: Mapping[Any, str]
    # Optional (per-row cluster codes, cluster count); code -1 excludes a row.
    clusters: tuple[NDArray, int] | None = None
    # Model-wide note appended to every evaluated row.
    note: str = ""
    # Optional confirming refit from one moved smoothing start, returning (call, note) or None.
    refit: Callable[[str, float], tuple[str, str] | None] | None = None

    def unit(self, rows: slice) -> NDArray | float:
        """Return the squared-score multiplier per row: ``1 / max(weight, 1)`` under frequency weights, else ``1``.

        A frequency weight below 1 still represents one row rather than a fraction of a row.
        """
        if self.semantics != "frequency":
            return 1.0
        return 1.0 / np.maximum(self.rows.weight[rows], 1.0)


# ── Single curve aggregated onto column cells ─────────────────────


def _knot_averages(spline: Any) -> NDArray:
    """Return Greville abscissae (or cardinal knots) that reconstruct the covariate from the raw basis."""
    if isinstance(spline, CardinalCRSpline):
        return np.asarray(spline._cr_knots, dtype=np.float64)
    inner = np.asarray(spline._knots, dtype=np.float64)[1:-1]
    return np.lib.stride_tricks.sliding_window_view(inner, spline.degree).mean(axis=1)


class _Curve:
    """One fitted smooth term aggregated onto sorted column cells.

    ``cell`` maps each row to its cell index, with off-curve rows (special levels)
    and zero-weight cells sent to ``len(x)``. ``x``, ``count`` and ``height`` hold
    cell positions, geometry weights and fitted curve values (0 off-curve).
    ``whole`` is True when every cell holds one distinct column value. ``level``
    holds the tied categorical factor's codes (or None). ``most`` caps candidate
    basis sizes and ``limit`` explains any bin-driven cap.
    """

    def __init__(self, book: _Book, part: _Predictor, term: Any, index: int, geometry: NDArray):
        self.part, self.term, self.spec = part, term, part.specs[term]
        self.spline = getattr(self.spec, "_basis_spline", self.spec)
        self.group = part.groups[index]
        self.kind = _spline_kind_name(self.spline)
        # True when shape rules or pinned polynomial ranges constrain the curve.
        self.ruled = bool(rules_of(self.spec) or self.spline.polynomial_ranges)
        self._cells(part.matrices[index], part.beta[self.group.sl], geometry)
        self.k = self.functions(self.spline.n_knots)
        # Model coefficients gained per coefficient added to this curve: only tensors and
        # curves per level that inherit this curve's basis size grow with it. Interactions
        # with explicit ``n_knots=``, factor smooths and ordered-term interactions keep
        # their own width; over-counting would drop the second search and misreport savings.
        users = [
            name
            for name in interaction_users(part.interactions, term)
            if self.spec is self.spline
            and isinstance(part.interactions[name], TensorInteraction | SplineCategorical)
            and getattr(part.interactions[name], "_n_knots", None) is None
        ]
        inside = sum(group.size for group in part.groups if group.feature_name in users)
        self.growth = 1.0 + inside / self.group.size
        self.most, self.limit = _MOST_FUNCTIONS, ""
        if self.spec is not self.spline:
            self.most = min(self.most, self.functions(len(self.spec._smooth_levels) - 1))
        bins = resolve_discrete_n_bins(term, self.spline, book.bins)
        compressed = not self.whole and getattr(part.matrices[index], "bin_idx", None) is not None
        if compressed and bins // _BINS_PER_FUNCTION < self.most:
            self.most = bins // _BINS_PER_FUNCTION
            self.limit = (
                f" above {self.most} functions (a third of the column's {bins} bins; "
                "raise n_bins= to try more)"
            )
        self._tie(geometry)

    def knots(self, functions: int) -> int:
        """Return the interior knot count that produces ``functions`` basis functions."""
        if self.spline.period is not None:
            return functions - 1  # A closed curve's join supplies the remaining boundary knot.
        return n_knots_from_k(self.kind, functions, self.spline.degree)

    def functions(self, knots: int) -> int:
        """Return the basis size corresponding to ``knots`` interior knots."""
        return 100 - self.knots(100) + knots

    def _cells(self, matrix: Any, beta: NDArray, geometry: NDArray) -> None:
        code = getattr(matrix, "bin_idx", None)
        basis = getattr(matrix, "B" if code is None else "B_unique", None)
        if basis is None:
            raise _NotCheckedError(_UNREAD)
        averages = _knot_averages(self.spline)
        mean = getattr(self.spline, "_distributional_basis_mean", None)
        mean = np.zeros(len(averages)) if mean is None else mean
        value = np.asarray(basis @ averages).ravel() + mean @ averages
        on = np.asarray(basis.sum(axis=1)).ravel() + mean.sum() > 0.5
        if getattr(self.spec, "_blank", None) is not None:
            # Blank rows hold the average basis row rather than a point on the column;
            # a point reproduces the quadratic test function, whereas an average does not.
            lo, hi = self.spline.fitted_boundary
            square = ((averages - lo) / (hi - lo)) ** 2
            there = self.spline._raw_basis_matrix(value) @ square
            on &= np.abs(np.asarray(basis @ square).ravel() + mean @ square - there) < 1e-9
        height = np.asarray(basis @ (matrix.R_inv @ beta)).ravel()
        self.whole = getattr(matrix, "is_lossless_support", False) or self.spline._one_value_a_bin
        if code is None or len(value) > _CELLS:
            if code is not None:
                value, on, height = value[code], on[code], height[code]
            places, code = discretize_positive_support(
                np.where(on, value, value[on].min()),
                _CELLS,
                geometry,
                self.spline.fitted_base_knots,
            )
            self.whole = bool(np.array_equal(places[code][on], value[on]))
            mass = geometry * on
            count = np.bincount(code, mass, len(places))
            value, height = (
                np.bincount(code, mass * v, len(places)) / np.maximum(count, _TINY)
                for v in (value, height)
            )
            code = np.where(on, code, len(places))
        else:
            count = np.bincount(code, geometry, len(value)) * on
        kept = np.flatnonzero(count > 0.0)
        kept = kept[np.argsort(value[kept], kind="stable")]
        place = np.full(len(count) + 1, len(kept), dtype=np.min_scalar_type(len(kept)))
        place[kept] = np.arange(len(kept))
        self.cell = place[code]
        self.x, self.count, self.height = value[kept], count[kept], np.append(height[kept], 0.0)
        if reads_average(self.spec):
            # Blank rows sit at the curve's weighted mean, which is not zero in every basis;
            # shift non-blank heights so the trailing 0.0 slot matches that mean.
            self.height[:-1] -= np.average(self.height[:-1], weights=self.count)

    def _tie(self, geometry: NDArray) -> None:
        """Select the categorical factor that explains the largest excess share of column variance.

        Only factors explaining more than ``_TIED`` beyond chance and fitting
        within ``_MOST_PAIRS`` cell-level pairs are profiled out with the curve.
        """
        mass = geometry * (self.cell < len(self.x))
        center = np.append(self.x - np.average(self.x, weights=self.count), 0.0)
        moved, whole = mass * center[self.cell], self.count @ center[:-1] ** 2
        self.level, self.levels, most = None, 1, _TIED
        for matrix in self.part.matrices:
            if type(matrix) is not CategoricalGroupMatrix:
                continue
            levels = matrix.n_levels + 1
            each = np.bincount(matrix.codes, mass, levels)
            explained = np.bincount(matrix.codes, moved, levels) ** 2 / np.maximum(each, _TINY)
            share = explained.sum() / whole - np.count_nonzero(each) / len(mass)
            if share > most and len(center) * levels <= _MOST_PAIRS:
                self.level, self.levels, most = matrix.codes, levels, share

    def pairs(self, rows: slice) -> NDArray:
        """Encode each row's ``(cell, factor level)`` pair as one flat index."""
        cell = self.cell[rows]
        return cell if self.level is None else cell * np.intp(self.levels) + self.level[rows]

    def names(self) -> list[list[Any]]:
        """Return each cell's column label(s) formatted as the column holds them.

        A closed curve's join returns both boundary values (for example ``0`` and ``24``).
        """
        if self.spec is self.spline:
            lo, hi = self.spline.fitted_boundary
            joined = self.spline.period is not None and hi - self.x[-1] < 1e-9 * (hi - lo)
            ends, digits = [lo, hi] if joined else [self.x[-1]], 10 if self.whole else 6
            return [[f"{at:.{digits}g}" for at in cell] for cell in [*self.x[:-1, None], ends]]
        labels = {float(at): level for level, at in self.spec._level_to_value.items()}
        at = np.array(list(labels))
        return [[labels[float(at[np.argmin(np.abs(at - value))])]] for value in self.x]


@dataclass
class _Totals:
    """Cell-by-level sufficient statistics read at ``cells`` and ``levels``.

    ``information`` and ``score`` are indexed by ``(cell, level)`` with off-curve
    rows in the last row; ``spread`` is the empirical score-total covariance over
    cells followed by levels.
    """

    information: NDArray
    score: NDArray
    spread: Any
    deviance: float
    cells: NDArray
    levels: NDArray

    def __post_init__(self) -> None:
        self.weight = self.information.sum(axis=1)
        self.level_weight = np.maximum(self.information.sum(axis=0), _TINY)
        self.target = np.concatenate(
            [
                self.weight * self.cells + self.score.sum(axis=1),
                self.information.T @ self.cells + self.score.sum(axis=0),
            ]
        )

    def left(self, solved: _Solved) -> NDArray:
        """Return the quadratic-approximation residual score total per cell at ``solved``."""
        move = (solved.cells - self.cells)[:, None] + (solved.levels - self.levels)
        return (self.score - self.information * move).sum(axis=1)


def _read(book: _Book, curves: Sequence[_Curve], at: _Solved | None = None) -> list[_Totals]:
    """Read row totals for ``curves`` in one streaming pass, optionally shifted to ``at``."""
    n = len(book.rows.eta)
    tables = [np.zeros((3, (len(c.x) + 1) * c.levels)) for c in curves]
    scores: dict[int, list[NDArray]] = {c.part.index: [] for c in curves}
    shift = None if at is None else at.move(curves[0])
    deviance = 0.0
    for start in range(0, n, _BLOCK):
        rows = slice(start, min(start + _BLOCK, n))
        pairs = [c.pairs(rows) for c in curves]
        parts, block = book.rows.read(
            rows, curves[0].part.index, None if shift is None else shift[pairs[0]]
        )
        deviance += block
        for curve, pair, table in zip(curves, pairs, tables, strict=True):
            score, information = parts[curve.part.index]
            columns = (information, score, book.unit(rows) * score**2)
            table += [np.bincount(pair, column, table.shape[1]) for column in columns]
        if book.clusters is not None:
            for index, kept in scores.items():
                kept.append(parts[index][0])
    return [
        _totals(book, curve, table, scores[curve.part.index], deviance, at)
        for curve, table in zip(curves, tables, strict=True)
    ]


def _totals(book, curve: _Curve, table, scores, deviance: float, at: _Solved | None) -> _Totals:
    size, levels = len(curve.height), curve.levels
    information, score, squares = table.reshape(3, size, levels)
    if book.clusters is None:
        by_cell, by_level = sp.diags(squares.sum(axis=1)), sp.diags(squares.sum(axis=0))
        spread = sp.bmat([[by_cell, sp.csr_matrix(squares)], [squares.T, by_level]]).tocsr()
    else:
        codes, count = book.clusters
        on = codes >= 0
        level = np.zeros(len(codes), np.int32) if curve.level is None else curve.level
        columns = np.concatenate(
            [curve.cell[on], level[on].astype(np.int32) + size], dtype=np.int32
        )
        cluster = np.tile(codes[on].astype(np.int32), 2)
        entries = np.tile(np.concatenate(scores)[on], 2), (cluster, columns)
        by_cluster = sp.csr_matrix(entries, shape=(count, size + levels))
        spread = (by_cluster.T @ by_cluster).tocsr()
    here = (curve.height, np.zeros(levels)) if at is None else (at.cells, at.levels)
    # Observed information can be negative on sparse cells; squared scores estimate it instead (Bartlett's identity).
    information = np.where(information > 0.0, information, squares)
    return _Totals(information, score, spread, deviance, *here)


# ── Solving one curve on a candidate basis ────────────────────────


@dataclass
class _Solved:
    """Candidate curve solution on one basis, with its optimism penalty and influence factor.

    ``own`` is the second-order in-sample deviance reduction relative to a flat
    curve, with effective degrees of freedom ``edf``. ``influence`` maps cell and
    level score totals to curve coordinates, giving noise ``tr(influence' S influence)``.
    """

    cells: NDArray
    levels: NDArray
    own: float
    edf: float
    noise: float
    influence: NDArray

    def move(self, curve: _Curve) -> NDArray:
        """Return the link-scale predictor shift from the fit for every ``(cell, level)`` pair."""
        return ((self.cells - curve.height)[:, None] + self.levels).ravel()

    def within(self, most: float, t: _Totals) -> _Solved:
        """Clamp cell and level moves to within ``most`` of ``t``."""
        return replace(
            self,
            cells=np.clip(self.cells, t.cells - most, t.cells + most),
            levels=np.clip(self.levels, t.levels - most, t.levels + most),
        )

    def error(self, other: _Solved, spread: Any) -> float:
        """Return the Bellec–Zhang (eq. 3.17) standard error for the saving difference against ``other``."""
        moved = np.concatenate([self.cells - other.cells, self.levels - other.levels])
        mine, theirs = spread @ self.influence, spread @ other.influence
        trace = (
            np.sum((self.influence.T @ mine) ** 2)
            + np.sum((other.influence.T @ theirs) ** 2)
            - 2.0 * np.sum((self.influence.T @ theirs) ** 2)
        )
        return 2.0 * math.sqrt(max(float(moved @ (spread @ moved) + trace), 0.0))


def _whitening(H: NDArray) -> NDArray:
    """Return ``T`` satisfying ``T.T @ H @ T = I`` using diagonal equilibration and a small ridge.

    The rounding-scale diagonal ridge keeps rank-deficient directions invertible.
    """
    scale = 1.0 / np.sqrt(np.maximum(np.diag(H), _TINY))
    scaled = H * scale * scale[:, None]
    scaled[np.diag_indices_from(scaled)] += 1e-13 * len(H)
    lower = np.linalg.cholesky(scaled)
    eye = np.eye(len(H))
    return (
        scale[:, None] * scipy.linalg.solve_triangular(lower, eye, lower=True, check_finite=False).T
    )


class _Basis:
    """Candidate spline basis, smoothing penalties and fit-time shape rules on ``curve``'s cells.

    Cells listed in ``apart`` receive free indicator columns while the spline is
    built on the remaining cells.
    """

    def __init__(self, curve: _Curve, spline: Any, apart: Sequence[int] | NDArray = ()) -> None:
        on = np.setdiff1d(np.arange(len(curve.x)), apart)
        if not len(apart):
            spline._explicit_boundary = curve.spline.fitted_boundary
        info = spline.build(curve.x[on], sample_weight=curve.count[on])
        columns = info.columns.toarray() if sp.issparse(info.columns) else info.columns
        columns = columns if info.projection is None else columns @ info.projection
        width = columns.shape[1]
        size = width + len(apart)
        self.columns = np.zeros((len(curve.height), size))
        self.columns[on, :width] = columns
        self.columns[apart, np.arange(width, size)] = 1.0
        if reads_average(curve.spec):
            self.columns[:-1] -= np.average(self.columns[:-1], axis=0, weights=curve.count)
        self.curve, self.spline = curve, spline
        named = info.penalty_components or [("", info.penalty_matrix)]
        named = [(name, S) for name, S in named if S is not None]
        self.names = [name for name, _ in named]
        self.penalties = [np.pad(S, (0, len(apart))) for _, S in named]
        self.ranks = info.structural_ranks or {}
        self.policies = info.lambda_policies or {}
        # Smoothing parameters selected on the previous pass, used as warm starts.
        self.smoothing: list[float] | None = None
        # When True, pick the grid's lowest smoothing minimum even if a default refit would not.
        self.lowest = False
        self.rules = info.constraints
        if (self.rules is not None and self.rules.linked) or getattr(
            curve.spec, "_level_rules", ()
        ):
            raise _NotCheckedError(_LINKED)

    def solve(self, t: _Totals, fitted: bool = False) -> _Solved:
        """Solve this basis against ``t``; ``fitted=True`` keeps the fit's smoothing parameters."""
        B = self.columns - (t.weight @ self.columns) / t.weight.sum()
        means = (t.information.T @ B) / t.level_weight[:, None]
        lifted = np.vstack([B, -means])
        A = B.T @ (t.weight[:, None] * B) - means.T @ (t.level_weight[:, None] * means)
        if not np.trace(A) > 1e-10 * np.sum(t.weight @ B**2):
            raise _NotCheckedError(_EXPLAINED)
        A, u = (A + A.T) / 2.0, lifted.T @ t.target
        meat = t.spread @ lifted
        weights, T = self._smooth(A, u, lifted, meat, fitted)
        g = T @ (T.T @ u)
        if self.rules is not None and len(self.rules.A):
            g, T = self._under_rules(A + self._penalty(weights), u, T)
        influence, size = lifted @ T, len(self.columns)
        return _Solved(
            cells=B @ g,
            levels=t.levels + t.target[size:] / t.level_weight - means @ g,
            own=float(2.0 * u @ g - g @ A @ g),
            edf=float(np.sum(T * (A @ T))),
            noise=float(np.sum(influence * (meat @ T))),
            influence=influence,
        )

    def _penalty(self, weights: Sequence[float]) -> Any:
        return sum((w * S for w, S in zip(weights, self.penalties, strict=True)), start=0.0)

    def _under_rules(self, H: NDArray, u: NDArray, T: NDArray) -> tuple[NDArray, NDArray]:
        """Solve the active-set QP for fit-time shape rules and restrict ``T`` to the active constraint face."""
        from superglm.solvers.constrained_qp import solve_constrained_qp
        from superglm.solvers.irls_direct._finalise import _active_face_basis

        rows = np.pad(self.rules.A, ((0, 0), (0, len(u) - self.rules.A.shape[1])))
        found = solve_constrained_qp(H, u, rows, self.rules.b)
        if not found.converged:
            raise np.linalg.LinAlgError("shape-rule quadratic program did not converge")
        face = _active_face_basis(rows[found.active_set])
        return found.beta, T if face is None else face @ _whitening(face.T @ H @ face)

    # ── Smoothing selection matching the fit ──────────────────────

    def _smooth(self, A, u, lifted, meat, fitted: bool) -> tuple[list[float], NDArray]:
        """Select smoothing parameters and return ``(lambdas, T)`` at the chosen values.

        Sweeps free penalties once per row pass, starting later passes from the
        previous pass's values. Penalties with a fixed ``LambdaPolicy`` keep
        their configured values; multi-order ``SuperLSS`` curves raise
        ``_NotCheckedError``.
        """
        part, last = self.curve.part, self.smoothing
        weights, free = [], []
        for i, (name, S) in enumerate(zip(self.names, self.penalties, strict=True)):
            policy = self.policies.get(name or "wiggle")
            held = policy is not None and policy.mode == "fixed"
            if held or fitted or part.rule == "fixed":
                own = part.smoothing(self.curve.group, name)
                weights.append(policy.value if held else own)
            else:
                weights.append(float(np.trace(A) / np.trace(S)) if last is None else last[i])
                free.append(i)
        # SuperLSS updates multiple penalty orders jointly and can reach another optimum than coordinate sweeps.
        if len(free) > 1 and part.name and len(self.spline._m_orders) > 1:
            raise _NotCheckedError(_ORDERS)
        T = None
        for i in free:
            weights[i], T = self._line(i, weights, A, u, lifted, meat)
        self.smoothing = weights
        return weights, _whitening(A + self._penalty(weights)) if T is None else T

    def _line(self, i: int, weights, A, u, lifted, meat) -> tuple[float, NDArray]:
        """Minimise the smoothing criterion over penalty ``i`` with all other penalties held fixed.

        Uses one Demmler–Reinsch eigendecomposition at ``m = tr(A) / tr(S)`` so
        every trial smoothing parameter evaluates as ``diag(1 + (lambda - m) * s)``.
        """
        S = self.penalties[i]
        m = float(np.trace(A) / np.trace(S))
        rest = self._penalty(weights) - weights[i] * S
        T = _whitening(A + rest + m * S)
        s, V = np.linalg.eigh(T.T @ S @ T)
        s, T = np.clip(s, 0.0, 1.0 / m), T @ V
        v = T.T @ u
        if self.curve.part.rule == "reml":
            spread = self._penalty_spread(i, weights, rest + m * S, m)
            scale = self.curve.part.scale

            def criterion(value: NDArray) -> NDArray:
                h = 1.0 + (value[:, None] - m) * s
                return (
                    -((v * v) / h).sum(axis=1) / scale
                    + np.log(h).sum(axis=1)
                    - np.log1p((value[:, None] - m) * spread).sum(axis=1)
                )
        else:
            data, noise = T.T @ A @ T, np.sum((lifted @ T) * (meat @ T), axis=0)

            def criterion(value: NDArray) -> NDArray:
                h = 1.0 + (value[:, None] - m) * s
                g = v / h
                return np.sum((g @ data) * g, axis=1) + 2.0 * (noise / h).sum(axis=1) - 2.0 * g @ v

        grid = m * np.logspace(-6, 9, 61)
        part, group, begun = self.curve.part, self.curve.group, weights[i]
        lowest = self.lowest or part.twice((len(u) - group.size) * self.curve.growth)
        if self.smoothing is None and not lowest:
            begun = part.start(group, self.names[i])
            if grid[0] < begun < grid[-1]:
                # Insert ``begun`` and a close bracket on each side so the local slope
                # directs the walk down on ``begun``'s own side of any nearby maximum.
                grid = np.unique([*grid, 0.999 * begun, begun, 1.001 * begun])
        values = criterion(grid)
        if self.smoothing is None and lowest:
            begun = grid[int(np.argmin(values))]
        # Walk downhill from the previous pass, the grid's lowest point (when the refit searches
        # for it) or the refit's starting smoothing parameter, to match the minimum a refit reaches.
        start = min(int(np.searchsorted(grid, begun)), len(grid) - 1)
        step, flat = np.diff(values), 1e-12 * np.abs(values).max()
        up = int(np.argmin([*(step[start:] <= flat), False]))
        down = int(np.argmin([*(step[:start][::-1] >= -flat), False]))
        best = start + up if up else start - down
        grid = np.geomspace(grid[max(best - 1, 0)], grid[min(best + 1, len(grid) - 1)], 41)
        value = float(grid[int(np.argmin(criterion(grid)))])
        return value, T / np.sqrt(1.0 + (value - m) * s)

    def _penalty_spread(self, i: int, weights, total: NDArray, m: float) -> NDArray:
        """Return penalty ``i``'s eigenvalues against ``total`` on the active penalty support.

        A sole active penalty has constant eigenvalue ``1 / m`` on its structural rank.
        """
        inforce = [S for j, S in enumerate(self.penalties) if j == i or weights[j] > 0.0]
        if len(inforce) == 1:
            rank = self.ranks.get(self.names[i])
            if rank is None:
                e = np.linalg.eigvalsh(inforce[0])
                rank = np.count_nonzero(e > _REML_RANK_THRESHOLD * e[-1])
            return np.full(rank, 1.0 / m)
        if len(self.penalties) == 2:
            own, other = self._both_penalties[i], self._both_penalties[1 - i]
            return own / (m * own + weights[1 - i] * other)
        e, Q = np.linalg.eigh(sum(S / np.trace(S) for S in inforce))
        R = Q[:, e > e[-1] * 1e-10]
        T = R @ _whitening(R.T @ total @ R)
        return np.clip(np.linalg.eigvalsh(T.T @ self.penalties[i] @ T), 0.0, 1.0 / m)

    @cached_property
    def _both_penalties(self) -> tuple[NDArray, NDArray]:
        """Return simultaneous diagonalised eigenvalues of a two-penalty pair on their joint support."""
        first, second = (S / np.trace(S) for S in self.penalties)
        e, Q = np.linalg.eigh(first + second)
        T = Q[:, e > e[-1] * 1e-10] / np.sqrt(e[e > e[-1] * 1e-10])
        share = np.clip(np.linalg.eigvalsh(T.T @ first @ T), 0.0, 1.0)
        return np.trace(self.penalties[0]) * share, np.trace(self.penalties[1]) * (1.0 - share)


# ── Candidate remedies and selection for one curve ────────────────


def _typed(label: Any) -> str:
    """Format a level label as Python source: JSON-quoted strings, bare numbers."""
    return json.dumps(label, ensure_ascii=False) if isinstance(label, str) else str(label)


def _placed_knots(spline: Any) -> NDArray:
    """Return the unique interior knots used by the fitted spline."""
    lo, hi = spline.fitted_boundary
    knots = np.unique(np.asarray(spline.fitted_base_knots, dtype=np.float64))
    return knots[(knots > lo) & (knots < hi)]


def _as_fitted(spline: Any) -> Any:
    """Return an unfitted copy of ``spline`` pinned to the fit's own knot locations."""
    if spline._knot_strategy_actual == "uniform":
        return respaced_spline(spline, knot_strategy="uniform")
    return respaced_spline(spline, knots=_placed_knots(spline))


def _typed_knots(knots: Sequence[float] | NDArray) -> str:
    return f"Spline(knots=[{', '.join(f'{v:.15g}' for v in knots)}])"


def _rounded(knots: NDArray, places: Sequence[float] | NDArray) -> NDArray:
    """Round ``knots`` to one decimal beyond the order of the narrowest gap in ``places``."""
    gap = np.diff(np.unique(places)).min()
    return np.round(knots, 1 - math.floor(math.log10(gap)))


def _between(curve: _Curve, parts: int) -> list[float]:
    """Keep explicit knots and split each interval into ``parts`` equal-mass slices."""
    own, (lo, hi) = _placed_knots(curve.spline), curve.spline.fitted_boundary
    # Reconstructed cell values can differ in their trailing bits across BLAS kernels; exclude cells on knots.
    edge = 1e-9 * max(abs(lo), abs(hi))

    def cut(a: float, b: float) -> NDArray:
        inside = (curve.x > a + edge) & (curve.x < b - edge)
        mass = np.concatenate([[0.0], curve.count[inside], [0.0]])
        share = (np.cumsum(mass) - mass / 2.0) / max(mass.sum(), _TINY)
        share[-1] = 1.0
        return np.interp(
            np.arange(1, parts) / parts, share, np.concatenate([[a], curve.x[inside], [b]])
        )

    new = np.concatenate([cut(a, b) for a, b in pairwise([lo, *own, hi])])
    return np.unique([*own, *_rounded(new, [lo, *own, *new, hi])]).tolist()


def _sizes(curve: _Curve, k: int | None) -> list[tuple[int, str, dict[str, Any]]]:
    """Build candidate basis sizes as ``(k, try_text, rebuild_kwargs)`` sorted by size.

    Doubles the current basis size up to ``curve.most`` (plus ``quantile_tempered``
    where allowed), keeping the fit's own knot placement first on ties. Explicit
    user knots are preserved with new knots inserted between them.
    """
    spline, most = curve.spline, max(curve.most, curve.k)
    if stated_knots(spline) is not None:
        gaps, cuts = len(_placed_knots(spline)) + 1, [2, 4, 8, 16, 32, 64, 128]
        if k is not None:
            cuts = [max(1, math.ceil((gaps + k - curve.k) / gaps))]
        sizes = [_between(curve, parts) for parts in cuts]
        sizes = [(curve.functions(len(knots)), knots) for knots in sizes]
        return [
            (size, _typed_knots(knots), {"knots": knots}) for size, knots in sizes if size <= most
        ]

    def placed(sizes: Sequence[int], text: str = "", **placing: str) -> list:
        return [
            (size, f"Spline(k={size}{text})", {"n_knots": curve.knots(size), **placing})
            for size in sizes
        ]

    if k is not None:
        return placed([min(k, most)])
    # More knots than distinct column values add no further resolution.
    most = min(most, max(curve.k, curve.functions(len(curve.x) - 1)))
    rungs = sorted({min(curve.k * 2**i, most) for i in range(9)})
    sizes = placed(rungs[1:])
    if spline.knot_strategy != _TEMPERED and not even_knots_only(spline):
        sizes += placed(rungs, f', knot_strategy="{_TEMPERED}"', knot_strategy=_TEMPERED)
    return sorted(sizes, key=lambda size: size[0])


@dataclass
class _Remedy:
    """One candidate change to type, its solver callable and its estimated saving."""

    text: str
    solve: Callable[[_Totals], _Solved]
    saving: float
    error: float
    # Cell indices held off the curve and whether each stands above it on the link scale.
    values: Sequence[tuple[int, bool]] = ()
    size: int | None = None
    # Settled curve heights per cell, and degrees of freedom, once iterated to a fixed point.
    cells: NDArray | None = None
    edf: float = 0.0


class _Prices:
    """Evaluate candidate remedies for one curve against the fitted curve's own basis."""

    def __init__(self, book: _Book, curve: _Curve, first: _Totals) -> None:
        self.book, self.curve, self.first = book, curve, first
        self.own = _Basis(curve, _as_fitted(curve.spline))
        self.start = self.own.solve(first, fitted=True)
        # Fallback note used when no candidate remedy produces a figure.
        self.why = _NO_SIZE + curve.limit

    def worth(self, remedy: _Remedy) -> bool:
        """Return True when ``remedy`` clears the standard-error, minimum-saving and cluster-count thresholds."""
        clear = remedy.saving > _ERRORS * remedy.error and remedy.saving >= self.book.floor
        return clear and not self.crowded(remedy.edf)

    def crowded(self, edf: float) -> bool:
        """Return True when ``edf`` degrees of freedom reach half the clusters."""
        return self.book.clusters is not None and 2.0 * edf >= self.book.clusters[1]

    def one_step(self, text: str, solve: Callable[[_Totals], _Solved], **facts) -> list[_Remedy]:
        """Evaluate ``solve`` to second order at the fit; return ``[]`` if degrees of freedom reach half the clusters."""
        solved = solve(self.first)
        if self.crowded(solved.edf):
            self.why = _FEW_CLUSTERS
            return []
        saving = solved.own - self.start.own - 2.0 * (solved.noise - self.start.noise)
        # Skip the standard-error trace below the saving threshold unless needed later for the reported row.
        some = saving >= self.book.floor
        error = solved.error(self.start, self.first.spread) if some else math.nan
        return [_Remedy(text, solve, saving, error, **facts)]

    def carried(self, remedy: _Remedy) -> _Remedy:
        """Iterate ``remedy`` across row passes until saving and error settle, or return NaNs."""
        most = math.inf if isinstance(self.curve.part.link, IdentityLink) else _STEP
        t, solved, last = self.first, remedy.solve(self.first), (math.inf, math.inf)
        for _ in range(_READINGS):
            t = _read(self.book, [self.curve], solved.within(most, t))[0]
            if not np.all(np.isfinite(t.target)):
                break
            solved = remedy.solve(t)
            saving = self.first.deviance - t.deviance - 2.0 * (solved.noise - self.start.noise)
            error = solved.error(self.start, t.spread)
            least = _SETTLED * max(error, self.book.dispersion)
            if max(abs(saving - last[0]), abs(error - last[1])) < least:
                return replace(
                    remedy, saving=saving, error=error, cells=solved.cells, edf=solved.edf
                )
            last = saving, error
        return replace(remedy, saving=math.nan, error=math.nan)

    def bent(self) -> _Remedy | None:
        """Return the settled remedy that bends a curve left straight, or ``None``.

        LAML can hold a straight-line minimum beside a lower bent one (Welham & Thompson 2009), so
        ``self.own`` is priced from its lowest smoothing minimum, and the settled smoothing parameter
        is left on ``self.own.smoothing``.
        Returns ``None`` when the curve is ineligible or misses the thresholds.
        """
        own = self.own
        if self.book.refit is None or len(own.penalties) != 1 or own.rules is not None:
            return None
        line = len(own.penalties[0]) - len(own._penalty_spread(0, [1.0], own.penalties[0], 1.0))
        if self.start.edf - line >= 1.0:
            return None
        own.smoothing, own.lowest = None, True
        priced = self.one_step("", own.solve)
        # Screen on book.floor alone at one step; apply the standard-error bar only once settled.
        # A fixed smoothing value prices at its own fit, so it saves nothing and stops here.
        if not priced or priced[0].saving < self.book.floor:
            return None
        found = self.carried(priced[0])
        return found if self.worth(found) else None

    def sizes(self, k: int | None, held: Sequence[tuple[int, bool]] = ()) -> list[_Remedy]:
        """Evaluate every candidate basis size, optionally holding ``held`` cells off the curve."""
        found, apart = [], [cell for cell, _ in held]
        for size, text, change in _sizes(self.curve, k):
            basis = _Basis(self.curve, respaced_spline(self.curve.spline, **change), apart)
            if not self.curve.whole and basis.spline._knot_strategy_actual in QUANTILE_STRATEGIES:
                # Emit explicit knots for compressed binned columns so a refit matches the evaluated knots.
                knots = _placed_knots(basis.spline)
                knots = _rounded(knots, [*basis.spline.fitted_boundary, *knots])
                text = _typed_knots(knots)
                basis = _Basis(self.curve, respaced_spline(self.curve.spline, knots=knots), apart)
            found += self.one_step(text, basis.solve, size=size, values=held)
        return found

    def held_off(self) -> list[_Remedy]:
        """Identify distinct values standing apart from the curve and return one ``specials=`` remedy, or ``[]``.

        Selects values in rounds by studentised residual, keeping only values that
        also stood apart at the fit so removing heavy values never pulls ordinary
        ones into the list. Stops when neighbouring cells lean the same way,
        leaving smooth patterns for a larger basis size instead.
        """
        curve, t, size = self.curve, self.first, len(self.curve.x)
        weight = np.maximum(t.weight[:size], _TINY)
        # Floor each cell's noise by the column average and dispersion so sparse cells cannot look artificially quiet.
        noise = t.spread.diagonal()[:size] / weight
        whole = np.average(noise, weights=curve.count * (t.weight[:size] > 0.0))
        unit = np.sqrt(np.maximum(noise, max(self.book.dispersion, whole)))
        total, own, pull = self._residuals(self.start)
        left = np.abs(total) > _APART * unit * np.sqrt(own)
        apart, basis = np.zeros(size, dtype=bool), None
        while True:
            far_off = total / (unit * np.sqrt(own))
            part = np.where(left & (np.abs(far_off) > _APART), total**2 / own, 0.0)
            far = int(np.argmax(part))
            bent = -(pull @ pull[far]) / own[far]
            known = np.maximum(own - bent**2 * own[far], _FOLLOWED * weight)
            rest = (total - bent * total[far]) / (unit * np.sqrt(known))
            rest[far] = far_off[far]
            named = (np.abs(rest) > _APART) & (part >= max(self.book.floor, _ROUND * part[far]))
            side = np.pad(np.sign(rest) * named, 1)
            beside = side[:-2] + side[2:]
            # Ignore small neighbour lean from chance or second-order remainder before calling a smooth pattern.
            least = max(_ERRORS, math.sqrt(_ROUND) * abs(rest[far]))
            if not named.any() or beside @ rest > least * np.linalg.norm(beside):
                break
            apart, left = apart | named, left & ~named
            try:
                basis = _Basis(curve, respaced_spline(curve.spline), np.flatnonzero(apart))
                total, own, pull = self._residuals(basis.solve(t))
            except ValueError:
                return []
        if basis is None:
            return []
        first = t.score.sum(axis=1)[:size]
        order = np.argsort(-(first**2) / weight, kind="stable")
        order, names = order[apart[order]], curve.names()
        values = [(int(i), bool(first[i] > 0.0)) for i in order]
        special = [
            *getattr(curve.spec, "_special_raw", ()),
            *(name for i in order for name in names[i]),
        ]
        text = f"specials=[{', '.join(map(_typed, special))}]"
        return self.one_step(text, basis.solve, values=values)

    def _residuals(self, solved: _Solved) -> tuple[NDArray, NDArray, NDArray]:
        """Return ``(score_total, own_info, pull)`` per cell relative to ``solved``.

        Cell-level information after accounting for the curve and tied factor is
        ``diag(weight) - pull @ pull.T``; ``own_info`` is its floored diagonal.
        """
        t, size = self.first, len(self.curve.x)
        weight, information = np.maximum(t.weight[:size], _TINY), t.information[:size]
        curve = weight[:, None] * solved.influence[:size]
        curve = curve + information @ solved.influence[size + 1 :]
        pull = np.hstack([curve, information / np.sqrt(t.level_weight)])
        own = np.maximum(weight - np.sum(pull**2, axis=1), _FOLLOWED * weight)
        return t.left(solved)[:size], own, pull

    def level_each(self, t: _Totals) -> _Solved:
        """Fit a random level for every cell beside the fitted curve.

        Selects the level variance relative to the mean cell information by
        maximising the cell-level marginal likelihood.
        """
        curve, scale = self.curve, self.curve.part.scale
        weight = np.maximum(t.weight, _TINY)
        total = t.score.sum(axis=1) + t.weight * (t.cells - curve.height)
        variance = np.geomspace(1e-4, 1e6, 400) / weight.mean()
        share = weight * variance[:, None]
        misfit = total**2 / (weight * scale)
        lost = np.sum(np.log1p(share) - misfit * share / (1.0 + share), axis=1)
        shrunk = weight + 1.0 / variance[int(np.argmin(lost))]
        level, noise = total / shrunk, t.spread.diagonal()
        influence = np.zeros((len(noise), len(level)))
        np.fill_diagonal(influence, 1.0 / np.sqrt(shrunk))
        return _Solved(
            cells=curve.height + level,
            levels=np.zeros(curve.levels),
            own=self.start.own + float(np.sum(level * (2.0 * total - t.weight * level))),
            edf=self.start.edf + float(np.sum(t.weight / shrunk)),
            noise=self.start.noise + float(np.sum(noise[: len(level)] / shrunk)),
            influence=np.hstack([self.start.influence, influence]),
        )


def _preferred(
    sizes: list[_Remedy], held: list[_Remedy], worth: Callable[[_Remedy], bool]
) -> list[_Remedy]:
    """Order remedies worth settling, putting the primary choice first.

    Picks the smallest size reaching ``_NEAR_BEST`` of the best size's saving,
    and places held-off values ahead of it when they reach ``_VALUES_SHARE`` of
    that saving. Held-off values are checked against ``worth`` only once settled.
    """
    sizes = [size for size in sizes if worth(size)]
    best = max((size.saving for size in sizes), default=0.0)
    size = next((size for size in sizes if size.saving >= _NEAR_BEST * best), None)
    if size is None or not held:
        return [*held] if size is None else [size]
    few = held[0].saving >= _VALUES_SHARE * size.saving
    return [*held, size] if few else [size, *held]


def _leaves_most(remedy: _Remedy, values: int) -> bool:
    """Return True when most column values stay on one curve (four values per held-off value or per three functions)."""
    return _FEW * (len(remedy.values) + (remedy.size or 0) / (_FEW - 1)) <= values


def _levels(prices: _Prices, others: list[_Remedy], told: _Remedy | None) -> _Remedy | None:
    """Return a settled per-value random-level remedy when values differ one by one, else None.

    Requires settled levels to beat ``told`` and exceed ``_LEVELS_SHARE`` times
    the best smooth-majority remedy (including held-off values combined with a
    larger curve). Skipped when the term carries ``specials``, shape rules, or averaged blanks.
    """
    curve, values = prices.curve, len(prices.curve.x)
    # Blank rows reading the average shift the fitted constant, which would make
    # every distinct value look offset from the curve under a per-value level check.
    if getattr(curve.spec, "_specials", ()) or curve.ruled or reads_average(curve.spec):
        return None
    each = prices.one_step("", prices.level_each)
    if not each or not prices.worth(each[0]):
        return None
    both = [size for held in others if held.values for size in prices.sizes(None, held.values)]
    few = [remedy for remedy in [*others, *both] if _leaves_most(remedy, values)]
    least = told.saving if told else 0.0
    if few:
        best = max(few, key=lambda remedy: remedy.saving)
        # Skip settling passes when even the first-step saving trails the smooth-majority remedy.
        if each[0].saving <= best.saving:
            return None
        least = max(_LEVELS_SHARE * prices.carried(best).saving, least)
    found = prices.carried(each[0])
    return found if found.saving > least and prices.worth(found) else None


def _straight(prices: _Prices, others: list[_Remedy]) -> dict[str, Any] | None:
    """Return the row of a curve left straight when a confirming refit bends it, else ``None``.

    Defers to per-value random levels (``_levels``) when they save more than the bent curve, before
    running ``book.refit``.
    """
    found, own, curve = prices.bent(), prices.own, prices.curve
    if not found or _levels(prices, others, found):
        return None
    assert prices.book.refit is not None and own.smoothing is not None
    name = f"{curve.part.name}:{curve.group.name}#{own.names[0] or 'wiggle'}"
    told = prices.book.refit(name, float(f"{own.smoothing[0]:.3g}"))
    return told and _row(prices.book, curve, found, text=told[0]) | {"note": told[1]}


def _check(book: _Book, curve: _Curve, first: _Totals, k: int | None) -> dict[str, Any]:
    """Return one curve's diagnostic row, with a chosen ``try`` remedy or the best saving found.

    With ``k=None``, a confirmed refit of a curve left straight (:func:`_straight`) comes before
    larger bases and held-off values, but not before random levels.
    """
    prices = _Prices(book, curve, first)
    sizes = prices.sizes(k)
    if k is not None:
        if not sizes:
            raise _NotCheckedError(prices.why)
        found = prices.carried(sizes[0])
        if prices.crowded(found.edf):
            raise _NotCheckedError(_FEW_CLUSTERS)
        return _row(book, curve, found, text=found.text)
    held = prices.held_off()
    if row := _straight(prices, sizes + held):
        return row
    # Compressed bins aggregate multiple distinct values, so single values cannot be named.
    typed = sizes + held if curve.whole else sizes
    if not typed:
        raise _NotCheckedError(prices.why)
    order = _preferred(sizes, held if curve.whole else [], prices.worth)
    best, told = max(typed, key=lambda remedy: remedy.saving), None
    if math.isnan(best.error):
        best = replace(best, error=best.solve(first).error(prices.start, first.spread))
    found = best
    while order and not told:
        found = prices.carried(order.pop(0))
        told = found if prices.worth(found) else None
    # Leave ``try`` empty when values behave like distinct places or customers; emit the random-levels note instead.
    each = _levels(prices, sizes + held, told)
    if each:
        # Settle the displayed saving so it matches the settled levels note.
        found = prices.carried(best)
    elif told:
        more = [prices.carried(other) for other in order if other.saving > told.saving]
        more = [r for r in more if prices.worth(r) and r.saving > told.saving]
        return _row(book, curve, told, text=told.text, more=more)
    return _row(book, curve, found, text="", levels=each)


def _far_off(curve: _Curve, cells: NDArray) -> str:
    """Summarise contiguous value runs where the new curve differs from the fit by more than a factor of ten."""
    move = (cells - curve.height)[:-1]
    far = np.abs(move - np.average(move, weights=curve.count)) > math.log(10.0)
    names, said = [cell[-1] for cell in curve.names()], []
    for run in np.split(np.arange(len(far)), np.flatnonzero(np.diff(far)) + 1):
        if far[run[0]]:
            places = " to ".join(str(names[i]) for i in dict.fromkeys(run[[0, -1]]))
            held = curve.count[run].sum()
            said.append(f"{places} ({held:,.0f} row{'' if held == 1 else 's'})")
    return ", ".join(said)


def _row(
    book: _Book,
    curve: _Curve,
    found: _Remedy,
    *,
    text: str,
    levels: _Remedy | None = None,
    more: Sequence[_Remedy] = (),
) -> dict[str, Any]:
    """Assemble the table columns and notes for one evaluated curve."""
    users = interaction_users(curve.part.interactions, curve.term)
    far = ""
    if text and found.size and found.cells is not None and is_multiplicative(curve.part.link):
        far = _far_off(curve, found.cells)
    limit = curve.limit if (text or levels) and (found.size or 0) >= curve.most else ""
    notes = [
        _NOT_SETTLED if math.isnan(found.saving) else "",
        _PLACES.format("about" if curve.whole else "at least", levels.saving) if levels else "",
        _NO_SIZE + limit if limit else "",
        *(_OTHER.format(other.text, other.saving, other.error) for other in more),
        _OFF_RULE if text and found.values and curve.ruled else "",
        _FAR_OFF.format(far) if far else "",
        f"{_PAIRS_FOLLOW}: {', '.join(users)}" if text and users and found.size else "",
        book.note,
    ]
    values = []
    if text and found.values:
        cells, above = map(np.array, zip(*found.values, strict=True))
        names, beside = curve.names(), book.rows.beside(curve, cells, above)
        values = [
            f"{' or '.join(map(str, names[i]))} ({said})"
            for i, said in zip(cells, beside, strict=True)
        ]
    return {
        "try": text,
        "saves": found.saving,
        "saves_se": found.error,
        "values": ", ".join(values),
        "note": "; ".join(note for note in notes if note),
    }


# ── Table assembly ────────────────────────────────────────────────

_COLUMNS = ["parameter", "term", "k", "try", "saves", "saves_se", "values", "note"]


def _spline_of(spec: Any) -> Any:
    """Return the underlying ``_SplineBase`` for ``spec``, or None."""
    spline = getattr(spec, "_basis_spline", spec)
    return spline if isinstance(spline, _SplineBase) else None


def _terms(part: _Predictor, unread: Mapping[Any, str]) -> Iterator[tuple[Any, int | None, str]]:
    """Yield ``(term, group_index, skip_reason)`` for every smooth term and smooth interaction in ``part``."""
    for term, spec in part.specs.items():
        if isinstance(spec, RandomEffect):
            yield term, None, _LEVELS_TERM
        if _spline_of(spec) is None:
            continue
        own = (
            index
            for index, group in enumerate(part.groups)
            if group.feature_name == term and group.subgroup_type in (None, "spline")
        )
        index = next(own, None)
        fitted = index is not None and bool(np.any(part.beta[part.groups[index].sl]))
        yield term, index, unread.get(term) or ("" if fitted else _LEFT_OUT)
    for term, spec in part.interactions.items():
        parents = [part.specs.get(name) for name in getattr(spec, "parent_names", ())]
        if isinstance(spec, FactorSmooth) or any(_spline_of(parent) for parent in parents):
            yield term, None, _INTERACTION


def _attempt(work: Callable[..., Any], *args: Any) -> tuple[Any, str]:
    """Run ``work(*args)``, converting curve-level failures into ``(None, note)`` so other terms still report."""
    try:
        return work(*args), ""
    except _NotCheckedError as why:
        return None, str(why)
    except (ValueError, ArithmeticError) as error:
        return None, f"{_FAILED} ({error})"


@solver_blas_threads()
def _table(book: _Book, k: int | None) -> pd.DataFrame:
    """Build the curve-check DataFrame with actionable ``try`` rows first, then by descending ``saves``."""
    weight = book.rows.weight
    geometry = knot_geometry_weight(weight, book.semantics)
    geometry = np.ones(len(weight)) if geometry is None else np.asarray(geometry, dtype=np.float64)
    smooth = [(part, *found) for part in book.predictors for found in _terms(part, book.unread)]
    rows, curves = [], []
    for part, term, index, reason in smooth:
        curve = None
        if not reason or (reason == _LEFT_OUT and book.refit and k is None):
            curve, why = _attempt(_Curve, book, part, term, index, geometry)
            reason = reason or why
        rows.append({"parameter": part.name, "term": term, "note": reason})
        curves.append(curve)
    kept = [curve for curve in curves if curve is not None]
    totals = iter(_read(book, kept) if kept else ())
    for row, curve in zip(rows, curves, strict=True):
        if curve is None:
            continue
        first = next(totals)
        if row["note"]:
            # Left flat, as a closed curve at its straight line is: only a refit can bend it.
            prices, _ = _attempt(_Prices, book, curve, first)
            bent, _ = _attempt(_straight, prices, []) if prices else (None, "")
            row.update(bent | {"k": curve.k} if bent else {})
            continue
        row["k"] = curve.k
        priced, reason = _attempt(_check, book, curve, first, k)
        row.update(priced or {"note": reason})
    # Place rows with something to type first so row 0 is what the caller acts on.
    rows.sort(
        key=lambda row: (
            not row.get("try"),
            -np.nan_to_num(row.get("saves", np.nan), nan=-np.inf),
        )
    )
    table = pd.DataFrame(rows, columns=_COLUMNS)
    table[["try", "values"]] = table[["try", "values"]].fillna("")
    table = table.astype({"k": "Int64", "saves": np.float64, "saves_se": np.float64})
    table.attrs["explained"] = book.explained
    return table


def _asked(k: Any) -> int | None:
    """Validate optional ``k`` as an integer of at least 3 basis functions."""
    if k is None:
        return None
    k = operator.index(k)
    if k < 3:
        raise ValueError(f"k must be at least 3 basis functions, got {k}.")
    return k


# ── SuperGLM adapter ──────────────────────────────────────────────


def _glm_book(model: Any, cluster: Any) -> _Book:
    from superglm._family_link import pair_of
    from superglm.distributions import scale_is_known
    from superglm.model import fit_method
    from superglm.model.cluster_ops import clusters_of
    from superglm.model.fit_state import fitted_lambda2, without_rows
    from superglm.model.reml_execute import _SECOND_SEARCH_MAX_COEFFICIENTS
    from superglm.model.reml_finalize import variance_component_scale
    from superglm.model.reml_setup import strip_qp_constraints
    from superglm.model.report_ops import shape_repaired_feature_names
    from superglm.reml.penalty_algebra import resolve_component_lambda, resolve_group_lambda
    from superglm.solvers._structured.selection import resolve_structured_backend
    from superglm.solvers.dispersion import model_weight_semantics

    if model._result is None:
        raise RuntimeError("Model must be fitted before calling curve_check().")
    if model._dm is None or model._fit_weights is None or model._fit_data_guard is None:
        raise RuntimeError(NOT_RETAINED.format(*without_rows(model)))
    # Older saved models may lack a fit geometry guard; check vector hashes only when one is stored.
    guard = getattr(model, "_fit_geometry_guard", None)
    if getattr(model, "_editor_inference_stale", False) or not (
        guard is None
        or guard.records_vectors(
            model._fit_data_guard.y_snapshot, model._fit_weights, model._fit_offset
        )
    ):
        raise RuntimeError(EDITED)
    if model.selection_penalty_ > 0.0:
        raise RuntimeError(SHRUNK)

    rows, smoothing = _GlmRows(model), fitted_lambda2(model)
    known = scale_is_known(rows.family)
    dispersion = 1.0 if known else float(model.result.phi)
    held = getattr(getattr(model, "_reml_result", None), "heldout", None)
    clusters, note = None, ""
    if cluster is None and model._fit_X_ref is not None:
        # Under cluster=, evaluate curves on those clusters (blocking by run length under horizon=).
        own = clusters_of(model, model._fit_X_ref, rows.weight)
        cluster = None if own is None else np.where(own.codes < 0, -1, own.codes // own.run)
    if cluster is not None:
        clusters = normalize_clusters(cluster, rows.weight)
    elif held is not None and held.form == "groups":
        codes = np.full(len(rows.y), -1, dtype=np.intp)
        codes[held.row] = held.neighbourhood
        clusters = codes, int(held.neighbourhood.max()) + 1
    elif held is not None and held.form != "rows":
        note = _ROWS_INDEPENDENT

    def fitted(group: Any, penalty: str) -> float:
        if not penalty:
            return resolve_group_lambda(smoothing, group.name)
        return resolve_component_lambda(smoothing, group.name, penalty)

    rule = {"reml": "reml", "ncv": "heldout", None: "fixed"}[fit_method.search_criterion(model)]
    given = fit_method.named_starts(model)
    # The smoothing search sets fit-time shape rules aside, so copy the groups without them.
    searched = [replace(group) for group in model._groups]
    ruled = strip_qp_constraints(searched)

    @cache
    def twice(added: float) -> bool:
        # fit_ncv searches from both sides. fit_reml runs a second search up to the coefficient
        # limit unless a random effect or factor smooth uses compact form, or the model has a
        # fit-time rule and a change point to find. Other REML fits keep the flexible-end start.
        # A ``lambda2_init`` mapping leaves either method with one search from its named starts.
        if given or rule != "reml":
            return not given
        width = model._dm.p + round(added)
        return (
            width <= _SECOND_SEARCH_MAX_COEFFICIENTS
            and not (ruled and getattr(model, "_change_points", None) is not None)
            and not resolve_structured_backend(
                list(model._dm.group_matrices),
                searched,
                direct_solve=getattr(model, "_direct_solve", "auto"),
                coefficient_width=width,
                lambda2=smoothing,
                nesting_cache=getattr(model._dm, "_structured_layout_cache", None),
                wall_constrained=pair_of(rows.family, rows.link).mean_space_violation is not None,
            ).use_structured
        )

    part = _Predictor(
        name="",
        index=0,
        specs=model._specs,
        interactions=model._interaction_specs,
        groups=model._groups,
        matrices=model._dm.group_matrices,
        beta=np.asarray(model._solver_pirls_result().beta, dtype=np.float64),
        rule=rule,
        smoothing=fitted,
        scale=1.0 if known else float(variance_component_scale(model).phi),
        link=rows.link,
        start=lambda group, penalty: resolve_component_lambda(given, group.name, penalty),
        twice=twice,
    )
    return _Book(
        rows=rows,
        predictors=[part],
        semantics=model_weight_semantics(model),
        bins=model._n_bins,
        dispersion=dispersion,
        floor=max(_DISPERSIONS * dispersion, _DEVIANCE_SHARE * float(model.result.deviance)),
        explained=float(model._fit_stats.null_deviance - model.result.deviance),
        unread=dict.fromkeys(shape_repaired_feature_names(model), _REPAIRED),
        clusters=clusters,
        note=note,
    )


def glm_curve_check(model: Any, *, k: int | None = None, cluster: Any = None) -> pd.DataFrame:
    """Return the curve-size diagnostic table for a fitted :class:`~superglm.SuperGLM`."""
    return _table(_glm_book(model, cluster), _asked(k)).drop(columns="parameter")


# ── SuperLSS adapter ──────────────────────────────────────────────


def _lss_book(model: Any, cluster: Any) -> _Book:
    from superglm._warn import quiet_warnings
    from superglm.distributional.smoothing.initialization import has_second_start, unscaled_start
    from superglm.distributional.smoothing.loop import _SAME_OBJECTIVE, fit_distributional_efs
    from superglm.model.cluster_ops import read_clusters
    from superglm.reml.cluster_noise import Clusters

    fitted = model._require_fitted()
    state = fitted.fit_state
    if state.retained_rows is None:
        raise RuntimeError(NOT_RETAINED.format("retain_rows=False", "refit with retain_rows=True"))
    if state.hand_edit is not None:
        raise RuntimeError(EDITED)
    rows, weights = _LssRows(fitted), state.retained_rows.likelihood_weights
    # SuperLSS REML starts from the stiff end when expected information scales the start, else from
    # the family's own start. Caller starts override both (``lambdas`` for the penalty components it
    # names, ``initial_lambda`` for the rest); truncated or censored fits without either search from
    # both starts and end in the lowest minimum.
    scaled = rows.expected is not None and getattr(fitted.family, "information_scaled_start", True)
    start, second = math.inf if scaled else unscaled_start(fitted.family, rows.plan), False
    supplied = (model._fit_settings or {}).get("lambdas") or {}
    if state.smoothing is not None:
        config = state.smoothing.config
        start = start if config.initial_lambda is None else config.initial_lambda
        second = has_second_start(rows.family, state.layout, rows.plan, supplied, config)
    clusters = None
    if cluster is not None:
        clusters = retained_clusters(cluster, weights)
    elif model._cluster is not None:
        if model._training_frame is None:
            horizon = model._horizon or 1
            run = Clusters(np.empty(0, np.intp), state.shared_noise.labels, horizon).run
            each = _ONE_A_RUN.format(run, horizon) if run > 1 else ""
            raise RuntimeError(_LABELS_LOST.format(model._cluster, each))
        # As ``_glm_book`` reads them.
        frame = model._training_frame, weights.values
        own = read_clusters(*frame, model._cluster, model._horizon)
        assert own is not None
        clusters = normalize_clusters(own.codes // own.run, weights.values)

    def predictor(index: int) -> _Predictor:
        layout, declared = state.layout.predictors[index], state.compiled_predictors[index]
        beta = np.asarray(fitted.coefficients[layout.coefficient_slice], dtype=np.float64)

        def smoothing(group: Any, penalty: str) -> float:
            return fitted.lambdas.get(f"{declared.name}:{group.name}#{penalty or 'wiggle'}", 0.0)

        def begun(group: Any, penalty: str) -> float:
            return supplied.get(f"{declared.name}:{group.name}#{penalty or 'wiggle'}", start)

        return _Predictor(
            name=declared.name,
            index=index,
            specs=declared.compiled.specs,
            interactions=declared.compiled.interaction_specs,
            groups=layout.groups,
            matrices=layout.design.group_matrices,
            beta=beta[int(layout.intercept_index is not None) :],
            rule="fixed" if state.smoothing is None else "reml",
            smoothing=smoothing,
            scale=1.0,
            link=declared.link,
            start=begun,
            twice=lambda added: second,
        )

    def refit(name: str, start: float) -> tuple[str, str] | None:
        """Refit ``name`` from ``start``; return ``(call, note)`` on a lower LAML, else ``None``.

        Clears terminal held-scale state on ``state.layout`` to match a fresh ``fit_reml`` call,
        keeping caller-supplied ``lambdas`` alongside ``name``. Returns ``None`` on failure,
        non-convergence, or a drop within ``_SAME_OBJECTIVE``; leaves the fitted model unchanged.
        """
        search, lambdas = state.smoothing, {**supplied, name: start}
        free = replace(state.layout, held_slopes=None, held_bend=None, lost=None, informed=None)
        try:
            with quiet_warnings():
                ended = fit_distributional_efs(
                    rows.family,
                    free,
                    rows.y,
                    rows.plan,
                    lambdas=lambdas,
                    solver_config=state.requested_solver_config,
                    efs_config=replace(search.config, lambda_units=()),
                    chunk_size=state.requested_chunk_size,
                )
        except (ArithmeticError, RuntimeError, ValueError):
            return None
        drop = search.objective - ended.objective
        if not ended.converged or drop <= _SAME_OBJECTIVE:
            return None
        typed = json.dumps(lambdas, ensure_ascii=False, default=float)
        return f"fit_reml(X, y, lambdas={typed})", _STRAIGHT.format(drop)

    # A refit places fitted change points again, and ``cluster=`` moves the smoothing after REML.
    searched = state.smoothing is not None and state.result.converged
    searched = searched and state.shared_noise is None and state.change_points is None
    bins = state.requested_n_bins
    explained = state.result.null_objective + state.solver_result.optimizing_log_likelihood
    return _Book(
        rows=rows,
        predictors=[predictor(index) for index in range(len(state.compiled_predictors))],
        semantics=state.weight_contract.semantics,
        bins=dict(bins) if isinstance(bins, Mapping) else bins,
        dispersion=1.0,
        floor=max(_DISPERSIONS, _DEVIANCE_SHARE * float(weights.likelihood_count)),
        explained=2.0 * float(explained),
        unread={},
        clusters=clusters,
        refit=refit if searched else None,
    )


def lss_curve_check(model: Any, *, k: int | None = None, cluster: Any = None) -> pd.DataFrame:
    """Return the curve-size diagnostic table for a fitted :class:`~superglm.SuperLSS`."""
    return _table(_lss_book(model, cluster), _asked(k))
