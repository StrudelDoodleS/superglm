"""PSST interaction screening over a fitted mains model.

PSST (Penalized Smooth Score Test) ranks every candidate pair by how much of
the fitted model's leftover working signal the interaction block the pair
would refit as could absorb at a fixed screening complexity.  One fused O(n)
cell pass per pair, no refits; the confirmatory ``fit_reml`` refit of the
top-ranked pairs is the gate.  The statistic is a ranking score, not a
calibrated p-value.

The ``kind`` column names the interaction class each pair would refit as:
``ti`` (spline x spline), ``spline_cat``, ``cat_cat``, ``numeric_cat``,
``numeric_numeric`` and ``spline_numeric`` (a numeric slope varying along a
spline).  Gridded kinds run through the same cell kernels on a
per-margin ``(codes, support size, menu, penalty)`` description; a categorical
margin is a gridded margin whose menu is the (L, L-1) treatment-contrast block
and whose penalty is absent.  A numeric margin never grids: it enters its probe
linearly and becomes a factor (``screening/_pair_factor``), so such a pair is
exact whenever it is computed and a factor too wide for the pair's blocks is
refused with a NaN row.  Beside a spline, the cells are its distinct values and
the smoothing penalty is the spline's own.  A spline-mode ``OrderedCategorical`` margin rides the
spline arm on its mapped level scores.

``z`` centres and scales the score with the fixed Gaussian reference mean and
variance (twice the sum of squared shrinkage factors); it does not give
candidates identical null tails.  See the screening guide for measured floors.
A pair with no penalty in its block is evaluated at a single rung: ``edf0``
reports the block's achieved rank and ``lambda0`` is 0.

``max_cells`` bounds allocation, and through ``_within_cubic_budget`` also
time: the probe block's dimension ``k`` enters every rung as a ``(k, k)``
decomposition (pivoted QR plus SVD), so per-pair time grows as ``k^3`` where
allocations grow as ``k^2``.  A block too wide to solve inside the budget is
refused with a NaN row, immediately, since binning cannot shrink a basis.

The statistic is reported on the ``T / phi`` scale, with ``phi`` the mains
fit's Pearson dispersion estimate by default (denominator ``sum(w) - edf``
under ``"frequency"`` weights, positive-weight rows minus ``edf`` under
``"prior"``), so the screen and the published fit share one scale.

Per-feature work (unique support, codes, marginal menus and penalties) is
cached for the whole sweep, so an all-pairs screen builds each feature's
marginal once, at the cost of holding those arrays in memory.
"""

from __future__ import annotations

import copy
from itertools import combinations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from superglm._frame import as_eager_frame
from superglm.distributions import prior_weights_in_normalizer, validate_response
from superglm.dm_builder import (
    interaction_parent_has_ranges,
    knot_geometry_weight,
    resolve_discrete_n_bins,
    should_discretize,
)
from superglm.features._spline_knots import row_quantile_knots
from superglm.features.categorical import (
    Categorical,
    _codes_against,
    _resolve_categorical_labels,
)
from superglm.features.constraint import reaches_interactions
from superglm.features.missing import labelled, numbers_of, require_value, valued
from superglm.features.numeric import Numeric, number_scale
from superglm.features.ordered_categorical import (
    OrderedCategorical,
    resolve_interaction_parent,
)
from superglm.features.piecewise import Piecewise
from superglm.features.polynomial import Polynomial
from superglm.features.spline import _SplineBase
from superglm.model.fit_state import given_weights
from superglm.offset_input import offset_frame
from superglm.screening import (
    numeric_cat_factor,
    numeric_numeric_factor,
    pair_cell_moments,
    pair_design_factor,
    penalized_score_statistic_ladder,
    working_score,
)
from superglm.screening._overlap import tensor_penalty_root
from superglm.screening._structured import (
    _StructuredBudgetExceededError,
    spline_cat_moments,
    structured_ladder,
)
from superglm.solvers.dispersion import (
    model_weight_semantics,
    pearson_dispersion_denominator,
)

_RESULT_COLUMNS = [
    "feature_a",
    "feature_b",
    "kind",
    "statistic",
    "z",
    "edf0",
    "lambda0",
    "n_cells",
    "approx",
]

# A class of allocation max_cells alone does not bound: one scaling with a
# margin's SUPPORT times the other margin's basis dimension squared, or with a
# tensor width squared.  Two gates charge against this factor: the arrow kernel's
# (n_a, k_s, k_s) stack in _within_structured_cells and the dense
# (k_l*k_r, k_l*k_r) block a gridded pair reduces to.  _within_budget keeps its
# term at 4 only because it decides admissions.  The marginal dimension is
# estimated from the parent spec's k, a guard-grade bound.
_INTERMEDIATE_BUDGET_FACTOR = 4

# Every budget above bounds an ALLOCATION.  Per-pair TIME is cubic in the probe
# block's dimension k (each rung takes a (k, k) decomposition), and the
# allocation budgets alone admit blocks whose solve costs minutes.  The
# ceilings are k^3 <= _CUBIC_BUDGET_FACTOR * max_cells for an unpenalized block
# and the same budget against _PENALIZED_LADDER_COST times the work for a
# penalized one.  The penalized ladder shares ONE simultaneous diagonalization
# of the pencil (V_eff, S) across its rungs, so edf(lambda) and T(lambda) are
# closed forms and its cost is close to an unpenalized block's.  At the default
# max_cells this admits k <= 1709 unpenalized and k <= 1357 penalized.  Raising
# max_cells lifts both.  The constants are dimensional, so they decide which
# pairs are admitted; changing them changes scope.
_CUBIC_BUDGET_FACTOR = 1000
_PENALIZED_LADDER_COST = 2

# Every constant above budgets a DENSE block.  A spline x categorical pair
# refused by them is retried through the arrow kernel (screening/_structured.py),
# whose cost is linear in the level count.  _within_structured_budget and
# _within_structured_cells bound allocations, which grow as k_s^2, and
# _structured_evaluation_allowance limits factor passes using a cubic work proxy.
# The stable profiled-trace setup is deducted from that work ceiling before any
# endpoint evaluations are admitted, and two level-sized stacks (the persistent
# curvature blocks and one additive suffix stack) are charged explicitly.
_STRUCTURED_BUDGET_FACTOR = 2
_STRUCTURED_CUBIC_BUDGET_FACTOR = 50


def _structured_evaluation_allowance(max_cells, n_a, k_s, n_levels):
    """Factor passes left under the dimensional work estimate.

    This is a count of passes, not a certified floating-operation budget.
    Variance passes add contractions and a QR tree to the ordinary pass;
    see ``notes/research/2026-09-psst-reference-variance.md``.
    """
    max_cells, n_a, k_s, n_levels = (
        int(max_cells),
        int(n_a),
        int(k_s),
        int(n_levels),
    )
    per_evaluation = n_levels * (k_s + 1) ** 3
    setup_work = 2 * n_a * n_levels * k_s**2 + 7 * per_evaluation
    remaining = _STRUCTURED_CUBIC_BUDGET_FACTOR * max_cells - setup_work
    return max(remaining, 0) // max(per_evaluation, 1)


def _quantile_binned(x, bins, geometry_weight):
    """Replace x by per-bin mean representatives on an empirical quantile grid.

    Screening-only lossy compression for continuous covariates whose joint
    support would blow the cell budget: the spline basis is evaluated at the
    within-bin mean, so the probe sees the same marginal geometry at <= bins
    support points.  Never applied when the pair fits the budget exactly.
    """
    edges = row_quantile_knots(x, bins - 1, geometry_weight)
    codes = np.searchsorted(edges, x, side="right")
    _, codes = np.unique(codes, return_inverse=True)
    if geometry_weight is None:
        reps = np.bincount(codes, weights=x) / np.bincount(codes)
    else:
        mass = np.bincount(codes, weights=geometry_weight)
        shares = geometry_weight / mass[codes]
        reps = np.bincount(codes, weights=x * shares)
    return reps[codes]


def _validated_budgets(edf0) -> tuple[float, ...]:
    budgets = np.atleast_1d(np.asarray(edf0, dtype=np.float64)).ravel()
    if budgets.size == 0:
        raise ValueError("edf0 must be a positive budget or a non-empty sequence of budgets")
    if not np.all(np.isfinite(budgets)) or np.any(budgets <= 0.0):
        raise ValueError(f"edf0 budgets must be finite and positive, got {edf0!r}")
    return tuple(float(b) for b in budgets)


def _penalty_orders(spec) -> tuple[int, ...]:
    """Return the penalty orders (``m=``) of a spline, or of an ordered term's inner spline."""
    curve = spec._spline if isinstance(spec, OrderedCategorical) else spec
    return getattr(curve, "_m_orders", ())


def _margin_kind(spec) -> str | None:
    """Classify a fitted spec for screening; None means not screenable."""
    if interaction_parent_has_ranges(spec) or len(_penalty_orders(spec)) > 1:
        return None
    if isinstance(spec, _SplineBase):
        return "spline"
    if isinstance(spec, OrderedCategorical):
        # A term with specials= is refused here, before any column is read: a special
        # is a free level with no position on the spline axis, so
        # ``resolve_interaction_parent`` refuses it and would abort the whole sweep.
        if spec.has_specials:
            return None
        # A spline-mode OC is a spline through the level values and screens like one.
        # Step mode has no interaction target, and a Piecewise/Polynomial inner basis is
        # an unpenalized parametric block the interaction classes cannot host.
        if spec.basis == "spline" and spec._spline is not None and spec.basis_kind == "spline":
            return "spline"
        return None
    if isinstance(spec, Categorical):
        # Guard: Categorical.build raises below two levels, so this is unreachable from
        # screen_interactions; it keeps a (1, 0) contrast menu from reaching the kernels.
        return "categorical" if len(spec._levels) >= 2 else None
    if isinstance(spec, Numeric):
        return "numeric"
    return None


def _deferral_reason(spec) -> str:
    """Why a fitted main effect has no screenable margin.

    Called only for names ``_margin_kind`` refused; the reason is reported on
    ``table.attrs["deferred_features"]`` and in the candidates error.
    """
    if interaction_parent_has_ranges(spec):
        return "polynomial_ranges margins are deferred: SuperGLM cannot refit interactions on them"
    if len(orders := _penalty_orders(spec)) > 1:
        return (
            f"spline margins with multiple penalty orders (m={orders}) are deferred: "
            "interaction screening requires one penalty order per spline margin; refit the "
            "main effect with a single order (such as m=2) to screen its pairs"
        )
    if isinstance(spec, OrderedCategorical):
        if spec.has_specials:
            return (
                "OrderedCategorical with specials= is deferred: a special is a free "
                "level with no position on the spline axis, so the margin has no "
                "score to grid on; screening the pair needs composite margins"
            )
        # Mirror ``_margin_kind``'s disjunction (``basis != "spline" OR _spline is
        # None``) rather than assuming its complement.
        if spec.basis != "spline":
            return (
                "step-mode OrderedCategorical is deferred: the one-hot geometry, "
                "removed in 0.24.0, has no marginal smooth to cross with"
            )
        if spec._spline is not None and spec.basis_kind != "spline":
            return (
                f"OrderedCategorical(basis={type(spec._basis_spline).__name__}(...)) "
                "margins are deferred: the inner basis is an unpenalized parametric "
                "block, not a penalized marginal smooth, so no interaction class "
                "refits the pair"
            )
        return (
            "OrderedCategorical is deferred: no inner spline was built, so the term "
            "has no marginal smooth to cross with"
        )
    if isinstance(spec, Piecewise):
        return (
            "Piecewise margins are deferred: the hat basis is not a penalized marginal "
            "smooth, so no interaction class refits the pair. A per-level piecewise "
            "(Piecewise x Categorical) is the natural extension and is not built yet"
        )
    if isinstance(spec, Polynomial):
        return (
            "Polynomial margins are deferred: the basis is not a penalized marginal "
            "smooth, so no interaction class refits the pair"
        )
    return f"{type(spec).__name__} margins are deferred: no screenable margin"


# Every margin pair maps to the interaction kind it refits as.
_PAIR_KINDS = {
    frozenset(("spline",)): "ti",
    frozenset(("spline", "categorical")): "spline_cat",
    frozenset(("numeric", "categorical")): "numeric_cat",
    frozenset(("categorical",)): "cat_cat",
    frozenset(("numeric",)): "numeric_numeric",
    frozenset(("spline", "numeric")): "spline_numeric",
}


def _pair_kind(kind_a: str, kind_b: str) -> str:
    return _PAIR_KINDS[frozenset((kind_a, kind_b))]


def _validated_pairs(candidates, margin_kinds, fitted_pairs, deferred_features):
    if candidates is None:
        # A pair the model already fits as an interaction is not a candidate: the
        # confirmation workflow would fail with "interaction already added".
        return [
            pair for pair in combinations(margin_kinds, 2) if frozenset(pair) not in fitted_pairs
        ]
    pairs = []
    for raw in candidates:
        pair = tuple(raw)
        if len(pair) == 2 and pair[0] != pair[1]:
            # A name the model fitted but cannot screen is deferred, not a typo; the reason
            # quoted is the one the result table reports.
            deferred_names = sorted((name for name in pair if name in deferred_features), key=repr)
            if deferred_names:
                detail = "; ".join(f"{n} — {deferred_features[n]}" for n in deferred_names)
                raise ValueError(
                    f"candidates entry {raw!r} names fitted feature(s) "
                    f"{deferred_names} that have no screenable margin: {detail}"
                )
        if len(pair) != 2 or pair[0] == pair[1] or not set(margin_kinds).issuperset(pair):
            raise ValueError(
                "candidates entries must pair two distinct screenable fitted "
                f"features; got {raw!r} (screenable features: "
                f"{sorted(margin_kinds, key=repr)})"
            )
        if frozenset(pair) in fitted_pairs:
            raise ValueError(
                f"candidates entry {raw!r} is already fitted as an interaction; "
                "screening profiles only the parent mains and cannot re-screen it"
            )
        pairs.append(pair)
    return pairs


def _categorical_codes(spec, x_raw) -> tuple[np.ndarray, int]:
    """Dense 0-based codes over the whole level UNIVERSE, in ``spec._levels`` order.

    Applies the fitted spec's grouping collapse and out-of-universe validation,
    so the grid includes the base level and any level pinned to base.
    """
    x = _resolve_categorical_labels(
        labelled(spec, x_raw),
        spec._grouping,
        known_levels=set(spec._levels),
    )
    codes = _codes_against(x, spec._levels)
    if codes.size and codes.min() < 0:
        # Defensive: label resolution already rejects anything outside the universe.
        raise ValueError(
            "screen_interactions found categorical values outside the declared "
            f"level universe {list(spec._levels)}"
        )
    return codes, len(spec._levels)


def _contrast_menu(spec) -> np.ndarray:
    """Treatment-contrast menu; base and pinned levels' rows are all zeros.

    Column ``j`` indicates ``spec._non_base[j]``, matching the main effect's
    column order.  Width follows ``_non_base``, not ``L - 1``.
    """
    position = {lev: i for i, lev in enumerate(spec._levels)}
    menu = np.zeros((len(position), len(spec._non_base)), dtype=np.float64)
    for j, lev in enumerate(spec._non_base):
        menu[position[lev], j] = 1.0
    return menu


def _contrast_rows(spec) -> np.ndarray:
    """The one row each contrast column indicates (the one-hot menu as indices).

    Gives the structured kernel ``L - 1`` integers instead of an ``(L, L - 1)``
    block of doubles.
    """
    position = {lev: i for i, lev in enumerate(spec._levels)}
    return np.fromiter(
        (position[lev] for lev in spec._non_base), dtype=np.intp, count=len(spec._non_base)
    )


def _marginal_width_estimate(spec) -> int:
    """Guard-grade marginal width from the parent spline's geometry.

    Takes the margin's effective spec (an OrderedCategorical resolves to its inner
    spline first).  Biased low on purpose: an under-estimate self-heals through the
    post-menu recheck, an over-estimate would wrongly bin or skip a pair.
    ``n_knots`` floors the centred marginal width of every built-in kind.
    Categorical and numeric widths are exact.
    """
    if isinstance(spec, Categorical):
        # _non_base, not L - 1: pinned levels carry no main-effect column, and
        # an over-estimate here skips a pair the budget actually admits.
        return max(len(spec._non_base), 1)
    if isinstance(spec, Numeric):
        return 1
    n_knots = getattr(spec, "n_knots", None)
    if n_knots is not None:
        # n_knots floors every built-in kind including degree-0 ps/bs
        # (centered width n_knots + degree) and minimum-k cr (n_knots + 1);
        # any floor above the true width is a terminal over-estimate.
        return max(int(n_knots), 1)
    return 1


def _select_flag(specs, name) -> bool:
    """Whether a parent smooth carries a double-penalty ``select=True`` flag."""
    # Only spline margins carry a double-penalty flag; an OC margin's lives on its
    # inner spline.  Unwrapped rather than resolved, so an unbuildable parent is
    # named before any covariate is read.
    spec = specs[name]
    if isinstance(spec, OrderedCategorical):
        spec = spec._spline
    return bool(getattr(spec, "select", False))


def _pair_on_own_bases(specs, feat_a, feat_b) -> bool:
    """Whether the pair's refit builds its margins on its parents' own bases.

    It does when either parent's rules reach its interactions
    (``interaction_spline_spec``), and the probe spans what the refit builds.
    """
    return any(reaches_interactions(specs[name]) for name in (feat_a, feat_b))


def _pair_penalty(S_a, S_b, k_a: int, k_b: int):
    """A factor of the pair's block penalty, or None when it has none.

    ``tensor_penalty_root(S, 0)`` factors ``kron(S, I)``, the per-level penalty a
    varying-coefficient refit applies.  The root is used rather than the assembly
    because an eigendecomposition of the assembly resolves an exactly-null
    direction only to the assembled dimension's round-off.
    """
    if S_a is None and S_b is None:
        return None
    return tensor_penalty_root(
        np.zeros((k_a, k_a)) if S_a is None else S_a,
        np.zeros((k_b, k_b)) if S_b is None else S_b,
    )


def _within_budget(max_cells: int, n_a: int, n_b: int, k_a: int, k_b: int) -> bool:
    """Whether a gridded pair's cell table and curvature intermediates fit ``max_cells``."""
    cells_ok = n_a * n_b <= max_cells
    inter_ok = n_a * k_b * k_b + n_b * k_a * k_a <= _INTERMEDIATE_BUDGET_FACTOR * max_cells
    return cells_ok and inter_ok


def _numeric_margin_within_budget(max_cells: int, k_g: int) -> bool:
    """Budget a numeric x gridded pair before its contrast menu is built.

    A z-moment pair allocates no cell grid; holding the ``(k_g + 2)^2`` overlap
    block to ``max_cells`` bounds its factor and merge temporaries.
    """
    return (k_g + 2) ** 2 <= max_cells


def _within_cubic_budget(max_cells: int, k: int, penalized: bool) -> bool:
    """Budget the pair's cubic ``(k, k)`` solve time against ``max_cells``.

    A penalised block is charged ``_PENALIZED_LADDER_COST`` times the work; the
    constants are documented at the top of this module.
    """
    work = (_PENALIZED_LADDER_COST if penalized else 1) * int(k) ** 3
    return work <= _CUBIC_BUDGET_FACTOR * max_cells


def _within_structured_budget(max_cells: int, k_s: int, n_levels: int) -> bool:
    """Budget the arrow kernel's persistent and suffix ``(n_levels, k_s + 1, k_s + 1)`` stacks."""
    live_stack_cells = 2 * int(n_levels) * (int(k_s) + 1) ** 2
    return live_stack_cells <= _STRUCTURED_BUDGET_FACTOR * max_cells


def _within_structured_cells(max_cells: int, n_a: int, n_levels: int, k_s: int) -> bool:
    """Budget a structured pair's cell table and ``(n_a, k_s, k_s)`` curvature stack."""
    cells_ok = int(n_a) * int(n_levels) <= max_cells
    inter_ok = int(n_a) * int(k_s) ** 2 <= _INTERMEDIATE_BUDGET_FACTOR * max_cells
    return cells_ok and inter_ok


def _sort_binnable(binnable: list) -> list:
    """Order candidate margins largest-first with the 0.40 label tie-break."""
    try:
        # A size tie breaks on the labels' own order, as on 0.40.
        return sorted(binnable, reverse=True)
    except TypeError:
        # Labels that do not order (0 and "z") break it on their text.
        return sorted(binnable, key=lambda item: (item[0], str(item[1])), reverse=True)


def _nan_row(feat_a, feat_b, kind: str, n_cells: int, approx: bool) -> tuple:
    """Refused or degenerate candidate row with NaN scores."""
    return (feat_a, feat_b, kind, np.nan, np.nan, np.nan, np.nan, n_cells, approx)


def _best_rung_row(
    feat_a,
    feat_b,
    kind: str,
    results,
    *,
    phi_hat: float,
    n_cells: int,
    approx: bool,
) -> tuple:
    """Select the highest-``z`` valid rung on the ``T / phi`` scale, or return a NaN row."""
    best_z, best = -np.inf, None
    for result in results:
        if not result.edf0 > 0.0 or not result.reference_variance > 0.0:
            # A rung that resolved no direction has no test to run, and the normalisation
            # would report z = inf and sort an uninformative pair to the top.  This is a
            # pure arithmetic guard (rank 0), not a weak-identification threshold.
            continue
        statistic = result.statistic / phi_hat
        z = (statistic - result.edf0) / np.sqrt(result.reference_variance)
        if z > best_z:
            best_z, best = z, (statistic, result.edf0, result.lambda0)
    if best is None:
        return _nan_row(feat_a, feat_b, kind, n_cells, approx)
    return (feat_a, feat_b, kind, best[0], best_z, best[1], best[2], n_cells, approx)


class _MarginStore:
    """Per-sweep cache of screening columns, supports, menus and penalties."""

    def __init__(self, model, frame, margin_kinds: dict, *, screen_bins: int) -> None:
        self.model = model
        self.frame = frame
        self.n_rows = len(frame)
        self.margin_kinds = margin_kinds
        self.screen_bins = screen_bins
        # Discretisation is decided per spec (spec.discrete overrides the model flag)
        # and is lossless when a margin's cardinality fits its bin count, so approx
        # flags only a refit whose basis differs from the probe.
        self.model_discrete = bool(getattr(model, "_discrete", False))
        self.n_bins_config = getattr(model, "_n_bins", 256)
        self.geometry_weight: np.ndarray | None = None
        self.positive_rows: np.ndarray | None = None
        self._raw_x: dict[str, np.ndarray] = {}
        self._raw_labels: dict[str, np.ndarray] = {}
        self._spread_cache: dict[str, np.ndarray | None] = {}
        self._source_cache: dict[str, tuple] = {}
        self._support_cache: dict[tuple[str, bool], dict] = {}
        self._marginal_cache: dict[tuple[str, bool, bool], tuple[np.ndarray, np.ndarray]] = {}
        self._level_cache: dict[str, tuple[np.ndarray, int]] = {}
        self._contrast_cache: dict[str, np.ndarray] = {}
        self._refit_sizes: dict[str, int] = {}
        # Blank-row masks for opted-in numeric columns that contain blanks.
        self.blank: dict[str, np.ndarray] = {}

    def attach_geometry(self, weights: np.ndarray) -> None:
        """Store positive-row geometry weights and clear support/marginal caches."""
        self.weights = weights
        geometry_weight = knot_geometry_weight(weights, model_weight_semantics(self.model))
        positive_rows = geometry_weight > 0.0
        if np.all(positive_rows):
            self.positive_rows = None
        else:
            self.positive_rows = positive_rows
            geometry_weight = geometry_weight[positive_rows]
        self.geometry_weight = None if np.all(geometry_weight == 1.0) else geometry_weight
        self._support_cache, self._marginal_cache, self._spread_cache = {}, {}, {}

    def prefetch_pairs(self, pairs) -> None:
        """Read and validate every feature referenced by ``pairs`` ahead of scoring."""
        for name in sorted({name for pair in pairs for name in pair}, key=repr):
            # Categorical margins are read through their level labels, others through their
            # resolved source; reading all here keeps validation ahead of every statistic.
            if self.margin_kinds[name] == "categorical":
                self.raw_object(name)
            else:
                self.source(name)

    def raw_numeric(self, name) -> np.ndarray:
        """Cached finite float64 column array for a numeric or spline feature."""
        if name not in self._raw_x:
            x = numbers_of(self.model._specs[name], self.frame.column_array(name))
            x = self._valued(name, x)
            if not np.all(np.isfinite(x)):
                raise ValueError(
                    f"screen_interactions requires finite covariates; {name!r} contains "
                    "non-finite values"
                )
            self._raw_x[name] = x
        return self._raw_x[name]

    def in_spreads(self, name) -> np.ndarray | None:
        """Return ``(z - centre) / spread`` so the column's scale does not affect numerical rank.

        Returns ``None`` when positive-weight rows take only one distinct value.
        """
        if name not in self._spread_cache:
            z = self.raw_numeric(name)
            rows = slice(None) if self.positive_rows is None else self.positive_rows
            scale = number_scale(z[rows], self.geometry_weight)
            self._spread_cache[name] = (z - scale.centre) / scale.spread if scale.spread else None
        return self._spread_cache[name]

    def _valued(self, name, x: np.ndarray) -> np.ndarray:
        """Replace blanks in opted-in numeric ``x`` with a placeholder and record ``self.blank[name]``."""
        rows = valued(self.model._specs[name], x)
        if isinstance(rows, slice) or rows.all():
            return x
        require_value(name, rows)
        self.blank[name] = ~rows
        return np.where(rows, x, x[rows][0])

    def leaving_out(self, gap: np.ndarray) -> _MarginStore:
        """Return a shallow copy of this store with geometry weights zeroed on ``gap``."""
        margins = copy.copy(self)
        margins.attach_geometry(np.where(gap, 0.0, self.weights))
        return margins

    def raw_object(self, name) -> np.ndarray:
        """Cached column in native labels without float cast or finiteness gate."""
        if name not in self._raw_labels:
            self._raw_labels[name] = np.asarray(self.frame.column_array(name)).ravel()
        return self._raw_labels[name]

    def source(self, name) -> tuple:
        """Cached ``(effective_spec, x_values)`` for a spline or numeric margin."""
        if name not in self._source_cache:
            spec = self.model._specs[name]
            if isinstance(spec, OrderedCategorical):
                eff_spec, x = resolve_interaction_parent(spec, self.raw_object(name))
                x = self._valued(name, x)
                if not np.all(np.isfinite(x)):
                    raise ValueError(
                        f"screen_interactions requires finite covariates; {name!r} "
                        "maps to non-finite scores"
                    )
                self._source_cache[name] = (eff_spec, x)
            else:
                self._source_cache[name] = resolve_interaction_parent(spec, self.raw_numeric(name))
        return self._source_cache[name]

    def spec(self, name):
        """Effective spec whose geometry this margin's block is built from."""
        if self.margin_kinds[name] == "categorical":
            return self.model._specs[name]
        return self.source(name)[0]

    def support(self, name, binned: bool) -> dict:
        """Compact unique support, row codes and geometry counts for one spline margin."""
        key = (name, binned)
        if key not in self._support_cache:
            x = self.source(name)[1]
            if self.positive_rows is not None:
                x = x[self.positive_rows]
            if binned:
                x = _quantile_binned(x, self.screen_bins, self.geometry_weight)
            uniq, codes, counts = np.unique(x, return_inverse=True, return_counts=True)
            if self.geometry_weight is not None:
                counts = np.bincount(codes, weights=self.geometry_weight)
            if self.positive_rows is not None:
                # The moment kernels need one code per row. Zero-weight rows
                # carry no moments, so they can point at the first support.
                full_codes = np.zeros(self.n_rows, dtype=codes.dtype)
                full_codes[self.positive_rows] = codes
                codes = full_codes
            self._support_cache[key] = {
                "x": x,
                "uniq": uniq,
                "codes": codes,
                "counts": counts,
                "n": len(uniq),
            }
        return self._support_cache[key]

    def refit_support_size(self, name) -> int:
        """Full-column unique count used to check whether a refit discretises lossily."""
        support = self.support(name, False)
        if self.positive_rows is None:
            return support["n"]
        if name not in self._refit_sizes:
            # Fit-time interaction discretisation bins the full column.
            self._refit_sizes[name] = np.unique(self.source(name)[1]).size
        return self._refit_sizes[name]

    def spline_marginal(self, name, binned: bool, own_basis: bool) -> tuple[np.ndarray, np.ndarray]:
        """Cached ``(menu, penalty)`` built on the margin's compact support."""
        key = (name, binned, own_basis)
        if key not in self._marginal_cache:
            from superglm.features.interaction import TensorInteraction, _normalize_tensor_penalty

            s = self.support(name, binned)
            spec = self.spec(name)
            if getattr(spec, "select", False):
                # Only ``spline_numeric`` reaches here with ``select=True``; score under its
                # roughness penalty alone, matching the un-selected spline basis.
                spec = copy.copy(spec)
                spec.select = False
            m = TensorInteraction._marginal_from_spec(
                spec,
                s["x"],
                None,
                support=s["uniq"],
                counts=s["counts"],
                geometry_weight=self.geometry_weight,
                # The ladder's high edge reads the formed penalty's null residue.
                root_coordinates=False,
                own_basis=own_basis,
            )
            S = _normalize_tensor_penalty(m.penalty) if m.normalize_penalty else m.penalty
            basis = m.basis
            menu = np.asarray(basis.todense() if sp.issparse(basis) else basis, dtype=np.float64)
            self._marginal_cache[key] = (menu, S)
        return self._marginal_cache[key]

    def categorical_levels(self, name) -> tuple[np.ndarray, int]:
        """Cached 0-based level codes and universe size for a categorical margin."""
        if name not in self._level_cache:
            self._level_cache[name] = _categorical_codes(
                self.model._specs[name], self.raw_object(name)
            )
        return self._level_cache[name]

    def categorical_contrast(self, name) -> np.ndarray:
        """Cached treatment-contrast menu for a categorical margin."""
        if name not in self._contrast_cache:
            self._contrast_cache[name] = _contrast_menu(self.model._specs[name])
        return self._contrast_cache[name]

    def margin_support(self, name, binned: bool) -> tuple[np.ndarray, int]:
        """``(codes, support_size)`` for one margin without building its menu."""
        if self.margin_kinds[name] == "categorical":
            return self.categorical_levels(name)
        s = self.support(name, binned)
        return s["codes"], s["n"]

    def margin(self, name, binned: bool, own_basis: bool = False) -> tuple:
        """``(codes, support_size, menu, penalty)`` for one margin."""
        codes, n = self.margin_support(name, binned)
        if self.margin_kinds[name] == "categorical":
            return codes, n, self.categorical_contrast(name), None
        menu, S = self.spline_marginal(name, binned, own_basis)
        return codes, n, menu, S

    def refit_binned_margins(self, kind: str, feat_a, feat_b) -> list:
        """Margins whose basis the confirmatory refit would discretise."""
        # By design: a numeric margin has no basis to bin, so numeric_cat and
        # numeric_numeric can never contribute a binned margin.
        if kind not in ("ti", "spline_cat", "spline_numeric"):
            return []
        splines = [
            name
            for name in (feat_a, feat_b)
            if self.margin_kinds[name] == "spline"
            and should_discretize(self.spec(name), self.model_discrete)
        ]
        if kind == "ti" and len(splines) < 2:
            return []
        # A numeric partner is binned alongside its spline parent when the spline bins.
        return [feat_a, feat_b] if kind == "spline_numeric" and splines else splines

    def pair_refits_discrete(self, kind: str, feat_a, feat_b) -> bool:
        """Whether the confirmatory refit would discretise at least one margin lossily."""
        # An OrderedCategorical parent refuses fit-time discretisation: it already lives
        # on at most n_levels score points, so the refit sees the probe's own basis.
        if any(
            isinstance(self.model._specs[name], OrderedCategorical) for name in (feat_a, feat_b)
        ):
            return False
        return any(
            self.refit_support_size(name)
            > resolve_discrete_n_bins(name, self.spec(name), self.n_bins_config)
            for name in self.refit_binned_margins(kind, feat_a, feat_b)
        )


class _InteractionScreener:
    """Scores candidate interaction pairs against one fitted mains working state."""

    def __init__(
        self,
        margins: _MarginStore,
        *,
        score: np.ndarray,
        working_weights: np.ndarray,
        phi_hat: float,
        budgets: tuple[float, ...],
        max_cells: int,
    ) -> None:
        self.margins = margins
        self.blank = margins.blank
        self.score = score
        self.working_weights = working_weights
        self.phi_hat = phi_hat
        self.budgets = budgets
        self.max_cells = max_cells

    def score_pair(self, feat_a, feat_b) -> tuple:
        """Route and score one validated candidate pair, returning its result row."""
        # Dispatch before any raw-column or support access, so a deferred kind
        # surfaces as its own error rather than a dtype failure downstream.
        kind = _pair_kind(self.margins.margin_kinds[feat_a], self.margins.margin_kinds[feat_b])
        gap = self.blank_rows(feat_a, feat_b)
        if gap.any():
            if not np.any(self.margins.weights[~gap] > 0.0):
                return _nan_row(feat_a, feat_b, kind, 0, False)
            both = copy.copy(self)
            both.margins, both.blank = self.margins.leaving_out(gap), {}
            both.score = np.where(gap, 0.0, self.score)
            both.working_weights = np.where(gap, 0.0, self.working_weights)
            return both.score_pair(feat_a, feat_b)
        if kind == "spline_numeric":
            return self._score_slope(feat_a, feat_b)
        if kind in ("numeric_cat", "numeric_numeric"):
            return self._score_numeric_pair(feat_a, feat_b, kind)
        return self._score_gridded_pair(feat_a, feat_b, kind)

    def blank_rows(self, *names) -> np.ndarray:
        """Return a boolean mask of rows blank in any numeric column among ``names``."""
        gaps = [self.blank[name] for name in names if name in self.blank]
        return np.any(gaps, axis=0) if gaps else np.zeros(1, dtype=bool)

    def _finish_pair(
        self,
        feat_a,
        feat_b,
        kind: str,
        *,
        factor,
        S_root,
        structured_results,
        n_cells: int,
        approx: bool,
    ) -> tuple:
        """Evaluate the dense ladder when needed and pick the highest-``z`` rung."""
        # An unpenalised block has no bandwidth to scan: every rung returns the same
        # rank, statistic and lambda0=0, so one rung is the ladder.  A penalty whose
        # directions are all round-off arrives as an empty root.
        penalized = structured_results is None and S_root is not None and S_root.size > 0
        # The whole ladder shares one decomposition, clamped rungs included.  The pencil
        # that turns edf(lambda) and T(lambda) into closed forms depends on neither
        # lambda nor edf0, so every rung after the first costs O(k).  Recomputing rungs
        # that clamp to an identical triple cannot displace the incumbent, since the
        # comparison below is strict.
        results = structured_results
        if results is None:
            results = penalized_score_statistic_ladder(
                factor,
                S_root,
                budgets=tuple(float(b) for b in (self.budgets if penalized else self.budgets[:1])),
            )
        return _best_rung_row(
            feat_a,
            feat_b,
            kind,
            results,
            phi_hat=self.phi_hat,
            n_cells=n_cells,
            approx=approx,
        )

    def _score_slope(self, feat_a, feat_b) -> tuple:
        """Score a ``spline_numeric`` pair using distinct spline values as cells and profiling ``z**2``."""
        store = self.margins
        curve, number = (
            (feat_a, feat_b) if store.margin_kinds[feat_a] == "spline" else (feat_b, feat_a)
        )
        n_cells, z = store.support(curve, False)["n"], store.in_spreads(number)
        # Bin distinct spline values only when they exceed the cell budget.
        binned = n_cells > max(self.max_cells, store.screen_bins)
        approx = binned or store.pair_refits_discrete("spline_numeric", feat_a, feat_b)
        if n_cells == 1 or z is None:  # Constant curve or number carries no varying slope.
            return _nan_row(feat_a, feat_b, "spline_numeric", n_cells, approx)
        own_basis = _pair_on_own_bases(store.model._specs, feat_a, feat_b)
        codes, n_cells, menu, S = store.margin(curve, binned, own_basis)
        k = menu.shape[1]
        if not (
            _numeric_margin_within_budget(self.max_cells, k)
            and _within_cubic_budget(self.max_cells, k, True)
        ):
            return _nan_row(feat_a, feat_b, "spline_numeric", n_cells, approx)
        factor = numeric_cat_factor(
            codes,
            n_cells,
            menu,
            z,
            self.score,
            self.working_weights,
            square=True,
        )
        # If the interaction has no direction left after profiling the mains and ``z**2``,
        # the remainder is floating-point noise that would produce spurious large scores.
        if penalized_score_statistic_ladder(factor, None)[0].edf0 == 0.0:
            return _nan_row(feat_a, feat_b, "spline_numeric", n_cells, approx)
        return self._finish_pair(
            feat_a,
            feat_b,
            "spline_numeric",
            factor=factor,
            S_root=_pair_penalty(S, None, k, 1),
            structured_results=None,
            n_cells=n_cells,
            approx=approx,
        )

    def _score_numeric_pair(self, feat_a, feat_b, kind: str) -> tuple:
        """Score a ``numeric_numeric`` or ``numeric_cat`` pair from exact z-moments."""
        # A numeric margin enters the probe linearly: z-weighted moments over the other
        # margin's cells are exact sufficient statistics, with no grid to bin or budget
        # and no penalty, so one rung is the ladder.  Refusal (a factor too wide for its
        # own blocks) is the only degradation.
        approx = False
        if kind == "numeric_numeric":
            factor = numeric_numeric_factor(
                self.margins.raw_numeric(feat_a),
                self.margins.raw_numeric(feat_b),
                self.score,
                self.working_weights,
            )
            # Two numerics contract to a five-column design whatever the
            # supports, so no cell table stands behind them.
            n_cells = 1
        else:
            num_name, cat_name = (
                (feat_a, feat_b)
                if self.margins.margin_kinds[feat_a] == "numeric"
                else (feat_b, feat_a)
            )
            codes_g, n_g = self.margins.margin_support(cat_name, False)
            # The factor's levels are the cells: the numeric side contributes
            # z-moments within them rather than cells of its own.
            n_cells = n_g
            # Exact, not an estimate: a factor margin's contrast menu is
            # (L, L-1) wide, so the gate needs no post-menu recheck.
            k_g = _marginal_width_estimate(self.margins.spec(cat_name))
            if not (
                _numeric_margin_within_budget(self.max_cells, k_g)
                # ... and the (L-1)-wide blocks must be solvable in
                # bounded time, not merely allocatable: the pair's own
                # factorisations are cubic in the same width.
                and _within_cubic_budget(self.max_cells, k_g, False)
            ):
                return _nan_row(feat_a, feat_b, kind, n_cells, approx)
            _, _, menu_g, _ = self.margins.margin(cat_name, False)
            factor = numeric_cat_factor(
                codes_g,
                n_g,
                menu_g,
                self.margins.raw_numeric(num_name),
                self.score,
                self.working_weights,
            )
        return self._finish_pair(
            feat_a,
            feat_b,
            kind,
            factor=factor,
            S_root=None,
            structured_results=None,
            n_cells=n_cells,
            approx=approx,
        )

    def _score_gridded_pair(self, feat_a, feat_b, kind: str) -> tuple:
        """Route a gridded pair between dense factors and the ``spline_cat`` arrow kernel."""
        # Assemble with the categorical margin last so a mixed pair's penalty is
        # kron(S_spline, I), the varying-coefficient layout.  The statistic is invariant
        # to the column permutation; reported feature_a/feature_b keep the caller's order.
        margins_store = self.margins
        left, right = feat_a, feat_b
        if (
            margins_store.margin_kinds[left] == "categorical"
            and margins_store.margin_kinds[right] != "categorical"
        ):
            left, right = right, left
        k_l = _marginal_width_estimate(margins_store.spec(left))
        k_r = _marginal_width_estimate(margins_store.spec(right))
        own_basis = _pair_on_own_bases(margins_store.model._specs, left, right)
        bin_flag = {left: False, right: False}
        built_margins = None
        structured = False
        structured_results = None
        arrow_budget = 0
        # The dense path gets first refusal, so nothing it can already
        # score exactly changes.  Cleared when it runs out of exact moves,
        # which hands a spline_cat pair to the arrow kernel below.
        allow_dense = True
        # Set when the handoff was taken speculatively on a width estimate biased low:
        # if the true width falls outside the arrow budgets, the dense path regains its
        # binning fallback instead of the pair becoming a NaN row.
        arrow_lookahead = False
        # A failed handoff cannot repeat on the same support. Keep
        # numerical certification refusals latched for the whole pair.
        arrow_refused = False
        # Budget refusals are local to the support whose work was too
        # expensive; binning can make another attempt affordable.
        arrow_budget_refused = False
        while True:
            codes_l, n_l = margins_store.margin_support(left, bin_flag[left])
            codes_r, n_r = margins_store.margin_support(right, bin_flag[right])
            # Both gates below bound a dense (k_l*k_r, k_l*k_r) block: its
            # allocation, and the cubic solve it feeds.  Binning can shrink
            # neither, since neither depends on the support.
            dense_ok = allow_dense and (
                (k_l * k_r) ** 2 <= _INTERMEDIATE_BUDGET_FACTOR * self.max_cells
                and _within_cubic_budget(self.max_cells, k_l * k_r, kind in ("ti", "spline_cat"))
            )
            # A spline x categorical pair never has to form the dense block: grouped by
            # level its bordered system is an arrow matrix, factorised in time and memory
            # linear in the level count.  A pair the dense gates refuse is retried against
            # the structured gate.
            structured = kind == "spline_cat" and not dense_ok
            structured_setup_ok = True
            if not (dense_ok or structured):
                break
            if structured:
                # The block stacks do not depend on support, but the profiled-trace setup does
                # scale with n_l, so an unaffordable exact support must reach the spline-binning
                # fallback below.
                arrow_budget = _structured_evaluation_allowance(self.max_cells, n_l, k_l, n_r)
                if not _within_structured_budget(self.max_cells, k_l, n_r):
                    if arrow_lookahead:
                        # Speculation did not survive the true width; put
                        # the dense path back on the track it was on.
                        allow_dense, arrow_lookahead = True, False
                        continue
                    break
                structured_setup_ok = arrow_budget >= 2
                if not structured_setup_ok and arrow_lookahead:
                    allow_dense, arrow_lookahead = True, False
                    continue
            # Both paths build the (n_l, n_r) cell tables and a curvature
            # intermediate that scales with the support -- transposed
            # between them, so each has its own second term.
            fits = (
                structured_setup_ok and _within_structured_cells(self.max_cells, n_l, n_r, k_l)
                if structured
                else _within_budget(self.max_cells, n_l, n_r, k_l, k_r)
            )
            if fits:
                _, _, menu_l, S_l = margins_store.margin(left, bin_flag[left], own_basis)
                if structured:
                    # The contrast menu is one-hot, so the kernel takes the
                    # rows it indicates rather than the menu itself — the
                    # menu is the one allocation that is quadratic in L.
                    level_rows = _contrast_rows(margins_store.model._specs[right])
                    if (menu_l.shape[1], level_rows.size) != (k_l, k_r):
                        k_l, k_r = menu_l.shape[1], int(level_rows.size)
                        continue
                    # The ladder runs here because whether the arrow path can score a pair is a
                    # routing question: its cost depends on the penalty's null space, so no gate can
                    # predict it.  A refused speculative handoff hands the dense track back.
                    try:
                        # Two endpoints and a final variance pass are a lower bound for any
                        # penalised ladder; reject before allocating cell tables.
                        if arrow_budget < 3 and np.any(S_l):
                            raise _StructuredBudgetExceededError
                        S_cell, W_cell = pair_cell_moments(
                            codes_l,
                            codes_r,
                            n_l,
                            n_r,
                            self.score,
                            self.working_weights,
                            max_cells=self.max_cells,
                        )
                        structured_results = structured_ladder(
                            spline_cat_moments(menu_l, S_l, S_cell, W_cell, level_rows),
                            budgets=self.budgets,
                            max_evaluations=arrow_budget,
                            raise_on_budget=True,
                        )
                    except _StructuredBudgetExceededError:
                        # Binning can free work for search and variance passes.  A speculative
                        # refusal must latch, or the unchanged dense state retries the same handoff.
                        if arrow_lookahead:
                            allow_dense, arrow_lookahead = True, False
                            arrow_budget_refused = True
                            continue
                    else:
                        if structured_results is None and arrow_lookahead:
                            allow_dense, arrow_lookahead = True, False
                            arrow_refused = True
                            continue
                        built_margins = ((menu_l, S_l), (level_rows, None))
                        break
                else:
                    _, _, menu_r, S_r = margins_store.margin(right, bin_flag[right], own_basis)
                    if (menu_l.shape[1], menu_r.shape[1]) != (k_l, k_r):
                        # Re-run the gates with the built menus' dimensions.
                        k_l, k_r = menu_l.shape[1], menu_r.shape[1]
                        continue
                    built_margins = ((menu_l, S_l), (menu_r, S_r))
                    break
            # Bin the largest not-yet-binned margin that binning can shrink;
            # a categorical margin is never binnable, whatever its level count.
            binnable = _sort_binnable(
                [
                    (n, name)
                    for n, name in ((n_l, left), (n_r, right))
                    if margins_store.margin_kinds[name] == "spline"
                    and not bin_flag[name]
                    and n > margins_store.screen_bins
                ]
            )
            if not binnable:
                if arrow_lookahead:
                    # The speculative handoff has run out of support fallback too.  Hand the dense
                    # track back rather than trading a scored (approximate) row for a NaN; the same
                    # restore the width recheck above performs.
                    allow_dense, arrow_lookahead = True, False
                    continue
                # The dense path has no moves left.  Try the arrow kernel for a spline_cat pair
                # before giving up: the dense-track width estimate is biased low by design.
                if (
                    allow_dense
                    and not structured
                    and kind == "spline_cat"
                    and not (arrow_refused or arrow_budget_refused)
                ):
                    allow_dense = False
                    continue
                break
            if allow_dense and not structured and kind == "spline_cat":
                # About to compress the spline margin, after which the dense path can no longer
                # score the pair exactly.  The arrow path may still: its intermediate is the
                # transpose of the one that failed.  Prefer an exact score to an approximate one.
                # `left` is the spline margin for spline_cat, by the swap above.
                if (
                    not (arrow_refused or arrow_budget_refused)
                    and _within_structured_budget(self.max_cells, k_l, n_r)
                    and _structured_evaluation_allowance(self.max_cells, n_l, k_l, n_r) >= 2
                    and _within_structured_cells(self.max_cells, n_l, n_r, k_l)
                ):
                    allow_dense, arrow_lookahead = False, True
                    continue
            bin_flag[binnable[0][1]] = True
            # The refusal applies only to the unchanged support. Binning
            # frees structured work even when the dense intermediate
            # still does not fit, so allow a fresh handoff on this state.
            arrow_budget_refused = False

        approx = (
            bin_flag[left]
            or bin_flag[right]
            or margins_store.pair_refits_discrete(kind, feat_a, feat_b)
        )
        n_cells = n_l * n_r
        if built_margins is None:
            return _nan_row(feat_a, feat_b, kind, n_cells, approx)

        (menu_l, S_l), (menu_r, S_r) = built_margins
        if structured:
            if structured_results is None:
                # Numerical certification refused every rung. Budget
                # refusals already tried binning inside the routing loop.
                # A speculative refusal restores the dense track above.
                return _nan_row(feat_a, feat_b, kind, n_cells, approx)
            factor, S_root = None, None
        else:
            S_cell, W_cell = pair_cell_moments(
                codes_l,
                codes_r,
                n_l,
                n_r,
                self.score,
                self.working_weights,
                max_cells=self.max_cells,
            )
            factor = pair_design_factor(menu_l, menu_r, S_cell, W_cell)
            S_root = _pair_penalty(S_l, S_r, menu_l.shape[1], menu_r.shape[1])
        return self._finish_pair(
            feat_a,
            feat_b,
            kind,
            factor=factor,
            S_root=S_root,
            structured_results=structured_results,
            n_cells=n_cells,
            approx=approx,
        )


def screen_interactions(
    model,
    X,
    y,
    sample_weight=None,
    *,
    offset=None,
    candidates=None,
    edf0=(2.0, 4.0, 8.0, 16.0),
    max_cells: int = 5_000_000,
    screen_bins: int = 256,
    phi: float | None = None,
) -> pd.DataFrame:
    """Rank candidate pair interactions of a fitted model by PSST.

    Each pair is screened as the interaction class it would refit as, named in
    the ``kind`` column: ``ti`` (spline x spline), ``spline_cat``, ``cat_cat``,
    ``numeric_cat`` (per-level numeric slope), ``numeric_numeric`` and ``spline_numeric``
    (a numeric slope varying along a spline).  A spline-mode ``OrderedCategorical``
    margin screens as a spline on its mapped level scores.  A kind whose block carries no penalty is evaluated at a single
    rung, so the ``edf0`` argument does not apply to it.  The ranking does not
    provide calibrated p-values; see the screening guide for measured null
    behaviour and evaluate promising candidates by refit on held-out data.

    ``edf0`` specifies screening complexity.  For candidate shrinkage factors
    ``a`` each rung uses ``z = (T / phi - sum(a)) / sqrt(2 * sum(a**2))``, with
    ``sum(a)`` its achieved EDF, and the pair reports the rung with the largest
    ``z``.  Pass a single float to probe one budget.

    ``offset`` and ``sample_weight`` default to the values the model was fitted
    with (weights only when non-unit).  Inherited arrays are in training row
    order, so inheriting requires ``X``/``y`` to be the retained training data;
    screening a holdout, subsample or reordered frame must pass them explicitly.
    ``T`` is scaled by the fit's Pearson dispersion estimate (module docstring);
    the value used is ``table.attrs["phi"]`` and ``phi=`` overrides it.

    Fitted mains with no screenable margin — ``Polynomial``, ``RandomEffect``,
    splines with ``polynomial_ranges`` or multiple penalty orders such as
    ``m=(1, 2)``, step-mode ``OrderedCategorical``, and ``OrderedCategorical``
    terms with ``specials=`` or such an inner spline — are excluded and
    reported in ``table.attrs["deferred_features"]``, a ``{feature: reason}``
    mapping. Naming one in ``candidates`` raises with the same reason.

    A ``spline_numeric`` row profiles out the numeric parent's squared term first on
    the fitted model's working scale. That absorbs a mild bend (such as one unusual year)
    but not a strong curve, so check whether a curved numeric column should be a spline
    before trusting the score.

    When any numeric or ordered term opts in to ``missing=`` and has blanks, each
    pair is screened on rows where both numeric or ordered parents have values and
    an extra column ``rows_left_out`` counts excluded rows (omitted when only
    categorical terms have blanks). A categorical term's fitted ``"(missing)"`` is
    screened as a level.

    Returns a frame sorted by ``z`` (descending) with columns ``feature_a,
    feature_b, kind, statistic, z, edf0, lambda0, n_cells, approx``;
    ``statistic``/``edf0``/``lambda0`` describe the winning rung, so
    ``statistic`` is not comparable across rows: rank by ``z``.  At a clamped rung
    ``lambda0`` is a bracket edge, not an interpretable smoothing parameter.

    Pairs whose support exceeds the cell or intermediate budgets fall back to
    quantile binning, largest margin first (a margin with more than
    ``screen_bins`` unique values is compressed to ``screen_bins`` quantile bins)
    and the row is flagged ``approx=True``.  Pairs within budget are computed
    exactly, though ``approx`` is also True when the confirmatory refit would
    discretize lossily (a ``ti`` refit bins only when both parents discretize, a
    ``spline_cat`` refit when its spline parent does, a ``spline_numeric`` refit bins both
    columns when its spline parent does, and only when a margin's
    cardinality exceeds its bin count).  A pair still over budget after binning,
    or whose statistic degenerates, gets a NaN row (``n_cells`` reports the grid
    attempted); a pair whose tensor curvature block ``(k_a*k_b)^2`` alone exceeds
    the budget is skipped without binning.

    ``max_cells`` bounds allocation and time: ``_within_cubic_budget`` refuses a
    pair whose block is too wide to solve, ``k^3 <= 1000 * max_cells`` unpenalized
    and twice the work penalized (``k <= 1709`` and ``k <= 1357`` at the default).
    A ``spline_cat`` pair refused there is retried through the arrow kernel under
    its own budgets.  Categorical and numeric margins never bin, so ``cat_cat``,
    ``numeric_cat`` and ``numeric_numeric`` rows are always ``approx=False`` and
    their only degradation is refusal: a ``numeric_cat`` pair whose factor is too
    wide to fit ``max_cells`` (2235 levels at the default) or to be solved within
    it (1710 levels) gets a NaN row until ``max_cells`` is raised;
    ``numeric_numeric`` is never refused.  Their ``n_cells`` counts the other
    margin's cells alone (1 when both are numeric).  A ``spline_numeric`` row reports
    the spline's distinct values, binned to ``screen_bins`` only above ``max_cells``.
    """
    if getattr(model, "_result", None) is None:
        raise RuntimeError("screen_interactions requires a fitted model; call fit_reml first")

    frame = as_eager_frame(X)
    n_rows = len(frame)
    y = np.asarray(y, dtype=np.float64)
    weights_inherited = False
    if sample_weight is None:
        # Inherit only a genuinely non-unit fitted weight vector: unit weights cannot
        # mispair rows and inheriting them would pin X/y to the training data.
        # Non-unitness is read from the stored array, not the _fit_used_weights stamp,
        # because the editor may rewrite _fit_weights without touching the stamp.
        stored_weights = given_weights(model)
        if stored_weights is not None:
            if np.any(np.asarray(stored_weights) != 1.0):
                sample_weight = stored_weights
                weights_inherited = True
        elif getattr(model, "_fit_used_weights", False):
            raise ValueError(
                "the model was fitted with non-unit sample_weight but its fit state was "
                "released (retain_fit_state=False); pass sample_weight explicitly"
            )
    weights = (
        np.ones_like(y) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    )
    if y.shape != (n_rows,):
        raise ValueError(
            f"y must be one-dimensional with one entry per row of X; got shape {y.shape} "
            f"for {n_rows} rows"
        )
    if weights.shape != (n_rows,):
        raise ValueError(
            f"sample_weight must be one-dimensional with one entry per row of X; got shape "
            f"{weights.shape} for {n_rows} rows"
        )
    if not np.all(np.isfinite(y)):
        raise ValueError("screen_interactions requires finite y")
    if (
        prior_weights_in_normalizer(model._distribution)
        and model_weight_semantics(model) == "prior"
        and (not np.all(np.isfinite(weights)) or np.any(weights <= 0.0))
    ):
        raise ValueError("Tweedie sample_weight must be finite and strictly positive")
    if not np.all(np.isfinite(weights)) or np.any(weights < 0.0) or not np.any(weights > 0.0):
        raise ValueError("sample_weight must be finite and non-negative with a positive sum")
    budgets = _validated_budgets(edf0)
    if int(screen_bins) < 2:
        raise ValueError(f"screen_bins must be at least 2, got {screen_bins!r}")
    screen_bins = int(screen_bins)
    if not (np.isfinite(max_cells) and int(max_cells) >= 1):
        raise ValueError(
            f"max_cells is an allocation ceiling and must be a finite positive "
            f"integer, got {max_cells!r}"
        )
    max_cells = int(max_cells)
    if phi is not None and (not np.isfinite(phi) or phi <= 0.0):
        raise ValueError(f"phi override must be finite and positive, got {phi!r}")
    validate_response(y, model._distribution)

    margin_kinds = {
        name: kind
        for name in model._feature_order
        if (kind := _margin_kind(model._specs.get(name))) is not None
    }
    # Every fitted main is either screenable or REPORTED as deferred.  The two
    # sets partition ``_feature_order``, so a caller can tell a feature that
    # screened badly from one that was never screened at all.
    deferred_features = {
        name: _deferral_reason(model._specs.get(name))
        for name in model._feature_order
        if name not in margin_kinds
    }
    # Every interaction class exposes parent_names, so exclusion covers the
    # whole family (tensor, spline_cat, numeric_cat, cat_cat, ..., and
    # FactorSmooth) rather than tensor terms alone.
    fitted_pairs = {
        frozenset(spec.parent_names)
        for spec in getattr(model, "_interaction_specs", {}).values()
        if hasattr(spec, "parent_names")
    }
    pairs = _validated_pairs(candidates, margin_kinds, fitted_pairs, deferred_features)
    kinds = [_pair_kind(margin_kinds[feat_a], margin_kinds[feat_b]) for feat_a, feat_b in pairs]

    # ``spline_numeric`` is the only pair kind permitted on a ``select=True`` spline parent.
    selected = sorted(
        {
            name
            for pair, kind in zip(pairs, kinds, strict=True)
            if kind != "spline_numeric"
            for name in pair
            if _select_flag(model._specs, name)
        },
        key=repr,
    )
    if selected:
        raise ValueError(
            f"screen_interactions requires single-penalty parent smooths, but {selected} were "
            "fitted with select=True; ti() terms cannot be built on such parents either — "
            "refit the mains without select. A spline paired with a Numeric term is allowed "
            "with select=True: pass those pairs in candidates=."
        )

    distribution, link = model._distribution, model._link
    offset_inherited = False
    if offset is None:
        offset = getattr(model, "_fit_offset", None)
        offset_inherited = offset is not None
        if offset is None and getattr(model, "_fit_used_offset", False):
            raise ValueError(
                "the model was fitted with an offset but its fit state was released "
                "(retain_fit_state=False); pass offset explicitly"
            )
    if weights_inherited or offset_inherited:
        # Inherited arrays are in TRAINING row order; a reordered or edited
        # frame would silently pair them with the wrong observations.  Verify
        # against the retained fit-data guard when one is available.
        guard = getattr(model, "_fit_data_guard", None)
        if guard is not None and not guard.matches_retained_values(
            X, y, own_frame=X is getattr(model, "_fit_X_ref", None)
        ):
            raise ValueError(
                "sample_weight/offset were inherited from the fit, but X/y do not "
                "match the retained training data (reordered or modified rows); "
                "pass sample_weight and offset explicitly for non-training frames"
            )
    if offset is not None:
        from superglm.model.input_validation import check_offset_index

        check_offset_index(offset, frame)
        offset = np.asarray(offset, dtype=np.float64)
        if offset.shape != (n_rows,):
            raise ValueError(
                f"offset must be one-dimensional with one entry per row of X; got shape "
                f"{offset.shape} for {n_rows} rows"
            )
        if not np.all(np.isfinite(offset)):
            raise ValueError("offset must contain only finite values")
    # A margin on the model's own offset reads it as the model does (``offset_frame``).
    frame = as_eager_frame(offset_frame(model, frame, offset))
    margins = _MarginStore(model, frame, margin_kinds, screen_bins=screen_bins)
    margins.prefetch_pairs(pairs)

    # Use the stabilized predictor directly, not link(predict(X)): for a
    # non-injective link (sqrt) the round trip flips the sign of negative-eta rows.
    # It is predict's predictor without its warning, and a weighted row it gives no
    # mean is refused (``base.priced_mean``); a zero-weight one adds nothing, and is
    # read at a stand-in inside the domain, as the working residual reads it: at its
    # clipped predictor a power near zero overflows the inverse and its derivative.
    from superglm.links import interior_eta, stabilize_eta
    from superglm.model import base

    eta_raw = np.asarray(base.predict_eta_raw_exact(model, X, offset, warn=False), dtype=np.float64)
    base.priced_mean(model, eta_raw, weights, "the interaction screening scores")
    missing = base._no_mean_rows(model, eta_raw)
    if np.any(missing):
        eta_raw = np.where(missing, interior_eta(link), eta_raw)
    eta = stabilize_eta(eta_raw, link)
    mu = np.asarray(link.inverse(eta), dtype=np.float64)
    score = working_score(y, mu, eta, weights, distribution, link)
    from superglm.solvers.working_rows import fisher_working_weights, pearson_chi2

    working_weights = fisher_working_weights(
        distribution=distribution,
        link=link,
        mu=mu,
        eta=eta,
        sample_weight=weights,
    )

    # Use the exact same family-specific residual-d.f. contract as fitting.
    # A different denominator here changes every T / phi score even though the
    # coefficients and working problem are otherwise identical.
    if phi is not None:
        phi_hat = float(phi)
    else:
        edf_mains = float(getattr(model._result, "effective_df", float("nan")))
        resolved_edf = edf_mains if np.isfinite(edf_mains) else 0.0
        semantics = model_weight_semantics(model)
        denom = pearson_dispersion_denominator(
            weights,
            resolved_edf,
            weight_semantics=semantics,
        )
        phi_hat = pearson_chi2(distribution=distribution, y=y, mu=mu, sample_weight=weights) / denom
        phi_hat = max(phi_hat, float(np.finfo(np.float64).tiny))

    margins.attach_geometry(weights)
    screener = _InteractionScreener(
        margins,
        score=score,
        working_weights=working_weights,
        phi_hat=phi_hat,
        budgets=budgets,
        max_cells=max_cells,
    )
    rows = [screener.score_pair(feat_a, feat_b) for feat_a, feat_b in pairs]

    table = pd.DataFrame(rows, columns=_RESULT_COLUMNS)
    if screener.blank:
        table["rows_left_out"] = [int(screener.blank_rows(*pair).sum()) for pair in pairs]
    table = table.sort_values("z", ascending=False, ignore_index=True)
    table.attrs["phi"] = phi_hat
    table.attrs["deferred_features"] = deferred_features
    return table
