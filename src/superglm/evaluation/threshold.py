"""CRPS by threshold: each model's Brier score of "outcome at most z", over every amount z.

The CRPS is the Brier score of the event ``Y <= z`` integrated over every threshold,
``crps(F, y) = int (F(z) - 1{y <= z})^2 dz`` (Gneiting and Ranjan 2011, *JBES* 29(3); Arnold,
Walz, Ziegel and Gneiting 2024, *EJS* 18(2), eqs. 6 and 14), so the mean Brier score
``BS(z)`` drawn against ``z`` shows where on the amount axis each model's CRPS comes from, and
its area is the mean CRPS. On a log amount axis ``z BS(z)`` keeps areas true.

**The area.** Each row's ``F`` is read at the thresholds and taken as linear between them, and
each row's own step ``1{y <= z}`` is placed exactly, so a cell's integral is exact for the line
(the rule of the gallery's lesson 13c). For counts the thresholds are the whole numbers and the
cells are steps, so the area is exact up to the omitted tail. The payload gives each model's
exact mean CRPS beside the area; their difference, ``gap``, is the quadrature's.

**The difference** ``BS_a(z) - BS_b(z)`` (below zero, ``a`` wins at ``z``) carries a pointwise
standard error and a sup-t critical value from its HC1 or cluster covariance across the
thresholds (Montiel Olea and Plagborg-Moller 2019, *J. Appl. Econometrics* 34(1)), as the mean
Murphy diagram's does.

**The split** (``decompose=True``) is Arnold et al.'s Brier score based decomposition
(eq. 16, Proposition 2.1): at each threshold the CORP decomposition of the Brier score
(Dimitriadis, Gneiting and Jordan 2021, *PNAS* 118(8)) recalibrates ``F_i(z)`` by the isotonic
regression of the events on it, giving ``BS(z) = MCB(z) - DSC(z) + UNC(z)`` with
``MCB(z), DSC(z) >= 0``; ``UNC(z)`` is the events' own Brier score, shared by every model.
Integrated by the same cell rule (each recalibrated forecast linear between thresholds), the
totals satisfy ``mcb - dsc + unc = area`` exactly. Their isotonic (IDR) decomposition is not
used: it needs stochastically ordered forecasts, and laws whose spreads vary cross (their
section 3.2). **The luck line** is the MCB a model that is right reaches by chance: each redraw
draws every row's outcome from the model's own law (Gneiting and Resin 2023, Appendix B) through
one uniform per row, ``1{y* <= z} = 1{U <= F(z)}``, so one draw serves every threshold, and the
line holds for the whole curve at once by Barnard's Monte Carlo rank of each redraw's largest
scaled excess (Myllymaki et al. 2017, *JRSS B* 79(2)), as the mean reliability band does.

**Weights** follow the log score and CRPS: a prior weight is inside each row's law and the row
counts once; a frequency weight counts that many identical rows (``weight_reading``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

from superglm.evaluation._law import RowLaw, row_law

SCHEMA_VERSION = 1
#: Thresholds on a default grid of amounts.
_DEFAULT_POINTS = 200
#: Redraws behind a luck line by default: Barnard's rank at 5% is then the 2nd largest.
_DEFAULT_REDRAWS = 39
#: The luck line is redrawn at this many thresholds at most, evenly spread over the grid.
_LUCK_POINTS = 50
#: The default grid stops where what it leaves out is below this share of the mean CRPS.
_END_SHARE = 1.0e-7
#: Doublings or halvings the default grid's ends may take while searching.
_END_STEPS = 64


@dataclass(frozen=True)
class ThresholdScores:
    """Each model's Brier score at each threshold, their difference, and the CRPS split.

    ``z`` are the thresholds; for amounts the first is 0 and the rest geometric, for counts the
    whole numbers. ``brier_a`` and ``brier_b`` are the mean Brier scores of ``Y <= z``, whose
    areas are the models' CRPS; ``difference = brier_a - brier_b`` (below zero, ``a`` wins at
    ``z``) with its pointwise ``difference_se`` and the band's critical value ``sup_t``, so
    ``difference +/- sup_t * difference_se`` holds at every threshold at once. With
    ``decompose``: ``unc`` (shared), ``mcb_a``, ``dsc_a``, ``luck_a`` and the same for ``b``,
    where ``luck`` is the MCB a right model reaches by chance, for the whole curve at once.
    ``totals`` holds per model (``"a"``, ``"b"``) ``crps`` (exact), ``area`` (the curve's
    integral), ``gap = crps - area`` and, decomposed, ``mcb``, ``dsc``, ``unc`` (with
    ``mcb - dsc + unc = area``), ``mcb_luck`` and ``mcb_p``, which read the MCB on the
    thresholds' trapezoid as the redraws can (``mcb_on_thresholds``), and ``outside``, the
    thresholds whose MCB is above the luck line. ``lattice`` says the outcomes are counts.
    """

    z: NDArray[np.float64]
    brier_a: NDArray[np.float64]
    totals: Mapping[str, Mapping[str, Any]]
    n_rows: int
    weight_reading: str
    lattice: bool
    brier_b: NDArray[np.float64] | None = None
    difference: NDArray[np.float64] | None = None
    difference_se: NDArray[np.float64] | None = None
    sup_t: float | None = None
    unc: NDArray[np.float64] | None = None
    mcb_a: NDArray[np.float64] | None = None
    dsc_a: NDArray[np.float64] | None = None
    luck_a: NDArray[np.float64] | None = None
    mcb_b: NDArray[np.float64] | None = None
    dsc_b: NDArray[np.float64] | None = None
    luck_b: NDArray[np.float64] | None = None
    clusters: Mapping[str, Any] | None = None
    n_redraws: int | None = None
    alpha: float = 0.05
    seed: int = 42
    averaged: str = "per_row"
    notes: tuple[str, ...] = field(default_factory=tuple)
    kind: str = "threshold_scores"
    schema_version: int = SCHEMA_VERSION

    def __post_init__(self) -> None:
        from superglm.distributional._common import readonly_float

        for name in (
            "z", "brier_a", "brier_b", "difference", "difference_se", "unc",
            "mcb_a", "dsc_a", "luck_a", "mcb_b", "dsc_b", "luck_b",
        ):  # fmt: skip
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, readonly_float(value))

    def to_json(self) -> dict[str, Any]:
        """The payload as JSON-clean values; a non-finite number is ``None``."""
        from superglm.distributional._common import json_floats, json_number

        def curve(values: NDArray | None) -> list | None:
            return None if values is None else json_floats(values)

        def number(value: Any) -> Any:
            if value is None or isinstance(value, bool | int | str):
                return value
            return json_number(value)

        return {
            "kind": self.kind,
            "schema_version": self.schema_version,
            "z": json_floats(self.z),
            "brier_a": json_floats(self.brier_a),
            "brier_b": curve(self.brier_b),
            "difference": curve(self.difference),
            "difference_se": curve(self.difference_se),
            "sup_t": None if self.sup_t is None else json_number(self.sup_t),
            "unc": curve(self.unc),
            "mcb_a": curve(self.mcb_a),
            "dsc_a": curve(self.dsc_a),
            "luck_a": curve(self.luck_a),
            "mcb_b": curve(self.mcb_b),
            "dsc_b": curve(self.dsc_b),
            "luck_b": curve(self.luck_b),
            "totals": {
                model: {key: number(value) for key, value in entries.items()}
                for model, entries in self.totals.items()
            },
            "n_rows": int(self.n_rows),
            "weight_reading": str(self.weight_reading),
            "lattice": bool(self.lattice),
            "clusters": None
            if self.clusters is None
            else {key: number(value) for key, value in self.clusters.items()},
            "n_redraws": self.n_redraws,
            "alpha": float(self.alpha),
            "seed": int(self.seed),
            "averaged": str(self.averaged),
            "notes": [str(note) for note in self.notes],
        }


# --------------------------------------------------------------------------- #
# Quadrature
# --------------------------------------------------------------------------- #


def cell_integrals(
    a: ArrayLike, b: ArrayLike, fa: ArrayLike, fb: ArrayLike, y: ArrayLike
) -> NDArray[np.float64]:
    """``int_a^b (F(z) - 1{y <= z})^2 dz`` for ``F`` linear from ``fa`` to ``fb``, exactly.

    The square of a line integrates to the width times ``(f0^2 + f0 f1 + f1^2) / 3``: of
    ``F`` below the outcome and of ``1 - F`` above it, so a cell holding ``y`` is split there.
    """
    a, b, fa, fb, y = np.broadcast_arrays(a, b, fa, fb, y)
    width = b - a
    square = fa * fa + fa * fb + fb * fb
    out = (width / 3.0) * np.where(y >= b, square, square + 3.0 - 3.0 * (fa + fb))
    split = (y > a) & (y < b)
    if np.any(split):
        a, b, fa, fb, y, width = (v[split] for v in (a, b, fa, fb, y, width))
        at = (y - a) / width
        fy = fa + (fb - fa) * at
        gy, gb = 1.0 - fy, 1.0 - fb
        out[split] = (width / 3.0) * (
            at * (fa * fa + fa * fy + fy * fy) + (1.0 - at) * (gy * gy + gy * gb + gb * gb)
        )
    return out


def _row_areas(
    forecasts: NDArray[np.float64], y: NDArray[np.float64], z: NDArray[np.float64], lattice: bool
) -> NDArray[np.float64]:
    """Each row's area under its Brier curve, ``(rows, thresholds)`` forecasts in."""
    if lattice:
        events = y[:, None] <= z[None, :]
        return ((forecasts - events) ** 2) @ np.append(np.diff(z), 1.0)
    cells = cell_integrals(z[:-1], z[1:], forecasts[:, :-1], forecasts[:, 1:], y[:, None])
    return np.sum(cells, axis=1)


# --------------------------------------------------------------------------- #
# The default grid
# --------------------------------------------------------------------------- #


def _weighted_mean(values: NDArray, mass: NDArray) -> float:
    return float(np.dot(mass, values) / np.sum(mass))


def _default_grid(laws: list[RowLaw], points: int, tolerance: float) -> NDArray[np.float64]:
    """Thresholds reaching far enough that what lies beyond is below ``tolerance``.

    Counts: the whole numbers up to where ``mean (1 - F)^2`` is negligible. Amounts on zero
    and above: 0, then a geometric grid from where ``z mean (F(z) - F(0))`` is negligible
    (the cell from 0 is integrated, so only its line's error is left out) to where
    ``z mean (1 - F(z))^2`` is. Amounts on the whole line: a linear grid, stepped out by the
    outcomes' range until both ends' Brier terms are negligible.
    """
    first = laws[0]
    y, mass, every = first.response, first.mass, np.arange(len(first.response))

    def above(level: float) -> float:
        """``mean (1 - F(level))^2``, the Brier term past every outcome."""
        return max(_weighted_mean((1.0 - law.cdf(level, every)) ** 2, mass) for law in laws)

    def rise(level: float) -> float:
        """``mean (F(level) - F(0))``, the most a line from 0 to ``level`` can miss by."""
        return max(
            _weighted_mean(law.cdf(level, every) - law.cdf(0.0, every), mass) for law in laws
        )

    def below(level: float) -> float:
        """``mean F(level)^2``, the Brier term short of every outcome."""
        return max(_weighted_mean(law.cdf(level, every) ** 2, mass) for law in laws)

    def stepped(
        level: float,
        size: Callable[[float], float],
        share: Callable[[float], float],
        move: Callable[[float], float],
    ) -> float:
        for _ in range(_END_STEPS):
            if size(level) * share(level) <= tolerance:
                break
            level = move(level)
        return level

    top = float(np.max(y))
    if all(law.lattice for law in laws):
        reach = stepped(max(top, 1.0), lambda v: v, above, lambda v: 2.0 * v)
        return np.arange(0.0, np.ceil(reach) + 1.0)
    if min(law.support_lower for law in laws) >= 0.0:
        positive = y[y > 0.0]
        start = stepped(
            float(np.min(positive)) if len(positive) else 1.0, lambda v: v, rise, lambda v: 0.5 * v
        )
        reach = stepped(max(top, 10.0 * start), lambda v: v, above, lambda v: 2.0 * v)
        return np.concatenate(([0.0], np.geomspace(start, reach, points - 1)))
    span = max(top - float(np.min(y)), 1.0)
    low = stepped(float(np.min(y)), lambda v: span, below, lambda v: v - span)
    high = stepped(top, lambda v: span, above, lambda v: v + span)
    return np.linspace(low, high, points)


# --------------------------------------------------------------------------- #
# The row pass: Brier curves, areas and the difference's covariance
# --------------------------------------------------------------------------- #


def _forecast_block(law: RowLaw, z: NDArray[np.float64], rows: NDArray[np.intp]) -> NDArray:
    """``F_i(z_j)`` for ``rows`` by thresholds."""
    return np.column_stack([law.cdf(level, rows) for level in z])


def _row_pass(
    laws: list[RowLaw],
    z: NDArray[np.float64],
    clusters: NDArray | None,
) -> tuple[list[NDArray], list[float], Any]:
    """Each model's Brier curve and area, and the difference's moments when there are two."""
    from superglm.evaluation._moments import PairedUnits, one_pass_moments

    first = laws[0]
    y, mass = first.response, first.mass
    lattice = all(law.lattice for law in laws)
    k = len(z)

    def block(rows: NDArray[np.intp]) -> tuple[NDArray, NDArray]:
        events = y[rows][:, None] <= z[None, :]
        squares, areas = [], []
        for law in laws:
            forecast = _forecast_block(law, z, rows)
            squares.append((forecast - events) ** 2)
            areas.append(_row_areas(forecast, y[rows], z, lattice)[:, None])
        extra = np.concatenate([*squares, *areas], axis=1)
        if len(laws) == 1:
            return np.zeros((len(rows), 1)), extra
        return squares[0] - squares[1], extra

    moments = one_pass_moments(PairedUnits(mass, mass, clusters), block, k)
    assert moments.extra is not None
    means = moments.extra
    curves = [means[i * k : (i + 1) * k] for i in range(len(laws))]
    areas = [float(means[len(laws) * k + i]) for i in range(len(laws))]
    return curves, areas, None if len(laws) == 1 else moments


# --------------------------------------------------------------------------- #
# The split and its luck line
# --------------------------------------------------------------------------- #


def _upper_envelope(
    sims: NDArray[np.float64], alpha: float
) -> tuple[NDArray, NDArray[np.bool_], float]:
    """The one-sided whole-graph line of replicate curves ``sims`` (replicates by points).

    Each point's replicates are scaled by their ``1 - alpha`` quantile above their median, or
    where that is zero (most replicates tie, as for rare events) by their largest excess; a
    replicate's statistic is its largest scaled excess; the scale is Barnard's rank of those
    (Myllymaki et al. 2017, eq. 22, read on one side). A point whose replicates never rise
    cannot be read at this many redraws: its line is its median and ``live`` is false there.
    """
    from superglm.stats.bands import monte_carlo_level

    median, high, top = np.quantile(sims, (0.5, 1.0 - alpha, 1.0), axis=0)
    above = np.where(high > median, high - median, top - median)
    live = above > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rise = np.where(live, (sims - median) / above, 0.0)
    scale = monte_carlo_level(np.max(rise, axis=1), alpha=alpha, larger_is_extreme=True)
    return median + scale * above, live, float(scale)


class _Split:
    """One model's CORP split at each threshold, its cell-rule totals and its redraws."""

    def __init__(self, law: RowLaw, redraws: int, seed: int) -> None:
        self.law = law
        self.mass = law.mass
        self.total = float(np.sum(law.mass))
        self.mcb: list[float] = []
        self.dsc: list[float] = []
        self.unc: list[float] = []
        self.order: NDArray[np.intp] | None = None
        self.previous: tuple[NDArray, float] | None = None
        self.areas = np.zeros(2)  # recalibrated, climatology; the forecast's is the row pass's
        whole = np.rint(law.mass)
        self.null: list[NDArray] = []
        #: Redraws stand for the rows only where each row is a whole count of them.
        self.redrawn = bool(redraws) and np.array_equal(whole, law.mass)
        self.rng = np.random.default_rng(seed)
        self.uniforms = self.counts = self.hits = self.below = None
        if self.redrawn and np.all(whole == 1.0):
            self.uniforms = self.rng.random((redraws, len(whole)))
        elif self.redrawn:
            self.counts = whole.astype(np.int64)
            self.hits = np.zeros((redraws, len(whole)), dtype=np.int64)
            self.below = np.zeros(len(whole))

    def step(
        self, j: int, z: NDArray, forecast: NDArray, events: NDArray, lattice: bool, luck: bool
    ) -> None:
        from superglm.evaluation._isotonic import PooledIsotonic

        y, mass, total = self.law.response, self.mass, self.total
        pooled = PooledIsotonic(forecast, mass, self.order)
        self.order = pooled.order
        totals = pooled.group_totals(events)
        fit = pooled.fit_totals(totals)
        recalibrated = pooled.rows(fit)
        climate = float(np.dot(mass, events) / total)

        def brier(values: NDArray | float) -> float:
            return float(np.dot(mass, (values - events) ** 2) / total)

        calibrated, marginal = brier(recalibrated), brier(climate)
        # The redraws' own formula, so an MCB no draw can move ties its redraws exactly.
        self.mcb.append(self._group_mcb(pooled, totals, fit))
        self.dsc.append(marginal - calibrated)
        self.unc.append(marginal)
        current = (recalibrated, climate)
        if lattice:
            width = (z[j + 1] - z[j]) if j + 1 < len(z) else 1.0
            self.areas += width * np.array([calibrated, marginal])
        elif self.previous is not None:
            a, b = z[j - 1], z[j]
            self.areas += [
                float(np.dot(mass, cell_integrals(a, b, before, after, y)) / total)
                for before, after in zip(self.previous, current, strict=True)
            ]
        self.previous = current
        if luck and self.redrawn:
            self.null.append(self._null_mcb(pooled, forecast))

    def _group_mcb(self, pooled: Any, totals: NDArray, fit: Any) -> float:
        """The MCB of events whose group totals are ``totals``, from group totals alone.

        Within a block of the staircase the recalibrated value is the block's mean event, so
        ``sum w (rc - e)^2 = sum w e^2 - sum_blocks W rc^2`` and the MCB is
        ``[sum_groups (W x^2 - 2 x T) + sum_blocks W rc^2] / sum W``.
        """
        x = pooled.levels
        squares = float(np.dot(pooled.group_weight, x * x))
        blocks = float(np.dot(fit.block_weight, fit.block_values**2))
        return (squares - 2.0 * float(np.dot(x, totals)) + blocks) / self.total

    def _null_mcb(self, pooled: Any, forecast: NDArray) -> NDArray[np.float64]:
        """Each redraw's MCB at this threshold, from its share of events per row."""
        shares = self._redrawn_shares(forecast)
        values = np.empty(len(shares))
        for r, share in enumerate(shares):
            totals = pooled.group_totals(np.asarray(share, dtype=np.float64))
            values[r] = self._group_mcb(pooled, totals, pooled.fit_totals(totals))
        return values

    def _redrawn_shares(self, forecast: NDArray) -> Any:
        """Each redraw's share of each row's outcomes at or below this threshold.

        A row of one outcome reads one uniform, ``1{U <= F(z)}``, at every threshold. A row of
        ``m`` outcomes holds its count below the previous threshold and adds a binomial count
        of the rest, each below ``z`` with chance ``(F(z) - F_prev) / (1 - F_prev)``: the
        empirical distribution of ``m`` draws, never expanded into ``m`` rows.
        """
        if self.uniforms is not None:
            return [uniform <= forecast for uniform in self.uniforms]
        assert self.counts is not None and self.hits is not None and self.below is not None
        level = np.maximum(forecast, self.below)
        with np.errstate(divide="ignore", invalid="ignore"):
            chance = np.where(self.below < 1.0, (level - self.below) / (1.0 - self.below), 0.0)
        self.hits += self.rng.binomial(self.counts - self.hits, np.clip(chance, 0.0, 1.0))
        self.below = level
        return self.hits / self.counts


def _luck_nodes(points: int) -> NDArray[np.intp]:
    """The thresholds a luck line is redrawn at: every one, or ``_LUCK_POINTS`` spread evenly."""
    if points <= _LUCK_POINTS:
        return np.arange(points)
    return np.unique(np.rint(np.linspace(0, points - 1, _LUCK_POINTS)).astype(np.intp))


def _luck(
    split: _Split, z: NDArray, nodes: NDArray[np.intp], lattice: bool, alpha: float
) -> tuple[NDArray | None, dict[str, Any]]:
    """The luck line, joined by straight lines between its thresholds, and the totals'
    Monte Carlo reading on those thresholds' trapezoid (steps for counts)."""
    if not split.null:
        return None, {"mcb_luck": None, "mcb_p": None, "mcb_on_thresholds": None, "outside": None}
    from superglm.stats.bands import monte_carlo_level

    sims = np.column_stack(split.null)
    observed = np.asarray(split.mcb)[nodes]
    line, live, _ = _upper_envelope(sims, alpha)
    at = z[nodes]
    if lattice:
        widths = np.append(np.diff(at), 1.0)
        null_totals, seen = sims @ widths, float(observed @ widths)
    else:
        null_totals = np.trapezoid(sims, at, axis=1)
        seen = float(np.trapezoid(observed, at))
    return np.interp(np.arange(len(z)), nodes, line), {
        "mcb_luck": monte_carlo_level(null_totals, alpha=alpha, larger_is_extreme=True),
        "mcb_p": float((1 + np.count_nonzero(null_totals >= seen)) / (len(null_totals) + 1)),
        "mcb_on_thresholds": seen,
        "outside": int(np.count_nonzero(live & (observed > line))),
    }


def _decompose(
    laws: list[RowLaw], z: NDArray, lattice: bool, redraws: int, seed: int
) -> tuple[list[_Split], NDArray, NDArray[np.intp]]:
    """Sweep the thresholds once: every model's CORP split, its totals and its redraws."""
    first = laws[0]
    every = np.arange(len(first.response))
    nodes = _luck_nodes(len(z))
    luck = np.zeros(len(z), dtype=bool)
    luck[nodes] = True
    splits = [_Split(law, redraws, seed + 7919 * i) for i, law in enumerate(laws)]
    for j, level in enumerate(z):
        events = (first.response <= level).astype(np.float64)
        for law, split in zip(laws, splits, strict=True):
            split.step(j, z, law.cdf(level, every), events, lattice, bool(luck[j]))
    return splits, np.asarray(splits[0].unc), nodes


# --------------------------------------------------------------------------- #
# The public function
# --------------------------------------------------------------------------- #


def crps_by_threshold(
    a: Any,
    X: Any = None,
    y: Any = None,
    *,
    b: Any = None,
    thresholds: Any = None,
    decompose: bool = False,
    clusters: Any = None,
    sample_weight: Any = None,
    offset: Any = None,
    a_offset: Any = None,
    b_offset: Any = None,
    offsets: Mapping[str, Any] | None = None,
    a_offsets: Mapping[str, Any] | None = None,
    b_offsets: Mapping[str, Any] | None = None,
    n_points: int = _DEFAULT_POINTS,
    n_redraws: int = _DEFAULT_REDRAWS,
    alpha: float = 0.05,
    seed: int = 42,
) -> ThresholdScores:
    """Return each model's Brier score of "outcome at most z" at every threshold z.

    The area under each curve is the model's mean CRPS, so the curves show where on the
    amount axis the CRPS comes from, and with ``b`` the difference shows at which amounts one
    model beats the other. ``decompose=True`` splits each curve into miscalibration (MCB),
    discrimination (DSC) and uncertainty (UNC), with the MCB a model that is right reaches by
    chance beside it.

    Parameters
    ----------
    a : SuperGLM, SuperLSS or Splice
        A fitted model with a law: a SuperGLM (Gaussian, Gamma, Tweedie, Poisson, negative
        binomial or binomial), any scalar SuperLSS, or a Splice.
    X : DataFrame
        The rows to predict, with every column the models read.
    y : array-like of shape (n,)
        The observed outcomes, on the models' response scale.
    b : SuperGLM, SuperLSS or Splice, optional
        A second model on the same rows: adds its curve and the difference.
    thresholds : array-like, optional
        The amounts ``z``. By default 200 of them, reaching far enough that the omitted ends
        are below ``1e-7`` of the CRPS: 0 and a geometric grid for amounts, the whole numbers
        for counts.
    decompose : bool, default False
        Adds MCB(z), DSC(z), UNC(z), their totals and each model's luck line.
    clusters : str or array-like, optional
        A column of ``X`` or labels of rows that are not independent, such as a policy over
        several years: the difference's standard errors become cluster-robust.
    sample_weight : array-like, optional
        Read under the models' weight semantics: a prior weight is inside each row's law, a
        frequency weight counts that many rows.
    offset, a_offset, b_offset : array-like, optional
        A SuperGLM's prediction offset, shared or per model.
    offsets, a_offsets, b_offsets : mapping, optional
        A SuperLSS's or Splice's prediction offsets, shared or per model.
    n_points : int, default 200
        The default grid's size.
    n_redraws : int, default 39
        Redraws from each model's law behind its luck line; 0 leaves the line out.
    alpha : float, default 0.05
        One minus the level of the difference's band and of the luck line.
    seed : int, default 42
        Seeds the band's Gaussian draws and the redraws.

    Returns
    -------
    ThresholdScores
        The curves, the difference with its band, the split, and per model the exact CRPS,
        the curve's area and their gap.

    Raises
    ------
    ValueError
        When a row is censored, the models read different rows, or a model has no law. The
        message says what to do.

    Examples
    --------
    >>> import numpy as np, pandas as pd
    >>> import superglm as sg
    >>> rng = np.random.default_rng(0)
    >>> X = pd.DataFrame({"g": rng.choice(["a", "b"], 400)})
    >>> y = rng.poisson(np.where(X["g"] == "a", 0.5, 2.0)).astype(float)
    >>> fitted = sg.SuperGLM(family="poisson", features={"g": sg.Categorical()}).fit(X, y)
    >>> flat = sg.SuperGLM(family="poisson", features={}).fit(X, y)
    >>> chart = sg.crps_by_threshold(fitted, X, y, b=flat)
    >>> bool(chart.totals["a"]["crps"] < chart.totals["b"]["crps"])
    True
    >>> bool(abs(chart.totals["a"]["gap"]) < 1e-9)
    True
    """
    from superglm.evaluation._law import law_offsets, same_rows
    from superglm.evaluation.murphy import sup_t_critical
    from superglm.evaluation.paired import _labels, _warn_bounded

    _warn_bounded(a, b, "crps_by_threshold")
    if clusters is not None and b is None:
        raise ValueError(
            "clusters= makes the difference's standard errors cluster-robust, and there is no "
            "difference without a second model; pass b= or leave clusters out"
        )
    models = [a] if b is None else [a, b]
    laws = [
        row_law(model, X, y, sample_weight=sample_weight, **own)
        for model, own in zip(
            models,
            law_offsets(models, offset, a_offset, b_offset, offsets, a_offsets, b_offsets),
            strict=True,
        )
    ]
    if len(laws) == 2:
        same_rows(laws[0], laws[1])
    first = laws[0]
    exact = [law.crps() for law in laws]
    for name, values in zip(("a", "b"), exact, strict=False):
        unusable = np.flatnonzero(~np.isfinite(values))
        if len(unusable):
            raise ValueError(
                f"model {name}'s CRPS is not finite on {len(unusable)} of {len(values)} rows "
                f"(first: row {int(first.positions[unusable[0]])}), so its curve would not be "
                "its CRPS; check those rows' predicted law, or leave them out"
            )
    crps = [_weighted_mean(values, first.mass) for values in exact]
    lattice = all(law.lattice for law in laws)
    if thresholds is None:
        z = _default_grid(laws, int(n_points), _END_SHARE * max(max(crps), 1e-300))
    else:
        z = np.unique(np.asarray(thresholds, dtype=np.float64))
        if z.ndim != 1 or len(z) < 2 or not np.all(np.isfinite(z)):
            raise ValueError("thresholds must be at least two finite amounts")
        lattice = False
    labels = None if clusters is None else _labels("clusters", clusters, X, first)
    curves, areas, moments = _row_pass(laws, z, labels)
    names = ("a", "b")[: len(laws)]
    totals: dict[str, dict[str, Any]] = {
        name: {"crps": crps[i], "area": areas[i], "gap": crps[i] - areas[i]}
        for i, name in enumerate(names)
    }
    extra: dict[str, Any] = {}
    if moments is not None:
        se = np.sqrt(np.clip(np.diag(moments.covariance), 0.0, None))
        extra.update(
            brier_b=curves[1],
            difference=moments.mean,
            difference_se=se,
            sup_t=sup_t_critical(moments.covariance, alpha=alpha, seed=seed),
        )
        if labels is not None:
            extra["clusters"] = {
                "by": clusters if isinstance(clusters, str) else None,
                "groups": int(moments.groups or 0),
                "df": int(moments.df),
            }
    if decompose:
        splits, unc, nodes = _decompose(laws, z, lattice, int(n_redraws), int(seed))
        extra["unc"] = unc
        for name, split in zip(names, splits, strict=True):
            line, reading = _luck(split, z, nodes, lattice, float(alpha))
            calibrated, marginal = split.areas
            forecast_area = totals[name]["area"]
            totals[name].update(
                mcb=forecast_area - calibrated, dsc=marginal - calibrated, unc=marginal, **reading
            )
            extra[f"mcb_{name}"] = np.asarray(split.mcb)
            extra[f"dsc_{name}"] = np.asarray(split.dsc)
            extra[f"luck_{name}"] = line
    notes = _notes(totals, lattice)
    if decompose and n_redraws:
        notes += tuple(
            f"model {name}'s frequency weights are not whole counts, so no redraw stands for "
            "its rows and its luck line is left out"
            for name, split in zip(names, splits, strict=True)
            if not split.redrawn
        )
    return ThresholdScores(
        z=z,
        brier_a=curves[0],
        totals=totals,
        n_rows=first.n_rows,
        weight_reading=first.weight_reading,
        lattice=lattice,
        n_redraws=int(n_redraws) if decompose else None,
        alpha=float(alpha),
        seed=int(seed),
        notes=notes,
        **extra,
    )


def _notes(totals: Mapping[str, Mapping[str, Any]], lattice: bool) -> tuple[str, ...]:
    notes = []
    if lattice:
        notes.append(
            "the outcomes are counts, so each Brier score holds from one whole number to the "
            "next: draw the curves as bars over the counts"
        )
    for name, entry in totals.items():
        share = abs(entry["gap"]) / entry["crps"] if entry["crps"] > 0.0 else 0.0
        if share > 1e-3:
            notes.append(
                f"model {name}'s curve misses {100.0 * share:.2g}% of its CRPS on these "
                "thresholds; pass a finer or wider grid as thresholds="
            )
    return tuple(notes)


__all__ = ["ThresholdScores", "cell_integrals", "crps_by_threshold"]
