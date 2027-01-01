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
exact mean CRPS beside the area; their difference, ``gap``, is the quadrature's. A law that
rises faster than the thresholds are spaced (a point mass) is not resolved by them, and the
note says so rather than give its gap as a share of a CRPS near 0.

**The difference** ``BS_a(z) - BS_b(z)`` (below zero, ``a`` wins at ``z``) carries a pointwise
standard error and a sup-t critical value from its HC1 or cluster covariance across the
thresholds (Montiel Olea and Plagborg-Moller 2019, *J. Appl. Econometrics* 34(1)), as the mean
Murphy diagram's does.

**The split** (``decompose=True``) is Arnold et al.'s Brier score based decomposition
(eq. 16, Proposition 2.1): at each threshold the CORP decomposition of the Brier score
(Dimitriadis, Gneiting and Jordan 2021, *PNAS* 118(8)) recalibrates ``F_i(z)`` by the isotonic
regression of the events on it, giving ``BS(z) = MCB(z) - DSC(z) + UNC(z)`` with
``MCB(z), DSC(z) >= 0``; ``UNC(z)`` is the events' own Brier score, shared by every model.
Integrated by the same cell rule (each recalibrated forecast linear between thresholds), each
total is formed in each cell from its rows' differences (at each threshold for counts), so an
MCB small beside the areas it separates keeps its digits, and ``mcb - dsc + unc = area`` to
rounding. Their isotonic (IDR) decomposition is not used: it needs stochastically ordered
forecasts, and laws whose spreads vary cross (their section 3.2).

**The luck line** is the MCB a model that is right reaches by chance: each redraw draws every
row's outcome from the model's own law (Gneiting and Resin 2023, Appendix B) through one uniform
per row, ``1{y* <= z} = 1{U <= F(z)}``, so one draw serves every threshold. Every redraw's MCB
is read at every threshold the payload reports, since a law can rise wholly between two
thresholds a coarser line would join, and the line holds for the whole curve at once by
Barnard's Monte Carlo rank of each redraw's largest scaled excess (Myllymaki et al. 2017,
*JRSS B* 79(2)), as the mean reliability band does. ``samplers=`` supplies a model's redraws in
place of its law's, such as a holdout predictive check's, drawn at the fit's posterior draws
(Moran, Blei and Ranganath 2024, *JRSS B*, doi:10.1093/jrsssb/qkad105, Algorithm 1): each
threshold reads a supplied outcome as ``1{y* <= z}``, the event a uniform gives. A row of
frequency weight ``m`` is supplied ``m`` outcomes, one per occurrence, and each threshold reads
their count at or below it, as its own law's redraws read a row of ``m``.

**Weights** follow the log score and CRPS: a prior weight is inside each row's law and the row
counts once; a frequency weight counts that many identical rows (``weight_reading``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from superglm.evaluation._law import RowLaw, row_law

SCHEMA_VERSION = 1
#: Thresholds on a default grid of amounts.
_DEFAULT_POINTS = 200
#: Redraws behind a luck line by default: Barnard's rank at 5% is then the 2nd largest.
_DEFAULT_REDRAWS = 39
#: The default grid stops where what it leaves out is below this share of the mean CRPS.
_END_SHARE = 1.0e-7
#: A whole-line end found by doubling is halved back this many times toward the least one.
_END_HALVINGS = 8
#: Counts are read at every whole number while there are at most this many: past it a bar per
#: count is more than a chart reads, and the difference's covariance holds their count squared.
_LATTICE_POINTS = 2048
#: Model ``i``'s redraws are seeded ``seed + _MODEL_STREAM * i``.
_MODEL_STREAM = 7919
#: A redraw drawn by a model's law, or supplied by ``samplers=``: its outcomes in one array, or
#: in pieces in their order.
Sampler = Callable[[np.random.Generator], NDArray[np.float64] | Iterator[NDArray[np.float64]]]


class NonFiniteCrpsError(ValueError):
    """A model's CRPS is not finite on some rows, so its Brier curve would not be its CRPS."""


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
    thresholds' trapezoid as the redraws can (``mcb_on_thresholds``), ``outside``, the
    thresholds whose MCB is above the luck line, and ``luck_source``, whose redraws the line
    reads (``"model_law"`` or ``"supplied"``; ``None`` without a line). ``lattice`` says the
    outcomes are counts read at whole-number thresholds, so each curve is a step from one
    threshold to the next.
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


def _row_areas(
    forecasts: NDArray[np.float64], y: NDArray[np.float64], z: NDArray[np.float64], lattice: bool
) -> NDArray[np.float64]:
    """Each row's area under its Brier curve, ``(rows, thresholds)`` forecasts in."""
    from superglm.evaluation._threshold_kernels import native, row_cell_areas

    if lattice:
        events = y[:, None] <= z[None, :]
        areas = ((forecasts - events) ** 2) @ np.append(np.diff(z), 1.0)
        inside = _inside_steps(y, z)
        if inside is not None:
            cell, rest = inside
            areas += rest * (1.0 - 2.0 * forecasts[np.arange(len(y)), cell])
        return areas
    return row_cell_areas(native(forecasts), native(y), native(z))


def _inside_steps(
    y: NDArray[np.float64], z: NDArray[np.float64]
) -> tuple[NDArray[np.intp], NDArray[np.float64]] | None:
    """The step cell holding each outcome off the thresholds, and the width from it to the
    cell's end; ``None`` when every outcome is on a threshold or outside the cells.

    A count law's cell runs from one threshold to the next, the last to one past it, and its
    forecast holds across it. An outcome strictly inside a cell is not on the law's lattice:
    its event is 0 from the cell's start and 1 from the outcome on, so the cell's
    ``(F - e)^2`` is the held event's ``F^2`` plus ``(end - y)(1 - 2F)``, and the outcome's
    step is placed exactly, as the cell rule places an amount's. Other rows' widths are 0.
    """
    ends = np.append(z[1:], z[-1] + 1.0)
    cell = np.maximum(np.searchsorted(z, y, side="left") - 1, 0)
    rest = np.where((y > z[cell]) & (y < ends[cell]), ends[cell] - y, 0.0)
    if not np.any(rest):
        return None
    return cell, rest


# --------------------------------------------------------------------------- #
# The default grid
# --------------------------------------------------------------------------- #


def _weighted_mean(values: NDArray, mass: NDArray) -> float:
    return float(np.dot(mass, values) / np.sum(mass))


def _default_grid(laws: list[RowLaw], points: int, scale: float) -> NDArray[np.float64]:
    """Thresholds reaching far enough that what lies beyond is below ``_END_SHARE`` of ``scale``,
    the larger mean CRPS: the problem's own length, the outcomes' distance from the laws or the
    laws' spread. ``F`` is monotone, so past a level ``v`` a stretch of width ``w`` holds at most
    ``w (1 - F(v))^2`` (``w F(v)^2`` below); each end bounds a stretch at least ``scale`` wide,
    so it holds only where ``F`` has fallen away, and a tail with a finite mean adds about as
    much again past it. Counts: the whole numbers to where ``max(v, scale) (1 - F(v))^2`` is
    negligible, or ``points`` levels read as lines past ``_LATTICE_POINTS`` of them. Amounts on
    zero and above: 0, then a geometric grid from where ``v (F(v) - F(0))`` (the first cell's
    line error) is negligible to that reach. The whole line: ends at the outcomes or at
    distances doubling from ``scale``, halved back ``_END_HALVINGS`` times toward the least.
    """
    first = laws[0]
    y, mass, every = first.response, first.mass, np.arange(len(first.response))
    tolerance = _END_SHARE * scale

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
        """Move ``level`` out until ``size * share`` is within the tolerance. Each move doubles
        or halves the level, or doubles its distance from the outcomes, so a law whose Brier
        terms fall away reaches it inside the float range; one that leaves the range without it
        is refused in words."""
        start = level
        while not size(level) * share(level) <= tolerance:
            moved = move(level)
            if not np.isfinite(moved) or moved == level:
                raise ValueError(
                    "the default thresholds found no end beyond which the models' Brier "
                    f"scores leave less than {_END_SHARE:g} of the CRPS: stepping out from "
                    f"{start:g}, they reached {level:g} without one, so a curve on them would "
                    "leave part of the CRPS out. Check the models' predicted laws, or pass "
                    "thresholds= reaching across them"
                )
            level = moved
        return level

    top = float(np.max(y))
    if all(law.lattice for law in laws):
        reach = stepped(max(top, 1.0, scale), lambda v: v, above, lambda v: 2.0 * v)
        if np.ceil(reach) < _LATTICE_POINTS:
            return np.arange(0.0, np.ceil(reach) + 1.0)
        return np.linspace(0.0, reach, points)
    if min(law.support_lower for law in laws) >= 0.0:
        positive = y[y > 0.0]
        start = stepped(
            float(np.min(positive)) if len(positive) else scale,
            lambda v: v,
            rise,
            lambda v: 0.5 * v,
        )
        reach = stepped(max(top, 10.0 * start, scale), lambda v: v, above, lambda v: 2.0 * v)
        return np.concatenate(([0.0], np.geomspace(start, reach, points - 1)))
    bottom = float(np.min(y))
    # The first step out keeps the ends, and so the thresholds, apart in floats.
    seed = max(scale, 2.0 * points * float(np.spacing(max(abs(bottom), abs(top)))))

    def end(origin: float, sign: float, share: Callable[[float], float]) -> float:
        """``origin + sign d`` at a distance ``d`` where ``max(d, scale) share`` holds."""

        def holds(distance: float) -> bool:
            return max(distance, scale) * share(origin + sign * distance) <= tolerance

        level = stepped(
            origin,
            lambda v: max(abs(v - origin), scale),
            share,
            lambda v: origin + sign * max(2.0 * abs(v - origin), seed),
        )
        held = abs(level - origin)
        if held > seed:
            failed = 0.5 * held
            for _ in range(_END_HALVINGS):
                middle = 0.5 * (failed + held)
                failed, held = (failed, middle) if holds(middle) else (middle, held)
        return origin + sign * held

    return np.linspace(end(bottom, -1.0, below), end(top, 1.0, above), points)


# --------------------------------------------------------------------------- #
# The row pass: Brier curves, areas and the difference's covariance
# --------------------------------------------------------------------------- #


def _row_pass(
    laws: list[RowLaw],
    z: NDArray[np.float64],
    clusters: NDArray | None,
    lattice: bool,
) -> tuple[list[NDArray], list[float], Any]:
    """Each model's Brier curve and area, and the difference's moments when there are two.

    ``lattice`` integrates the areas as steps, the rule the split's totals use too.
    """
    from superglm.evaluation._moments import PairedUnits, one_pass_moments

    first = laws[0]
    y, mass = first.response, first.mass
    k = len(z)
    # One model has no difference, so no covariance across the thresholds is formed.
    columns = k if len(laws) == 2 else 0

    def block(rows: NDArray[np.intp]) -> tuple[NDArray, NDArray]:
        events = y[rows][:, None] <= z[None, :]
        squares, areas = [], []
        for law in laws:
            forecast = law.cdf_grid(z, rows)
            squares.append((forecast - events) ** 2)
            areas.append(_row_areas(forecast, y[rows], z, lattice)[:, None])
        extra = np.concatenate([*squares, *areas], axis=1)
        if len(laws) == 1:
            return np.empty((len(rows), 0)), extra
        return squares[0] - squares[1], extra

    obs_mass = getattr(first, "observation_mass", mass)
    moments = one_pass_moments(PairedUnits(mass, obs_mass, clusters), block, columns, width=k)
    assert moments.extra is not None
    means = moments.extra
    curves = [means[i * k : (i + 1) * k] for i in range(len(laws))]
    areas = [float(means[len(laws) * k + i]) for i in range(len(laws))]
    return curves, areas, None if len(laws) == 1 else moments


# --------------------------------------------------------------------------- #
# The split and its luck line
# --------------------------------------------------------------------------- #


def _upper_envelope(
    sims: NDArray[np.float64], alpha: float, observed: NDArray[np.float64]
) -> tuple[NDArray, NDArray[np.bool_], float]:
    """One-sided whole-graph line of replicate curves ``sims`` for ``observed``, ranked among
    them (Myllymaki et al. 2017, *JRSS B* 79(2), arXiv:1307.0239, eq. 22 and Remark 2).

    Each point is scaled by the ``1 - alpha`` quantile above the median of all ``s + 1``
    curves via :func:`superglm.evaluation.reliability._envelope_scale`, which falls back to
    the largest excess when the order statistic below the quantile still ties the median
    (Remark 1 and Theorem 4.2). The scale is Barnard's rank of the replicates' largest scaled
    excesses, so a null curve leaves the line with chance ``floor(alpha (s + 1)) / (s + 1)``.
    A point no curve rises at has its median as its line, and ``live`` is false.
    """
    from superglm.evaluation.reliability import _envelope_edge, _envelope_scale
    from superglm.stats.bands import monte_carlo_level

    curves = np.vstack([sims, np.asarray(observed)[None, :]])
    median = np.quantile(curves, 0.5, axis=0)
    above, hi_anchor = _envelope_scale(curves, median, 1.0 - alpha, upper=True)
    live = above > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        rise = np.where(live, (curves - median) / above, 0.0)
    scale = float(
        monte_carlo_level(np.max(rise[: len(sims)], axis=1), alpha=alpha, larger_is_extreme=True)
    )
    line = _envelope_edge(curves, median, above, hi_anchor, rise, scale, upper=True)
    return line, live, scale


class _Occurrences:
    """Supplied redraws of rows that stand for several, held as each redraw's count of each
    row's outcomes in each cell of the thresholds, never as the outcomes themselves.

    An outcome ``y`` lies in cell ``k = #{j: z_j < y}`` and is at or below ``z_j`` exactly when
    ``k <= j``, so a row's count at or below ``z_j`` is its counts in cells ``0`` to ``j``, and
    an outcome above every threshold is in no cell read. Each piece of outcomes a sampler gives
    is reduced to its cells when it arrives (:meth:`add`), so the outcomes in memory are one
    piece's, and a redraw keeps at most one cell per occurrence and ``len(z)`` per row.
    """

    def __init__(self, counts: NDArray, z: NDArray[np.float64]) -> None:
        #: Where each row's occurrences end among a redraw's, in their order.
        self.ends = np.cumsum(counts.astype(np.int64))
        self.z = z
        #: Each redraw's cells, one entry per row and cell that holds an outcome: the cell, the
        #: row's place in ``(redraws, rows)`` and its count there, each in the least type that
        #: holds it.
        self.cells: list[tuple[NDArray, NDArray, NDArray]] = []
        self.types = (np.min_scalar_type(len(z)), np.min_scalar_type(int(np.max(counts))))
        self.starts: NDArray[np.intp] | None = None

    def add(self, b: int, pieces: Iterator[NDArray[np.float64]]) -> None:
        """Redraw ``b``'s outcomes, in ``pieces`` in occurrence order, as its rows' cells."""
        rows, k = len(self.ends), len(self.z)
        keys, counts, start = [], [], 0
        for piece in pieces:
            stop = start + len(piece)
            row = np.searchsorted(self.ends, np.arange(start, stop), side="right")
            cell = np.searchsorted(self.z, piece, side="left")
            read = cell < k
            key, count = np.unique(cell[read] * rows + row[read], return_counts=True)
            keys.append(key)
            counts.append(count)
            start = stop
        # A row whose occurrences two pieces share is counted in each: add them up.
        key, at = np.unique(np.concatenate(keys), return_inverse=True)
        count = np.bincount(at, weights=np.concatenate(counts))
        cell_type, count_type = self.types
        self.cells.append(
            ((key // rows).astype(cell_type), b * rows + key % rows, count.astype(count_type))
        )

    def done(self) -> _Occurrences:
        """Every redraw's cells in cell order, read a cell at a time by :meth:`cell`."""
        cell, flat, count = (np.concatenate(part) for part in zip(*self.cells, strict=True))
        order = np.argsort(cell, kind="stable")
        self.cells = [(cell[order], flat[order], count[order])]
        self.starts = np.searchsorted(self.cells[0][0], np.arange(len(self.z) + 1))
        return self

    def cell(self, j: int) -> tuple[NDArray, NDArray]:
        """Cell ``j``'s rows, by their place in ``(redraws, rows)``, and their counts there."""
        assert self.starts is not None
        _, flat, count = self.cells[0]
        lo, hi = self.starts[j], self.starts[j + 1]
        return flat[lo:hi], count[lo:hi]


class _Split:
    """One model's CORP split at each threshold, its cell-rule totals and its redraws."""

    def __init__(
        self,
        law: RowLaw,
        redraws: int,
        seed: int,
        inside: tuple[NDArray[np.intp], NDArray[np.float64]] | None = None,
        outcomes: NDArray[np.float64] | _Occurrences | None = None,
    ) -> None:
        from superglm.evaluation._threshold_kernels import native

        self.response, self.mass = native(law.response), native(law.mass)
        #: Supplied redraws read in place of the law's own: ``(redraws, rows)`` outcomes, or
        #: their cells (``_Occurrences``) where a row stands for several.
        self.outcomes = outcomes
        #: Outcomes inside a count's step cell (``_inside_steps``), grouped by their cell.
        self.inside = None
        if inside is not None:
            held = np.flatnonzero(inside[1])
            held = held[np.argsort(inside[0][held], kind="stable")]
            self.inside = (held, inside[0][held], self.mass[held] * inside[1][held])
        self.total = float(np.sum(law.mass))
        self.mcb: list[float] = []
        self.dsc: list[float] = []
        self.unc: list[float] = []
        #: The last threshold's forecast, recalibration and climatology, for the next cell.
        self.previous: tuple[NDArray, NDArray, float] | None = None
        self.totals = np.zeros(3)  # MCB, DSC and UNC integrated over the thresholds
        obs_mass = getattr(law, "observation_mass", law.mass)
        whole = np.rint(obs_mass)
        self.case_weighted = getattr(law, "weight_reading", None) == "case" and not np.all(
            law.mass == 1.0
        )
        self.null: list[NDArray] = []
        #: Redraws stand for the rows where each row is a whole count of observations (including
        #: 1 per physical row under case weights, weighted by each row's case weight).
        self.redrawn = outcomes is not None or (bool(redraws) and np.array_equal(whole, obs_mass))
        self.rng = np.random.default_rng(seed)
        self.uniforms = self.counts = self.hits = self.next = None
        if isinstance(outcomes, _Occurrences):
            self.hits = np.zeros((redraws, len(whole)), dtype=np.int64)
        if outcomes is not None:
            return
        if self.redrawn and np.all(whole == 1.0):
            self.uniforms = self.rng.random((redraws, len(whole)))
        elif self.redrawn:
            self.counts = whole.astype(np.int64)
            self.hits = np.zeros((redraws, len(whole)), dtype=np.int64)
            #: Each redraw's least uniform level among each row's outcomes not yet reached.
            self.next = self._least(
                np.zeros(self.hits.shape), np.broadcast_to(self.counts, self.hits.shape)
            )

    def step(self, j: int, z: NDArray, forecast: NDArray, events: NDArray, lattice: bool) -> None:
        from superglm.evaluation._threshold_kernels import (
            cell_split,
            native,
            observed_fit,
            whole_sum,
        )

        mass, total = self.mass, self.total
        forecast = native(forecast)
        order = native(np.argsort(forecast), np.intp)
        sorted_forecast, sorted_mass = native(forecast[order]), native(mass[order])
        squares = float(np.dot(mass, forecast * forecast))
        # The side of the events the law expects fewer of, read the same by every redraw.
        whole, whole_carry = whole_sum(sorted_forecast, sorted_mass)
        side = (2.0 * (whole + whole_carry) <= total, whole, whole_carry)
        outcome = native(mass * events)
        cross, fitted, recalibrated = observed_fit(
            order, sorted_forecast, sorted_mass, outcome, *side
        )
        at_or_below = float(np.sum(outcome))
        climate = at_or_below / total
        # The redraws' own formula, so an MCB no draw can move ties its redraws exactly.
        self.mcb.append((squares - 2.0 * cross + fitted) / total)
        # Events are 0 or 1: sum m (R - e)^2 = sum m e - fitted, sum m (c - e)^2 = sum m e (1 - c).
        self.dsc.append((fitted - climate * at_or_below) / total)
        self.unc.append(climate * ((total - at_or_below) / total))
        current = (forecast, native(recalibrated), climate)
        if lattice:
            width = (z[j + 1] - z[j]) if j + 1 < len(z) else 1.0
            self.totals += width * np.array([self.mcb[-1], self.dsc[-1], self.unc[-1]])
            if self.inside is not None:
                self.totals += self._inside_cell(j, forecast, recalibrated, climate)
        elif self.previous is not None:
            cell = cell_split(z[j - 1], z[j], self.response, mass, *self.previous, *current)
            self.totals += np.asarray(cell) / total
        self.previous = current
        if self.redrawn:
            outcomes = (
                self._redrawn_counts(forecast)
                if self.outcomes is None
                else self._supplied_events(j, float(z[j]))
            )
            if self.case_weighted:
                null_mcbs = np.empty(len(outcomes), dtype=np.float64)
                for b in range(len(outcomes)):
                    drawn_outcome = native(mass * outcomes[b])
                    cross_b, fitted_b, _ = observed_fit(
                        order, sorted_forecast, sorted_mass, drawn_outcome, *side
                    )
                    null_mcbs[b] = (squares - 2.0 * cross_b + fitted_b) / total
                self.null.append(null_mcbs)
            else:
                self.null.append(
                    _redrawn_mcbs(
                        order, sorted_forecast, sorted_mass, outcomes, side, squares, total
                    )
                )

    def _supplied_events(self, j: int, level: float) -> NDArray:
        """Each supplied redraw's events at threshold ``j``, ``level``, by rows: an outcome at
        or below it, or a row's count of its occurrences' outcomes at or below it, as
        ``_redrawn_counts`` reads a row of several, which adds cell ``j``'s counts to the
        last threshold's (``_Occurrences``)."""
        from superglm.evaluation._threshold_kernels import native

        if not isinstance(self.outcomes, _Occurrences):
            assert self.outcomes is not None
            return native(self.outcomes <= level, np.bool_)
        assert self.hits is not None
        flat, count = self.outcomes.cell(j)
        self.hits.reshape(-1)[flat] += count
        return native(self.hits, np.int64)

    def _inside_cell(
        self, j: int, forecast: NDArray, recalibrated: NDArray, climate: float
    ) -> NDArray[np.float64]:
        """Step cell ``j``'s MCB, DSC and UNC from each outcome inside it to the cell's end.

        There the event is 1 where the held threshold's is 0, which adds ``2 (end - y)(R -
        F)`` to MCB's ``(F - e)^2 - (R - e)^2``, ``2 (end - y)(R - c)`` to DSC's and
        ``(end - y)(1 - 2c)`` to UNC's ``(c - e)^2``: together the area's ``(end - y)(1 - 2F)``.
        """
        assert self.inside is not None
        rows, cells, weight = self.inside
        first, stop = np.searchsorted(cells, [j, j + 1])
        if first == stop:
            return np.zeros(3)
        at, share = rows[first:stop], weight[first:stop]
        lifted = recalibrated[at]
        return (
            np.array(
                [
                    2.0 * float(share @ (lifted - forecast[at])),
                    2.0 * float(share @ (lifted - climate)),
                    float(np.sum(share)) * (1.0 - 2.0 * climate),
                ]
            )
            / self.total
        )

    def _redrawn_counts(self, forecast: NDArray) -> NDArray:
        """Each redraw's count of each row's outcomes at or below this threshold, by rows.

        A row of one outcome reads one uniform, ``1{U <= F(z)}``, at every threshold. A row of
        ``m`` outcomes is ``m`` uniforms, of which it keeps the count at or below the last
        threshold that reached one and the least of the rest, ``V``; the others are uniform
        above ``V``. A threshold with ``V <= F(z)`` adds ``V``'s outcome and a binomial count
        of the other ``k - 1`` left, each below with chance ``(F(z) - V) / (1 - V)``, and keeps
        the least of those still above ``F(z)``. So the counts are the empirical distribution
        of ``m`` draws at every threshold, never expanded into ``m`` rows, and a threshold
        draws only for the rows it reaches.
        """
        from superglm.evaluation._threshold_kernels import native

        if self.uniforms is not None:
            return native(self.uniforms <= forecast, np.bool_)
        assert self.counts is not None and self.hits is not None and self.next is not None
        hits, least = self.hits.reshape(-1), self.next.reshape(-1)
        reached = np.flatnonzero(self.next <= forecast)
        rows = reached % len(forecast)
        level, floor = forecast[rows], least[reached]
        left = self.counts[rows] - hits[reached] - 1
        with np.errstate(divide="ignore", invalid="ignore"):
            chance = np.where(level < 1.0, (level - floor) / (1.0 - floor), 1.0)
        more = self.rng.binomial(left, np.clip(chance, 0.0, 1.0))
        hits[reached] += 1 + more
        rest = left - more
        least[reached] = np.inf
        above = rest > 0
        least[reached[above]] = self._least(level[above], rest[above])
        return native(self.hits, np.int64)

    def _least(self, floor: NDArray, left: NDArray) -> NDArray:
        """The least of ``left`` uniform levels on ``(floor, 1)``: ``floor + (1 - floor) B``,
        ``B = 1 - W^(1 / left)`` the least of ``left`` standard uniforms for ``W`` uniform,
        read as ``-expm1(log W / left)``."""
        with np.errstate(divide="ignore"):
            share = -np.expm1(np.log(self.rng.random(np.shape(floor))) / left)
        return floor + (1.0 - floor) * share


def _redrawn_mcbs(
    order: NDArray, sorted_forecast: NDArray, sorted_mass: NDArray, outcomes: NDArray,
    side: tuple[bool, float, float], squares: float, total: float,
) -> NDArray[np.float64]:  # fmt: skip
    """Each redraw's MCB at one threshold, in one block of redraws per pooled task.

    Rows of one outcome each (events as booleans) and rows of several (counts) each take a
    pass over their minority rows, which gives ``pav_fit``'s bits. A redraw's MCB reads
    only its own outcomes, so the values are the same at any thread count and any blocking.
    """
    from superglm._parallel import pool_workers, pooled_for, section_threads
    from superglm.evaluation._threshold_kernels import (
        count_redrawn_mcbs,
        native,
        tie_runs,
        unit_redrawn_mcbs,
    )

    count, redraws = len(order), len(outcomes)
    unit = outcomes.dtype == np.bool_
    # A block holds the PAV stack's scratch vectors and the minority rows' positions and sides.
    scratch = (24 if unit else 32) * count
    workers = min(pool_workers(redraws, scratch), section_threads())
    edges = np.linspace(0, redraws, workers + 1).astype(np.intp)
    blocks = [(int(lo), int(hi)) for lo, hi in zip(edges[:-1], edges[1:], strict=True) if hi > lo]
    start, end = tie_runs(sorted_forecast)
    ones_minor, whole, carry = side
    cumulative = None if unit else native(np.concatenate(([0.0], np.cumsum(sorted_mass))))

    def fit(block: tuple[int, int]) -> NDArray[np.float64]:
        drawn = outcomes[block[0] : block[1]]
        if cumulative is None:
            return unit_redrawn_mcbs(
                order, sorted_forecast, start, end, drawn, ones_minor, whole, carry, squares, total
            )
        return count_redrawn_mcbs(
            order, sorted_forecast, sorted_mass, cumulative, start, end, drawn, ones_minor,
            whole, carry, squares, total,
        )  # fmt: skip

    return np.concatenate(pooled_for(fit, blocks, scratch))


def _luck(
    split: _Split, z: NDArray, lattice: bool, alpha: float
) -> tuple[NDArray | None, dict[str, Any]]:
    """The luck line at every threshold, and the totals' Monte Carlo reading on the thresholds'
    trapezoid (steps for counts)."""
    if not split.null:
        empty = ("mcb_luck", "mcb_p", "mcb_on_thresholds", "outside", "luck_source")
        return None, dict.fromkeys(empty)
    from superglm.stats.bands import monte_carlo_level

    sims = np.column_stack(split.null)
    observed = np.asarray(split.mcb)
    line, live, _ = _upper_envelope(sims, alpha, observed)
    if lattice:
        widths = np.append(np.diff(z), 1.0)
        null_totals, seen = sims @ widths, float(observed @ widths)
    else:
        null_totals = np.trapezoid(sims, z, axis=1)
        seen = float(np.trapezoid(observed, z))
    return line, {
        "mcb_luck": monte_carlo_level(null_totals, alpha=alpha, larger_is_extreme=True),
        "mcb_p": float((1 + np.count_nonzero(null_totals >= seen)) / (len(null_totals) + 1)),
        "mcb_on_thresholds": seen,
        "outside": int(np.count_nonzero(live & (observed > line))),
        "luck_source": "model_law" if split.outcomes is None else "supplied",
    }


def _columns(law: RowLaw, z: NDArray, rows: NDArray[np.intp]) -> Iterator[NDArray]:
    """Each threshold's ``F`` over ``rows`` in turn, the grid read a block of thresholds at a
    time, of at most the row pass's cells."""
    from superglm.evaluation._moments import _BLOCK_CELLS

    step = max(1, _BLOCK_CELLS // max(len(rows), 1))
    for start in range(0, len(z), step):
        yield from law.cdf_grid(z[start : start + step], rows).T


def _decompose(
    laws: list[RowLaw],
    z: NDArray,
    lattice: bool,
    redraws: int,
    seed: int,
    supplied: list[NDArray | _Occurrences | None],
) -> tuple[list[_Split], NDArray]:
    """Sweep the thresholds once: every model's CORP split, its totals and its redraws, the
    ``supplied`` ones (``_supplied``) in place of its law's."""
    first = laws[0]
    every = np.arange(len(first.response))
    inside = _inside_steps(first.response, z) if lattice else None
    splits = [
        _Split(law, redraws, seed + _MODEL_STREAM * i, inside, outcomes)
        for i, (law, outcomes) in enumerate(zip(laws, supplied, strict=True))
    ]
    columns = [_columns(law, z, every) for law in laws]
    for j, level in enumerate(z):
        events = (first.response <= level).astype(np.float64)
        for column, split in zip(columns, splits, strict=True):
            split.step(j, z, next(column), events, lattice)
    return splits, np.asarray(splits[0].unc)


def _supplied(
    samplers: Mapping[str, Sampler] | None,
    laws: list[RowLaw],
    decompose: bool,
    redraws: int,
    seed: int,
    z: NDArray[np.float64],
) -> list[NDArray | _Occurrences | None]:
    """Each model's ``samplers=`` redraws (``_drawn``), or ``None`` where its own law redraws;
    refused in words before any threshold is read."""
    names = ("a", "b")[: len(laws)]
    if samplers is None:
        return [None] * len(laws)
    unknown = [key for key in samplers if key not in names]
    if unknown:
        raise ValueError(
            f"samplers= names {unknown[0]!r}, which is not a model here: its keys are 'a' and, "
            "with b=, 'b'"
        )
    if not decompose or redraws < 1:
        raise ValueError(
            "samplers= supplies the redraws behind a luck line, which only decompose=True "
            "draws, from n_redraws of at least 1; pass both, or leave samplers out"
        )
    return [
        None
        if samplers.get(name) is None
        else _drawn(name, samplers[name], law, redraws, seed + _MODEL_STREAM * i, z)
        for i, (name, law) in enumerate(zip(names, laws, strict=True))
    ]


def _drawn(
    name: str, sampler: Sampler, law: RowLaw, redraws: int, seed: int, z: NDArray[np.float64]
) -> NDArray | _Occurrences:
    """``redraws`` calls of ``sampler`` with one generator seeded ``seed``, each one outcome for
    every occurrence of the rows the law reads, in their order: one per row, and ``m`` in turn
    for a row of frequency weight ``m``. Rows of one each keep their outcomes, ``(redraws,
    rows)``; rows of several keep only their cells of the thresholds ``z``
    (``_Occurrences``), each piece of outcomes a call returns reduced as it arrives."""
    obs_mass = law.observation_mass
    whole = np.rint(obs_mass)
    if not np.array_equal(whole, obs_mass):
        raise ValueError(
            f"samplers={{'{name}': ...}} draws one outcome per occurrence, and some of model "
            f"{name}'s rows hold frequency weights that are not whole counts, which no number of "
            "outcomes stands for; leave samplers out"
        )
    size = int(np.sum(whole))
    rng = np.random.default_rng(seed)
    if size != len(whole):
        cells = _Occurrences(whole, z)
        for b in range(redraws):
            cells.add(b, _pieces(name, sampler(rng), size, b, several=True))
        return cells.done()
    drawn = np.empty((redraws, size))
    for b in range(redraws):
        start = 0
        for piece in _pieces(name, sampler(rng), size, b, several=False):
            drawn[b, start : start + len(piece)] = piece
            start += len(piece)
    return drawn


def _pieces(
    name: str, outcome: Any, size: int, b: int, *, several: bool
) -> Iterator[NDArray[np.float64]]:
    """Call ``b``'s outcomes as float64, an array as one piece or an iterator's pieces in
    turn; refused in words, once they are read, unless they are one finite outcome for each of
    the ``size`` occurrences. A piece past the last occurrence is counted, never given."""
    seen, unusable, odd = 0, 0, None
    for chunk in outcome if isinstance(outcome, Iterator) else (outcome,):
        piece = np.asarray(chunk, dtype=np.float64)
        if piece.ndim != 1:
            odd = piece.shape
            break
        seen += len(piece)
        if seen <= size:
            unusable += int(np.count_nonzero(~np.isfinite(piece)))
            yield piece
    shape = (seen,) if odd is None else odd
    if shape != (size,):
        each = "occurrences of the rows" if several else "rows"
        weights = "are left out" + (", a row of frequency weight m stands for m" if several else "")
        raise ValueError(
            f"samplers['{name}'] returned outcomes of shape {shape}; it must return "
            f"one for each of the {size} {each} the model reads (rows of weight zero "
            f"{weights}), in their order"
        )
    if unusable:
        raise ValueError(
            f"samplers['{name}'] returned {unusable} outcomes that are not finite in redraw "
            f"{b}; every redraw needs a finite outcome on every row"
        )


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
    samplers: Mapping[str, Sampler] | None = None,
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
        for counts (up to 2,048 of them; a law reaching further gets 200 levels). Whole-number
        thresholds of counts are integrated as steps, any others as lines between them.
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
    samplers : mapping of {"a", "b"} to callable, optional
        A model's redraws in place of its law's, such as a holdout predictive check's at the
        fit's posterior draws (Moran, Blei and Ranganath 2024). ``sampler(rng)`` is called
        ``n_redraws`` times with one generator seeded from ``seed`` and returns one outcome for
        each row the model reads (rows of weight zero left out), in their order; each threshold
        reads it as ``outcome <= z``. A row of frequency weight ``m`` takes ``m`` outcomes in
        turn, one per occurrence, and each threshold reads their count at or below it. The
        outcomes may come as one array or as an iterator of arrays, pieces of them in their
        order: rows that stand for several then keep only each row's count between thresholds,
        so memory holds one piece at a time, however many occurrences the rows stand for.
        Needs ``decompose=True`` and whole frequency weights.

    Returns
    -------
    ThresholdScores
        The curves, the difference with its band, the split, and per model the exact CRPS,
        the curve's area and their gap.

    Raises
    ------
    ValueError
        When a row is censored, the models read different rows, or a model has no law. The
        message says what to do. ``NonFiniteCrpsError``, a ``ValueError``, when a model's
        CRPS is not finite on some rows.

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
    from superglm.model.input_validation import shared_rows

    _warn_bounded(a, b, "crps_by_threshold")
    if clusters is not None and b is None:
        raise ValueError(
            "clusters= makes the difference's standard errors cluster-robust, and there is no "
            "difference without a second model; pass b= or leave clusters out"
        )
    models = [a] if b is None else [a, b]
    for model in models:
        y, sample_weight = shared_rows(model, y, sample_weight)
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
            raise NonFiniteCrpsError(
                f"model {name}'s CRPS is not finite on {len(unusable)} of {len(values)} rows "
                f"(first: row {int(first.positions[unusable[0]])}), so its curve would not be "
                "its CRPS; check those rows' predicted law, or leave them out"
            )
    crps = [_weighted_mean(values, first.mass) for values in exact]
    lattice = all(law.lattice for law in laws)
    if thresholds is None:
        z = _default_grid(laws, int(n_points), max(max(crps), 1e-300))
        # Past _LATTICE_POINTS counts the grid is levels read as lines.
        lattice = lattice and bool(np.array_equal(z, np.arange(len(z), dtype=np.float64)))
    else:
        z = np.unique(np.asarray(thresholds, dtype=np.float64))
        if z.ndim != 1 or len(z) < 2 or not np.all(np.isfinite(z)):
            raise ValueError("thresholds must be at least two finite amounts")
        # A count law's Brier score holds from one whole number to the next, so whole-number
        # thresholds are read as steps; any other grid by the cell rule. The areas and the
        # split read the same rule.
        lattice = lattice and bool(np.all(z == np.floor(z)))
    supplied = _supplied(samplers, laws, decompose, int(n_redraws), int(seed), z)
    labels = None if clusters is None else _labels("clusters", clusters, X, first)
    curves, areas, moments = _row_pass(laws, z, labels, lattice)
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
        splits, unc = _decompose(laws, z, lattice, int(n_redraws), int(seed), supplied)
        extra["unc"] = unc
        for name, split in zip(names, splits, strict=True):
            line, reading = _luck(split, z, lattice, float(alpha))
            mcb, dsc, unc = (float(value) for value in split.totals)
            totals[name].update(mcb=mcb, dsc=dsc, unc=unc, **reading)
            extra[f"mcb_{name}"] = np.asarray(split.mcb)
            extra[f"dsc_{name}"] = np.asarray(split.dsc)
            extra[f"luck_{name}"] = line
    fractional = int(np.count_nonzero(first.response != np.floor(first.response)))
    notes = _notes(totals, lattice, fractional if lattice else 0)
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


def _notes(
    totals: Mapping[str, Mapping[str, Any]], lattice: bool, fractional: int
) -> tuple[str, ...]:
    """The payload's notes on the counts and on each curve's area against its CRPS.

    The cell rule places each outcome's step exactly, so its area misses the CRPS only by the
    omitted ends, which lower it, and where a law is not linear between thresholds. A grid
    that resolves the law misses a share of the CRPS. A gap larger than the CRPS itself is an
    area more than twice it: a law rising faster than the thresholds are spaced, which a
    share of a CRPS near 0 cannot describe. Either note says that a split's totals, integrated
    by the same rule, can carry the grid's error too: on such a grid the MCB total can fall
    below 0. The gap is their combined error, so it sizes none of them alone.
    """
    notes = []
    if lattice and not fractional:
        notes.append(
            "the outcomes are counts, so each Brier score holds from one whole number to the "
            "next: draw the curves as bars over the counts"
        )
    elif lattice:
        notes.append(
            f"{fractional} outcomes are not whole numbers, which the models' count laws never "
            "give: the area places each one's step where it falls, so it is still the CRPS, "
            "but a Brier score no longer holds to the next whole number. If the outcomes are "
            'rates, fit with weight_semantics="prior" and the exposure as sample_weight, or '
            "model the counts with the exposure as an offset"
        )
    for name, entry in totals.items():
        crps, gap = entry["crps"], abs(entry["gap"])
        split = ", and the split's totals can carry the grid's error too" if "mcb" in entry else ""
        if gap > max(crps, 0.0):
            notes.append(
                f"the thresholds cannot resolve model {name}'s law: on some rows it rises more "
                "steeply than they are spaced (a point mass, or a spread far below their "
                f"spacing), so the curve's area is not the model's CRPS{split}. Each "
                "threshold's Brier score is exact; to draw the curve between them, pass "
                "thresholds= spaced finer than the law's spread"
            )
        elif gap > 1e-3 * crps:
            notes.append(
                f"model {name}'s curve misses {100.0 * gap / crps:.2g}% of its CRPS on these "
                f"thresholds{split}; pass a finer or wider grid as thresholds="
            )
    return tuple(notes)


__all__ = ["NonFiniteCrpsError", "ThresholdScores", "crps_by_threshold"]
