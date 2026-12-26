"""An affine restriction of a REML design to its freely fitted level, cell and slope effects."""

from dataclasses import replace
from typing import cast

import numpy as np
import scipy.sparse
import scipy.sparse.linalg
from numpy.typing import NDArray

from superglm._family_link import working_mean
from superglm._roundoff import PENALTY_RANK_CUT
from superglm.diagnostics.separation import (
    Recession,
    SeparatedLevels,
    SeparatedTerm,
    _flagged_rows,
    emit_separation_findings,
    response_boundaries,
    separated_slopes,
)
from superglm.features.constraint import rule_reach, rules_of
from superglm.features.interaction import (
    NumericCategorical,
    NumericInteraction,
    SplineCategorical,
    SplineNumeric,
)
from superglm.features.missing import BLOCK, averaged_codes, level_codes, own_blocks
from superglm.features.numeric import Numeric
from superglm.features.ordered_categorical import resolve_interaction_parent_of
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    DesignMatrix,
    SparseGroupMatrix,
)
from superglm.model.estimability_ops import (
    HELD_TOLERANCE,
    PREDICTION_TOLERANCE,
    data_null_directions,
)
from superglm.model.separated_levels import (
    named_rows,
    reads_stopped,
    record_separated_slopes,
    separated_labels,
)
from superglm.reml.identified import (
    penalized_columns,
    random_effect_columns,
    separated_bases,
    separated_set_labels,
)
from superglm.solvers.clip_rows import record_rescored, scored_held_rows, weighted_deviance_sum
from superglm.solvers.irls_state import working_eta
from superglm.solvers.mode_score import linear_predictor, one_hot_blocks
from superglm.solvers.rank import _earliest_representatives


def _emptied(dm, groups, columns) -> DesignMatrix:
    """Return ``dm`` with ``columns`` zeroed (one-hot rows route to their block's base)."""
    matrices = list(dm.group_matrices)
    for i, group in enumerate(groups):
        local = [column - group.start for column in columns if group.start <= column < group.end]
        if not local:
            continue
        matrix = matrices[i]
        if isinstance(matrix, CategoricalGroupMatrix):
            codes = np.arange(matrix.n_levels + 1)
            codes[local] = matrix.n_levels
            matrices[i] = CategoricalGroupMatrix(codes[matrix.codes], matrix.n_levels)
        elif isinstance(matrix, DenseGroupMatrix):
            values = matrix.M.copy()
            values[:, local] = 0.0
            matrices[i] = DenseGroupMatrix(values)
        else:  # Distinct-row compressed (averaged-blank factor) or sparse group matrix.
            keep = np.isin(np.arange(group.size), local, invert=True)
            if isinstance(matrix, SparseGroupMatrix):
                matrices[i] = SparseGroupMatrix(matrix.M.multiply(keep))
            else:
                matrices[i] = matrix.row_subset(slice(None))
                matrices[i].R_inv = matrix.R_inv * keep
    return DesignMatrix(matrices, dm.n, dm.p)


def inference_design(model):
    """Restore the fit's free columns when forming covariance on the fitted design."""
    held = getattr(getattr(model, "_result", None), "held_level_columns", ())
    return _emptied(model._dm, model._groups, held) if held else model._dm


def held_direction_support(held) -> np.ndarray | None:
    """``(p,)``: the coefficients the directions ``held`` (``open_directions``) move, or ``None``.

    The limiting conditional model leaves these directions of constancy free (Geyer 2009,
    sec. 3.4), as an unheld fit's rank record leaves them null: their coefficients have no
    standard error, and a contrast or row along one is not determined
    (``held_direction_moves``).
    """
    return None if held is None else abs(held)[1:].sum(axis=1) > 0.0


def held_direction_moves(held, contrast, intercept=0.0, centre=None, exact=0) -> bool:
    """Whether ``intercept * a + contrast @ beta`` moves along a direction of ``held``.

    ``a`` is the intercept on columns centred at ``centre``: a direction ``(d_0, d)``
    moves it by ``d_0 + centre @ d``. A shift within ``PREDICTION_TOLERANCE`` of the
    sum of term magnitudes is rounding, or within ``HELD_TOLERANCE`` for the first
    ``exact`` directions (also compared against 1, except for a single coefficient
    tested alone in its own column's units).
    """
    if held is None:
        return False
    contrast = np.asarray(contrast, dtype=np.float64)
    centre = np.zeros(contrast.size) if centre is None else np.asarray(centre, dtype=np.float64)
    moved = np.append(intercept, contrast + intercept * centre) @ held
    size = np.append(1.0, np.abs(centre)) * abs(intercept) + np.append(0.0, np.abs(contrast))
    least = np.where(np.arange(moved.size) < exact, HELD_TOLERANCE, PREDICTION_TOLERANCE)
    least_of_one = HELD_TOLERANCE if intercept or np.count_nonzero(contrast) > 1 else 0.0
    return bool(np.any(np.abs(moved) > least * (size @ abs(held)) + least_of_one))


def open_directions(model):
    """Return ``(1 + p, K)`` undetermined directions (intercept first), or ``None``.

    Combines the REML level-hold directions with the unpenalised null-space lines of
    any curves that lost all their rows to the hold (``held_level_lines``).
    """
    result = model._solver_pirls_result()
    held, lines = (getattr(result, f"held_{name}", None) for name in ("directions", "level_lines"))
    null = data_null_directions(model, curves=True) if lines is not None and lines.any() else None
    if null is None:
        return held
    # Orthonormal columns restricted away from held columns have singular values near 1 or 0.
    basis, sizes, _ = np.linalg.svd(null.dual, full_matrices=False)
    basis = np.where(np.abs(basis) > PREDICTION_TOLERANCE, basis, 0.0)[:, sizes > 0.5]
    slopes = basis / np.where(null.scale > 0.0, null.scale, 1.0)[:, None]
    first, size = -null.centre @ slopes, np.abs(null.centre) @ np.abs(slopes)
    first[np.abs(first) <= PREDICTION_TOLERANCE * size] = 0.0
    return scipy.sparse.hstack([held, np.vstack([first, slopes])], format="csc")


def _set_rows(dm, described):
    """The rows of a set ``separated_bases`` names: each named block at the named code."""
    codes = {start: matrix for start, matrix in one_hot_blocks(dm)}
    rows = np.ones(dm.n, dtype=bool)
    for start, level in described:
        matrix = codes[start]
        rows &= matrix.codes == (matrix.n_levels if level is None else level)
    return rows


def _bounded_columns(model) -> np.ndarray:
    """``(p,)`` bool: the columns a fit-time rule holds, on its own term or one it reaches.

    A cap or shape bounds every direction through such a column, so the constrained
    fit has a finite optimum along it: no direction of recession, nothing to hold. A
    level or cell recorded as separated is one its cap has no floor for.
    """
    mask = np.zeros(model._dm.p, dtype=bool)
    reach = rule_reach(model._specs, model._interaction_specs)
    for group in model._groups:
        name = group.feature_name
        spec = model._specs.get(name, model._interaction_specs.get(name))
        if name in reach.held or any(rule.mode == "fit" for rule in rules_of(spec)):
            bounded = np.ones(group.size, dtype=bool)
            if levels := getattr(spec, "_capped_levels", None):
                loose = separated_labels(spec)
                bounded = levels() & [own not in loose for own in spec._non_base]
            elif hasattr(spec, "_pairs") and name in set(reach.held) - reach.held_from_below:
                loose = _cells_below(model, spec, [owner for owner, _ in reach.held[name]])
                bounded = np.array([pair not in loose for pair in spec._pairs])
            mask[group.start : group.end] = bounded
    return mask


def _cells_below(model, cross, owners) -> set:
    """The separated cells of ``cross`` that run to zero below a ceiling on its ``owners``.

    A ceiling holds a cell to the one at its owner's base. Where that one is separated too,
    the ceiling decides between them.
    """
    cells = set(separated_labels(cross))
    loose = set(cells)
    for i, parent in enumerate(cross.parent_names):
        if parent not in owners:
            continue
        base = model._specs[parent]._base_level
        gone = separated_labels(model._specs[cross.parent_names[1 - i]])
        loose -= {c for c in cells if c[1 - i] in gone or (*c[:i], base, *c[i + 1 :]) in cells}
    return loose


def _repeats(moves, weights) -> tuple[NDArray, NDArray]:
    """Return ``(kept, vectors)`` spanning linear combinations of held directions moving no weighted row.

    ``moves`` ``(n, K)`` records each direction's row shifts; each column of ``vectors``
    is a null combination over ``kept``. Directions that uniquely move at least one row
    cannot participate and are pruned before taking zero eigenvectors of the Gram matrix.
    """
    moved = moves.tocsr()[weights > 0.0].tocsc()
    kept = own = np.arange(moves.shape[1])
    while own.size and kept.size:
        among = moved[:, kept].tocsr()
        among.eliminate_zeros()
        own = np.unique(among[np.diff(among.indptr) == 1].indices)
        kept = np.delete(kept, own)
    gram = (moved[:, kept].T @ moved[:, kept]).toarray()
    size = np.sqrt(np.diag(gram))
    size[size == 0.0] = 1.0
    values, vectors = np.linalg.eigh(gram / np.outer(size, size))
    return kept, vectors[:, values <= 1e-10] / size[:, None]


def held_level_edf(result, free) -> np.ndarray:
    """Return the ``(p,)`` EDF adjustment added by a REML fit's held columns to ``free``.

    Each held column adds 1. For each redundant held direction in
    ``result.held_level_repeats``, one column gives up its 1 — the last moving
    column after accounting for the free design's structural aliases, matching
    an unheld rank record. Structured fits lack a full rank record and split
    redundant 1s across copies, deducting whole 1s only.
    """
    held, p = list(result.held_level_columns), len(free)
    edf = np.zeros(p) if result.held_level_lines is None else result.held_level_lines[1].copy()
    edf[held] = 1.0
    if not result.held_level_repeats.shape[1]:
        return edf
    record = getattr(result.rank_info, "augmented", None)
    if record is None:
        order, null = np.flatnonzero(free + edf > 1.0 - 1e-6), np.zeros((p, 0))
    else:
        left_out, null = record.structural_aliases.copy(), record.parameter_null_basis
        left_out[held], null = False, null[:, ~null[held].any(axis=0)]
        order = np.argsort(left_out, kind="stable")
    whole = np.column_stack((null, result.held_level_repeats))
    for directions, change in ((whole, -1.0), (null, 1.0)):
        basis = np.linalg.qr(directions[order])[0]
        kept = _earliest_representatives(basis, order.size - basis.shape[1])
        edf[np.delete(order, cast(np.ndarray, kept))] += change
    return edf


def _side_by_side(blocks, height: int) -> scipy.sparse.csc_array:
    """Assemble ``(rows, values)`` column blocks horizontally into one sparse CSC matrix."""
    parts = []
    for rows, values in blocks:
        width = values.shape[1]
        at = np.repeat(rows, width), np.tile(np.arange(width), len(rows))
        parts.append(scipy.sparse.csc_array((values.ravel(), at), (height, width)))
    return cast(scipy.sparse.csc_array, scipy.sparse.hstack(parts, format="csc"))


class REMLLevelHold:
    """Affine level hold removing separated directions and their rows from a REML search.

    Separated levels, crossed cells, numeric values, per-level slopes, and joint sets
    carry directions along which the likelihood rises without bound. The REML search
    omits one pinned column per direction (``columns``) from the free design and sets
    ``weights`` to 0 on the rows moved towards their boundary, leaving the limiting
    conditional model (Geyer 2009, *Electron. J. Statist.* 3, sec. 3.4). The search's
    first fit on all rows anchors the offset along each direction.

    ``lift`` restores the held columns and advances along the directions so no excluded
    row sits above its first-fit predictor (or below it for an all-1 boundary).
    ``directions`` ``(1 + p, K)`` (intercept first) leave every retained row fixed;
    ``moves`` ``(n, K)`` gives their shifts on all rows.
    """

    @classmethod
    def for_model(cls, model, weights, offset, anchors, *, y, penalties=None, frame=None):
        """Build a level hold for ``model``'s design, or ``None`` if no direction separates.

        ``anchors`` is empty on the first call, or holds the first-fit anchors reused
        from an earlier hold on the same design.
        """
        boundaries = response_boundaries(model._distribution, model._link)
        if not boundaries or getattr(model, "_separation", "warn") != "warn":
            return None
        hold = cls(model, weights, offset, anchors, y, penalties)
        hold._find(model, boundaries, frame)
        return hold._close(model, boundaries, penalties) if hold.findings else None

    def __init__(self, model, weights, offset, anchors, y, penalties):
        self.given_weights = self.weights = np.asarray(weights, dtype=np.float64)
        self.given_offset, self.anchors = offset, anchors
        self.original = self.free = model._dm
        self.groups = model._groups
        self.y = np.asarray(y, dtype=np.float64)
        # A direction through a column a penalty or a fit-time rule bounds has a finite optimum.
        self._blocked = penalized_columns(model._dm.p, penalties) | _bounded_columns(model)

    def _hold(self, finding: Recession, *, named: bool) -> None:
        if not self.findings:
            self.live = self.y.copy()
        if not named:
            self.unnamed += range(len(self.columns), len(self.columns) + len(finding.pins))
        self.findings.append(finding)
        self.columns.extend(map(int, finding.pins))
        self.live[finding.rows[finding.leaves]] = np.nan

    def _hold_set(self, pin: int, at, direction, rows, leaves, by, *, named=True) -> None:
        """Record one held ``direction`` over indices ``at`` shifting ``rows`` by ``by``."""
        side = 1.0 if np.any(self.y[rows[leaves]] > 0.0) else -1.0
        moves = np.outer(by, [1.0, side])
        both = np.outer(direction, [1.0, side])
        self._hold(
            Recession(np.array([pin]), np.asarray(at), both, rows, leaves, moves), named=named
        )

    def _find(self, model, boundaries, frame, numbers=()) -> None:
        """Hold build-recorded findings, then alternate indicator-set and slope scans until fixed.

        Rows excluded by one round no longer anchor remaining terms, so scanning repeats
        until nothing new separates; late findings are recorded and disclosed here.
        ``numbers`` preserves numeric findings across a ``_read_again`` restart.
        """
        specs = {**model._specs, **model._interaction_specs}
        looked = -1  # the findings at the last look at the slopes
        found: list[SeparatedTerm] = list(numbers)
        self.findings: list[Recession] = []
        self.columns: list[int] = []
        self.unnamed: list[int] = []  # Positions in ``columns`` not covered by a term record.
        self.held_sets: list[str] = []
        self.live = self.y  # Copy of ``y`` with ``NaN`` on excluded rows.
        self._hold_named(model)
        named = named_rows(model, frame)
        crossings = [
            {name, *cross.parent_names}
            for name, cross in model._interaction_specs.items()
            if (getattr(cross, "_base1", None), getattr(cross, "_base2", None))
            in separated_labels(cross)
        ]
        while True:
            before = len(self.findings)
            found += self._hold_sets(specs, boundaries, named)
            for crossing in crossings if len(self.findings) == before else ():
                found += self._hold_sets(specs, boundaries, named, crossing)
            if len(self.findings) > looked:
                looked = len(self.findings)
                slopes = separated_slopes(
                    model._specs,
                    model._interaction_specs,
                    self.groups,
                    self.original,
                    self.live,
                    self.given_weights,
                    boundaries,
                    np.r_[False, self._blocked],
                    self.columns,
                    together=True,
                )
                terms = record_separated_slopes(
                    slopes, model._specs, model._interaction_specs, frame
                )
                found += terms
                self.held_sets += [name for f in terms if f.kind == "sets" for name in f.labels]
                for item in slopes:
                    told = all(reads_stopped(specs, name) for its in item.terms for name in its)
                    self._hold(item, named=told)
                if slopes and self._read_again(specs, frame):
                    numbers = [finding for finding in found if finding.kind == "values"]
                    return self._find(model, boundaries, frame, numbers)
            if len(self.findings) == before:
                break
        given = self.given_weights, self.given_offset
        emit_separation_findings(SeparatedLevels(found, specs, *given, model._link, frame), "warn")

    def _hold_named(self, model) -> None:
        """Hold separated categorical levels and crossed cells recorded at build time."""
        for group, matrix in zip(self.groups, self.original.group_matrices, strict=True):
            spec = model._specs.get(group.feature_name)
            one_hot = type(matrix) is CategoricalGroupMatrix and group.subgroup_type != BLOCK
            codes = matrix.codes if one_hot else averaged_codes(matrix, spec)
            if codes is None or self._blocked[group.sl].all():
                continue
            cross = model._interaction_specs.get(group.feature_name)
            labels = set(separated_labels(spec if cross is None else cross))
            # A crossed cell has its own indicator only on the emitted non-base
            # grid. Margins and pruned cells have no column in this block.
            names = [*spec._non_base, spec._base_level] if cross is None else [*cross._pairs, None]
            if not labels or group.size + 1 != len(names):
                continue
            held = np.array([name in labels for name in names])
            rows = _flagged_rows(codes, held, self.given_weights)
            for place, inside in zip(np.flatnonzero(held).tolist(), rows, strict=True):
                every = np.ones(inside.size, dtype=bool)
                if place < group.size:
                    at = [1 + group.start + place]
                    self._hold_set(group.start + place, at, [1.0], inside, every, every)
                    continue
                # The separated base is held against the first occupied healthy
                # level: in native coding this fixes that level's contrast to
                # the base. The intercept and other healthy contrasts stay free.
                used = codes[(self.weights > 0) & (codes >= 0)]
                support = np.bincount(used, minlength=len(names))
                healthy = np.flatnonzero(~held & (support > 0))
                if healthy.size:
                    at = np.r_[0, 1 + group.start : 1 + group.end]
                    direction = np.r_[1.0, np.full(group.size, -1.0)]
                    self._hold_set(group.start + healthy[0], at, direction, inside, every, every)

    def _hold_sets(self, specs, boundaries, named, crossing=()) -> list[SeparatedTerm]:
        """Hold separated indicator sets spanned by free one-hot columns and return new findings.

        Catches cross-term sets, margin or pruned cells, and compound sets missed by the
        per-term build scan. When ``crossing`` names an interaction and its parents, scans
        only those blocks on remaining rows so a separated base-by-base cell is isolated.
        """
        free = self.free = _emptied(self.original, self.groups, self.columns)
        looked = np.arange(self.y.size)
        if crossing:
            looked = np.flatnonzero((self.weights > 0.0) & ~np.isnan(self.live))
            matrices = [
                CategoricalGroupMatrix(np.full(looked.size, m.n_levels), m.n_levels)
                if isinstance(m, CategoricalGroupMatrix) and g.feature_name not in crossing
                else m.row_subset(looked)
                for g, m in zip(self.groups, free.group_matrices)
            ]
            free = DesignMatrix(matrices, looked.size, free.p)
        pivots, sets, bases = separated_bases(
            free,
            self.live[looked],
            self.given_weights[looked],
            self._blocked,
            random_effect_columns(free),
            boundaries=boundaries,
        )
        if not pivots.size:
            return []
        # Columns held in earlier rounds are empty in ``free``: a basis entry on one moves
        # no free row, but would move that column's rows on the original design.
        bases[self.columns] = 0.0
        left, found, seen = np.isnan(self.live), [], []
        blocks = one_hot_blocks(self.original)
        for pivot, described, basis in zip(pivots.tolist(), sets, bases.T, strict=True):
            members = _set_rows(free, described)
            by = sum(np.append(basis[at : at + m.n_levels], 0.0)[m.codes] for at, m in blocks)
            # the intercept part that, with ``basis``, moves no row outside the set
            row = int(np.argmin(members))
            direction = np.append(float(members[row]) - by[looked[row]], basis)
            by += direction[0]
            by[np.abs(by) <= PREDICTION_TOLERANCE] = 0.0
            direction[np.abs(direction) <= PREDICTION_TOLERANCE * np.max(np.abs(basis))] = 0.0
            at, rows = np.flatnonzero(direction), np.flatnonzero((by != 0.0) & (self.weights > 0.0))
            self._hold_set(pivot, at, direction[at], rows, ~left[rows], by[rows], named=False)
            if left[rows].all() or any(np.array_equal(members, other) for other in seen):
                continue
            seen.append(members)
            (name,) = separated_set_labels(self.groups, [described], specs)
            self.held_sets.append(name)
            leaves = rows[~left[rows]]
            if named[leaves].all():  # Already covered by a build-recorded level or cell.
                continue
            boundary = "one" if self.y[leaves[0]] > 0.0 else "zero"
            found.append(SeparatedTerm(name, "sets", boundary, [name], len(sets), rows=(leaves,)))
        return found

    def _read_again(self, specs, frame) -> bool:
        """Rebuild numeric blocks with clamping applied and return whether any block changed.

        A numeric term found after other rows left may have excluded rows beyond its single
        off-boundary value; those rows must clamp there in products and per-level slopes too.
        """
        matrices, changed = list(self.original.group_matrices), False
        for i, group in enumerate(self.groups):
            term = specs[group.feature_name]
            if not isinstance(term, Numeric | NumericInteraction | NumericCategorical):
                continue
            if group.subgroup_type == BLOCK or not reads_stopped(specs, group.feature_name):
                continue
            names = getattr(term, "parent_names", (group.feature_name,))
            values = [(specs[name], frame.column_array(name)) for name in names]
            read = term.transform(*(resolve_interaction_parent_of(term, *own)[1] for own in values))
            read = read[:, : group.size]
            if not np.array_equal(read, matrices[i].toarray()):
                matrices[i], changed = DenseGroupMatrix(read), True
                if isinstance(term, NumericCategorical):
                    term._separated_places = {}
        self.original = DesignMatrix(matrices, self.original.n, self.original.p)
        return changed

    def _close(self, model, boundaries, penalties):
        """Finalise weights, directions, redundant repeats and lost curve lines once all scans finish.

        If no off-boundary responses remain outside the excluded rows, all rows keep their
        weights and the offset alone carries the held directions.
        """
        self.left = np.isnan(self.live)
        rest = self.y[(self.weights > 0.0) & ~self.left]
        if np.any(rest > 0.0) and ("one" not in boundaries or np.any(rest < 1.0)):
            self.weights = np.where(self.left, 0.0, self.weights)
        else:
            self.left[:] = False
        given = self.given_offset
        self.offset = np.zeros(self.y.size) if given is None else given.copy()
        self.free = _emptied(self.original, self.groups, self.columns)
        # Each finding's final column is a linear combination of its earlier ones.
        self.directions = _side_by_side(
            [(finding.at, finding.directions[:, :-1]) for finding in self.findings],
            1 + self.original.p,
        )
        self.moves = _side_by_side(
            [(finding.rows, finding.moves[:, :-1]) for finding in self.findings], self.y.size
        )
        kept, vectors = _repeats(self.moves, self.given_weights)
        self.repeats = self.directions[1:, kept] @ vectors
        self.lines = self._lines(model, penalties or ())
        if self.anchors:
            self._anchor()
        return self

    def _lines(self, model, penalties) -> NDArray:
        """Return ``(2, p)`` counts of penalty null-space lines for curves emptied by the hold.

        Covers per-level curves whose level left, main curves whose base left, and
        spline-by-numeric terms left with one numeric value. Row 0 totals all lost lines;
        row 1 counts only those independent of the held directions (for ``effective_df``).
        """
        lines = np.zeros((2, self.original.p))
        blocks = own_blocks(self.groups, self.original)
        given, used = self.given_weights > 0.0, self.weights > 0.0
        gone: dict[tuple, list[NDArray]] = {}
        for name, spec in model._interaction_specs.items():
            if isinstance(spec, SplineCategorical):
                curve, factor = spec.parent_names
                codes, levels = level_codes(blocks[factor]), model._specs[factor]._non_base
                for place in np.setdiff1d(codes[given], codes[used]):
                    own = (name, levels[place]) if place < len(levels) else (curve, None)
                    gone.setdefault(own, []).append(np.flatnonzero(given & (codes == place)))
            elif isinstance(spec, SplineNumeric):
                if np.ptp(blocks[spec.parent_names[1]].toarray()[used]) == 0.0:
                    gone[name, None] = [np.flatnonzero(given & ~used)]
        penalised = {part.group_name for part in penalties}
        lost = [
            (group, matrix, rows)
            for group, matrix in zip(self.groups, self.original.group_matrices)
            for rows in gone.get((group.feature_name, group.level), ())
            if group.name in penalised
        ]
        moves, repeats = self.moves, self.repeats.shape[1]
        for group, matrix, rows in lost:
            omega = sum(part.omega_ssp for part in penalties if part.group_name == group.name)
            values, vectors = np.linalg.eigh(omega)
            free = vectors[:, values <= PENALTY_RANK_CUT * values[-1]]
            own = _side_by_side([(rows, matrix.row_subset(rows).toarray() @ free)], self.y.size)
            moves = scipy.sparse.hstack([moves, own], format="csc")
            before, repeats = repeats, _repeats(moves, self.given_weights)[1].shape[1]
            counted = free.shape[1] - (repeats - before)
            lines[:, group.sl] += np.array([[free.shape[1]], [counted]]) / group.size
        return lines

    def design(self, dm, *, original=False):
        """Return ``dm`` with held blocks replaced by the emptied or original blocks."""
        source = (self.original if original else self.free).group_matrices
        held = [any(g.start <= column < g.end for column in self.columns) for g in self.groups]
        matrices = [source[i] if held[i] else m for i, m in enumerate(dm.group_matrices)]
        return DesignMatrix(matrices, dm.n, dm.p)

    def _solve(self, values, *, transposed=False) -> NDArray:
        """Solve ``P a = values`` (or ``P' a = values``) on the held-column submatrix ``P``."""
        held = self.directions[1 + np.array(self.columns)].tocsc()
        return np.atleast_1d(
            scipy.sparse.linalg.spsolve(held.T.tocsc() if transposed else held, values)
        )

    def _anchor(self) -> None:
        """Project first-fit held column values onto the direction basis and add them to ``offset``."""
        self.amounts = self._solve(self.anchors["columns"])
        self.offset += self.moves @ self.amounts

    def bootstrap(self, solve, **kwargs):
        """Run the search's first fit on the full design and project it onto the free design.

        Returns the resulting state with the held-direction components subtracted out and
        re-anchored through ``offset``.
        """
        if self.anchors:
            return solve(**kwargs)
        # No geometry formed on the unrestricted columns can seed a later
        # coefficient solve. Its inverse still seeds the initial lambda step.
        kwargs["X"] = self.design(kwargs["X"], original=True)
        kwargs["weights"] = self.given_weights
        for key in ("_initial_data_reuse", "_fisher_data_reuse", "_raw_moment_policy"):
            kwargs.pop(key, None)
        result, inverse, gram = solve(**kwargs)
        self.anchors["columns"] = result.beta[self.columns]
        self.anchors["predictor"] = linear_predictor(kwargs["X"], result, self.given_offset)
        self._anchor()
        out = self.directions @ self.amounts
        beta = result.beta - out[1:]
        beta[self.columns] = 0.0
        # The next solve re-centres the raw intercept in the free design.
        result = replace(
            result,
            beta=beta,
            intercept=result.intercept - out[0],
            centred_intercept=None,
            state_center=None,
        )
        return result, inverse, gram

    def _no_higher(self, now: NDArray) -> NDArray:
        """Compute an ``[intercept, beta]`` shift so no excluded row exceeds its first-fit predictor.

        Updates ``now`` in place, visiting findings in reverse order because a later
        finding's direction can move an earlier finding's rows, never the reverse.
        """
        move, first = np.zeros(1 + self.original.p), self.anchors["predictor"]
        for finding in reversed(self.findings):
            rows, push = finding.rows[finding.leaves], finding.moves[finding.leaves, -1]
            far = max(0.0, float(np.max((first[rows] - now[rows]) / push, initial=0.0)))
            move[finding.at] += far * finding.directions[:, -1]
            now[finding.rows] += far * finding.moves[:, -1]
        return move

    def lift(self, model, result):
        """Lift ``result`` from the free design back onto ``model``'s original design.

        Retained rows keep their linear predictor; excluded rows are kept at or below
        their first-fit predictor (``_no_higher``) and added back to ``deviance``.
        """
        now = linear_predictor(model._dm, result, self.offset)
        model._dm = self.design(model._dm, original=True)
        move = self.directions @ self.amounts
        if self.left.any():
            move += self._no_higher(now)
        pair = model._distribution, model._link
        eta, y, weights = now[self.left], self.y[self.left], self.given_weights[self.left]
        mu = working_mean(*pair, working_eta(*pair, eta, weights))
        clipped = scored_held_rows(result, *pair, y, weights, eta)
        # About the point where no direction moves it, the centred intercept is the free design's.
        centre = result.state_center
        if centre is not None:
            centre = centre.copy()
            moved = self.directions[[0]].toarray()[0] + self.directions[1:].T @ centre
            centre[self.columns] -= self._solve(moved, transposed=True)
        # The free design omits held columns, so its EDF excludes them. Each independent
        # unpenalised held direction counts 1 (``held_level_edf``).
        lifted = replace(
            result,
            beta=result.beta + move[1:],
            intercept=result.intercept + move[0],
            state_center=centre,
            deviance=result.deviance
            + weighted_deviance_sum(model._distribution, y, weights, mu, clipped),
            effective_df=result.effective_df
            + len(self.columns)
            - self.repeats.shape[1]
            + float(self.lines[1].sum()),
            held_level_columns=tuple(self.columns),
            held_level_repeats=self.repeats,
            held_level_lines=self.lines,
            held_directions=self.directions,
            held_unnamed=tuple(self.unnamed),
            separated_rows=np.flatnonzero(self.left),
        )
        if clipped is not None:
            record_rescored(lifted, True)
        return lifted
