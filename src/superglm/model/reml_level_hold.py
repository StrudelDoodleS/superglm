"""An affine restriction of a REML design to its freely fitted level and cell effects."""

from dataclasses import dataclass, replace
from typing import cast

import numpy as np
import scipy.sparse

from superglm._family_link import pair_of
from superglm.diagnostics.separation import response_boundaries
from superglm.distributions import scale_is_known
from superglm.features.constraint import rule_reach, rules_of
from superglm.features.missing import averaged_codes
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DesignMatrix,
    SupportCompressedSSPGroupMatrix,
)
from superglm.model.estimability_ops import PREDICTION_TOLERANCE
from superglm.model.separated_levels import separated_labels
from superglm.reml.identified import (
    penalized_columns,
    random_effect_columns,
    separated_bases,
)
from superglm.solvers.dispersion import model_weight_semantics, pearson_dispersion_denominator
from superglm.solvers.mode_score import one_hot_blocks
from superglm.solvers.rank import _earliest_representatives


@dataclass(frozen=True)
class _HeldIndicators:
    full: CategoricalGroupMatrix | SupportCompressedSSPGroupMatrix
    free: CategoricalGroupMatrix | SupportCompressedSSPGroupMatrix
    levels: np.ndarray
    columns: np.ndarray


def _free_indicators(matrix, levels):
    if isinstance(matrix, SupportCompressedSSPGroupMatrix):
        # Averaged categorical block stored by distinct rows (``averaged_codes``).
        rows = matrix.B_unique.copy()
        rows[:, levels] = 0.0
        return SupportCompressedSSPGroupMatrix(rows, matrix.R_inv, matrix.bin_idx)
    codes = np.arange(matrix.n_levels + 1)
    codes[levels] = matrix.n_levels
    return CategoricalGroupMatrix(codes[matrix.codes], matrix.n_levels)


def inference_design(model):
    """Restore the fit's free columns when forming covariance on the fitted design."""
    dm = model._dm
    held = getattr(getattr(model, "_result", None), "held_level_columns", ())
    if not held:
        return dm
    matrices = list(dm.group_matrices)
    for i, group in enumerate(model._groups):
        local = [col - group.start for col in held if group.start <= col < group.end]
        if local:
            matrices[i] = _free_indicators(matrices[i], local)
    return DesignMatrix(matrices, dm.n, dm.p)


def held_direction_support(held) -> np.ndarray | None:
    """``(p,)``: the coefficients ``held`` (``PIRLSResult.held_directions``) moves, or ``None``.

    The limiting conditional model leaves these directions of constancy free (Geyer 2009,
    sec. 3.4), as an unheld fit's rank record leaves them null: their coefficients have no
    standard error, and a contrast or row along one is not determined
    (``held_direction_moves``).
    """
    return None if held is None else np.any(held[1:] != 0.0, axis=1)


def held_direction_moves(held, contrast, intercept=0.0, centre=None) -> bool:
    """Whether ``intercept * a + contrast @ beta`` moves along a direction of ``held``.

    ``a`` is the intercept on columns centred at ``centre``: a direction ``(d_0, d)``
    moves it by ``d_0 + centre @ d``. A move within ``PREDICTION_TOLERANCE`` of the sum of
    its terms' magnitudes is rounding.
    """
    if held is None:
        return False
    contrast = np.asarray(contrast, dtype=np.float64)
    centre = np.zeros(contrast.size) if centre is None else np.asarray(centre, dtype=np.float64)
    slopes = held[1:]
    moved = contrast @ slopes + intercept * (held[0] + centre @ slopes)
    size = np.abs(contrast) @ np.abs(slopes) + abs(intercept) * (
        np.abs(held[0]) + np.abs(centre) @ np.abs(slopes)
    )
    return bool(np.any(np.abs(moved) > PREDICTION_TOLERANCE * size))


def _pin(model, blocks, column):
    """Add one-hot ``column`` to its block's held indicators in ``blocks``."""
    i = next(k for k, group in enumerate(model._groups) if group.start <= column < group.end)
    group, matrix = model._groups[i], model._dm.group_matrices[i]
    known = blocks[i].levels if i in blocks else ()
    local = np.union1d(known, [column - group.start]).astype(np.intp)
    blocks[i] = _HeldIndicators(matrix, _free_indicators(matrix, local), local, group.start + local)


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


def _repeated_sets(owners, weights, columns, moves, p) -> np.ndarray:
    """Return ``(p, m)`` null directions for held sets spanned by other held sets.

    ``owners`` holds ``(row_indices, held_column)`` pairs and ``moves`` maps
    pivoted columns to their single-set directions. Iteratively peels off held
    sets with a unique positive-weight row, then takes the zero eigenvectors of
    the remaining indicator Gram matrix.
    """
    at, held = (np.concatenate(part) for part in zip(*owners, strict=True))
    sets = scipy.sparse.csr_array((1.0 * (weights[at] > 0), (at, held)), (weights.size, p))
    sets.eliminate_zeros()
    among, own = sets[:, columns], columns
    while own.size and columns.size:
        own = np.unique(among[np.diff(among.indptr) == 1].indices)
        columns = np.delete(columns, own)
        among = sets[:, columns]
    gram = (among.T @ among).toarray()
    size = np.sqrt(np.maximum(np.diag(gram), 1.0))
    values, vectors = np.linalg.eigh(gram / np.outer(size, size))
    mixes = vectors[:, values <= 1e-10] / size[:, None]
    repeats = np.zeros((p, mixes.shape[1]))
    for column, mix in zip(columns.tolist(), mixes, strict=True):
        if column in moves:
            repeats += np.outer(moves[column], mix)
        else:
            repeats[column] += mix
    return repeats


def held_level_edf(result, free) -> np.ndarray:
    """Return the ``(p,)`` EDF adjustment added by a REML fit's held columns to ``free``.

    Each held column adds 1. For each redundant held direction in
    ``result.held_level_repeats``, one column gives up its 1 — the last moving
    column after accounting for the free design's structural aliases, matching
    an unheld rank record. Structured fits lack a full rank record and split
    redundant 1s across copies, deducting whole 1s only.
    """
    held, p = list(result.held_level_columns), len(free)
    edf = np.zeros(p)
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


def _hold_separated_sets(model, blocks, owners, moves, y, weights, penalties):
    """Pin, in ``blocks``, every separated set they leave free; ``(sets, directions)``.

    A set of rows the one-hot columns move alone, every response at a boundary the link
    reaches only at infinite eta, has no finite maximum; the build-time scan misses a set
    formed across terms, a margin or pruned cell, and a label-held cell other columns move.
    Each round pins the pivots of ``separated_bases`` on the free design and looks again,
    so an aliased pivot's set is pinned once more, until no set moves alone. ``directions``
    (``1 + p`` rows, intercept first) move one set's rows by one, zero within ``predict.lm``'s
    estimability tolerance (Lenth 2015). Only ``separation="warn"`` holds; a binomial/log
    fit leaves its sets out of the Laplace approximation (``IdentifiedLaplace``) instead.
    A set through a column a fit-time rule bounds is left to the constrained fit.
    """
    boundaries = response_boundaries(model._distribution, model._link)
    if (
        not boundaries
        or getattr(model, "_separation", "warn") != "warn"
        or pair_of(model._distribution, model._link).mean_space_violation is not None
    ):
        return (), None
    bounded = _bounded_columns(model)
    sets, rows, directions = [], [], []
    while True:
        matrices = list(model._dm.group_matrices)
        for i, block in blocks.items():
            matrices[i] = block.free
        free = DesignMatrix(matrices, model._dm.n, model._dm.p)
        pivots, found, bases = separated_bases(
            free,
            y,
            weights,
            penalized_columns(free.p, penalties) | bounded,
            random_effect_columns(free),
            boundaries=boundaries,
        )
        if not pivots.size:
            break
        # Columns held in earlier rounds are empty in ``free``: a basis entry on one moves
        # no free row, but would move that column's rows on the original design.
        sunk = np.concatenate([block.columns for block in blocks.values()]) if blocks else []
        for pivot, described, basis in zip(pivots.tolist(), found, bases.T, strict=True):
            basis = basis.copy()
            basis[sunk] = 0.0
            _pin(model, blocks, pivot)
            members = _set_rows(free, described)
            inside = np.flatnonzero(members)
            owners.append((inside, np.full(inside.size, pivot)))
            # the intercept part that, with ``basis``, moves no row outside the set
            row = int(np.argmin(members))
            moved = sum(
                basis[start + matrix.codes[row]]
                for start, matrix in one_hot_blocks(free)
                if matrix.codes[row] < matrix.n_levels
            )
            direction = np.concatenate(([float(members[row]) - moved], basis))
            direction[np.abs(direction) <= PREDICTION_TOLERANCE * np.max(np.abs(basis))] = 0.0
            directions.append(direction)
            moves[pivot] = direction[1:]
            if not any(np.array_equal(members, seen) for seen in rows):
                rows.append(members)
                sets.append(described)
    return tuple(sets), (np.column_stack(directions) if directions else None)


class REMLLevelHold:
    """Keep native column indices for the penalty, factor and inference consumers.

    Map held indicator columns to the base (zero) bin. Their exactly zero
    columns have no free coordinate in the solver's rank decomposition.
    Only their original, finite contribution enters the offset.

    With ``y``, every separated set the labelled holds leave free is held too,
    by pivots (``_hold_separated_sets``) until the free design moves no set
    alone, so no direction of recession is left for the search to drift along,
    and every contrast the other rows determine stays free (Geyer 2009,
    *Electron. J. Statist.* 3, sec. 3.4). ``held_sets`` names them for the
    disclosure. Their ``directions`` are those of constancy of Geyer's limiting
    conditional model: no reader treats a contrast along one as determined
    (``held_direction_support``).
    """

    @classmethod
    def for_model(cls, model, weights, offset, anchors, *, y=None, penalties=None):
        blocks = {}
        owners, moves = [], {}  # Collected for ``_repeated_sets``.
        separated_columns = []
        bounded = _bounded_columns(model)
        for i, (group, matrix) in enumerate(
            zip(model._groups, model._dm.group_matrices, strict=True)
        ):
            spec = model._specs.get(group.feature_name)
            one_hot = type(matrix) is CategoricalGroupMatrix
            codes = matrix.codes if one_hot else averaged_codes(matrix, spec)
            if codes is None or bounded[group.sl].all():
                continue
            cross = model._interaction_specs.get(group.feature_name)
            labels = set(separated_labels(spec if cross is None else cross))
            if not labels:
                continue
            # A crossed cell has its own indicator only on the emitted non-base
            # grid. Margins and pruned cells have no column in this block.
            non_base = spec._non_base if cross is None else cross._pairs
            if matrix.shape[1] != len(non_base):
                continue
            held = [j for j, level in enumerate(non_base) if level in labels]
            n_separated = len(held)
            if cross is None and spec._base_level in labels:
                if pair_of(model._distribution, model._link).mean_space_violation is not None:
                    # Its reference direction spans the intercept and every
                    # level. The existing mean-space solve preserves invariance
                    # to offset shifts, including starts lowered from above 1.
                    continue
                # The separated base is held against the first occupied healthy
                # level: in native coding this fixes that level's contrast to
                # the base. The intercept and other healthy contrasts stay free.
                support = np.bincount(
                    codes[(weights > 0) & (codes >= 0)], minlength=len(non_base) + 1
                )
                ref = next(
                    (j for j, level in enumerate(non_base) if level not in labels and support[j]),
                    None,
                )
                if ref is not None:
                    held.append(ref)
                    moves[group.start + ref] = np.zeros(model._dm.p)
                    moves[group.start + ref][group.sl] = -1.0
            if held:
                local = np.asarray(held)
                free = _free_indicators(matrix, local)
                blocks[i] = _HeldIndicators(matrix, free, local, group.start + local)
                separated_columns.extend(blocks[i].columns[:n_separated])
                # A column held for a separated reference level represents the reference level's rows.
                # Blank rows carry code -1, indexing the trailing sentinel outside held columns.
                own = np.full(matrix.shape[1] + 2, -1)
                own[[*held[:n_separated], matrix.shape[1]][: len(held)]] = blocks[i].columns
                inside = np.flatnonzero(own[codes] >= 0)
                owners.append((inside, own[codes[inside]]))
        held_sets, directions = (
            ((), None)
            if y is None
            else _hold_separated_sets(model, blocks, owners, moves, y, weights, penalties)
        )
        if not blocks:
            return None
        columns = np.concatenate([block.columns for block in blocks.values()])
        return cls(
            blocks,
            columns,
            np.zeros_like(weights) if offset is None else offset.copy(),
            anchors,
            separated_columns,
            held_sets,
            directions,
            _repeated_sets(owners, weights, columns, moves, model._dm.p),
        )

    def __init__(
        self, blocks, columns, offset, anchors, separated_columns, held_sets, directions, repeats
    ):
        self.blocks = blocks
        self.columns = columns
        self.offset = offset
        self.anchors = anchors
        self.separated_columns = separated_columns
        self.held_sets = held_sets
        self.directions = directions
        self.repeats = repeats
        if anchors:
            self._add_offset()

    def design(self, dm, *, original=False):
        matrices = list(dm.group_matrices)
        for i, block in self.blocks.items():
            matrices[i] = block.full if original else block.free
        return DesignMatrix(matrices, dm.n, dm.p)

    def _add_offset(self):
        for block in self.blocks.values():
            shift = np.zeros(block.full.shape[1])
            shift[block.levels] = [self.anchors[j] for j in block.columns]
            self.offset += block.full.matvec(shift)

    def _capture(self, result):
        self.anchors.update(zip(self.columns, result.beta[self.columns], strict=True))
        self._add_offset()

    def bootstrap(self, solve, **kwargs):
        if self.anchors:
            return solve(**kwargs)
        # No geometry formed on the unrestricted columns can seed a later
        # coefficient solve. Its inverse still seeds the initial lambda step.
        kwargs["X"] = self.design(kwargs["X"], original=True)
        for key in ("_initial_data_reuse", "_fisher_data_reuse", "_raw_moment_policy"):
            kwargs.pop(key, None)
        result, inverse, gram = solve(**kwargs)
        beta = result.beta.copy()
        self._capture(result)
        beta[self.columns] = 0.0
        # The next solve re-centres the raw intercept in the free design.
        return replace(result, beta=beta, centred_intercept=None, state_center=None), inverse, gram

    def lift(self, model, result, weights):
        model._dm = self.design(model._dm, original=True)
        beta = result.beta.copy()
        beta[self.columns] = [self.anchors[j] for j in self.columns]
        # The free design omits held columns, so its EDF excludes them. Each independent
        # unpenalised held direction counts 1 (``held_level_edf``) and reduces Pearson's
        # residual degrees of freedom accordingly.
        edf = result.effective_df + self.columns.size - self.repeats.shape[1]
        rescale = 1.0
        if not scale_is_known(model._distribution):
            free, whole = (
                pearson_dispersion_denominator(
                    weights, df, weight_semantics=model_weight_semantics(model)
                )
                for df in (result.effective_df, edf)
            )
            rescale = free / whole
        # The free design's centre is zero on the held columns, so its
        # centred intercept is also valid with their contributions restored.
        return replace(
            result,
            beta=beta,
            effective_df=edf,
            phi=result.phi * rescale,
            solver_phi=None if result.solver_phi is None else result.solver_phi * rescale,
            held_level_columns=tuple(map(int, self.columns)),
            held_level_repeats=self.repeats,
            held_directions=self.directions,
        )
