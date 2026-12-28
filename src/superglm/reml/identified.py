"""The identified part of the Laplace approximation.

**The class.** A slope is weakly identified by its specification when no
penalty touches it and its column, centred on its shifted prior-weighted mean,
carries curvature only through rows whose prior weight is within the rounding
of an accumulation at the largest prior weight:

    sum_r w_r x~_rj^2 <= gamma_{n+} max_r(w_r) sum_{w_r > 0} x~_rj^2,

``gamma_k = k u / (1 - k u)`` (Higham 2002, Lemma 3.1), ``n+`` the rows with
positive prior weight, at unit variance factor so that it depends on the
design and prior weights alone. Only slopes outside every penalty component
are candidates.

**Why the Laplace approximation leaves it out.** Along such a slope the
likelihood is flat to within float64, so PIRLS reaches no reproducible value,
yet its log-curvature enters ``log|H|`` at full weight and would make every
smoothing parameter path-dependent. The approximation is taken over the
identified slopes ``I`` with ``W`` held at the fitted values: ``log|H_II|``,
the inverse ``[H_II^+, 0; 0, 0]`` and the rank come from one factorization of
``H_II`` (``IdentifiedLaplace``), and the REML objective, gradient,
``W(rho)`` correction and outer Hessian all read them. The fit keeps
``beta_W``, with its standard error from the full ``H``.

The set is decided once per fit, before any iterate, from the design and the
prior weights, and selects no route. With ``W`` empty every method returns
its argument, so every other fit is unchanged bit for bit.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
from numpy.typing import NDArray

from superglm._family_link import pair_of
from superglm._roundoff import SQRT_EPS
from superglm._roundoff import UNIT_ROUNDOFF as _UNIT_ROUNDOFF
from superglm._roundoff import gamma as _gamma
from superglm.group_matrix import (
    CategoricalGroupMatrix,
    DenseGroupMatrix,
    DesignMatrix,
    RandomEffectGroupMatrix,
    SupportCompressedSSPGroupMatrix,
)

_CHUNK = 8192


class WeakIdentificationWarning(UserWarning):
    """Some coefficients carry information only at the noise level of the data.

    Fires on ``fit_reml`` and names the affected coefficients.  Each belongs
    to a factor level or column with little or no weight, few observations or
    little information, or to columns that repeat one another closely: the
    data pin it down no better than the rounding of the computation does.
    Coefficients kept in the model stay in the estimates while those at the
    noise level are left out of smoothing-parameter (REML) selection; when
    the structured solver drops the small difference between nearly equal
    columns, it warns separately and leaves those columns without separate
    standard errors.  All named coefficients appear in ``model.diagnostics()``
    (per group under ``"weakly_identified"`` and under ``"_model"``).  To
    remove the warning, drop or merge the affected column or level, replace
    one near-copy column with the difference, or give its rows more weight or
    data.
    """


class SmoothingIdentificationWarning(WeakIdentificationWarning):
    """The data may not determine the smoothing of a model with about as many
    coefficients as observations.

    Fires once per ``fit_reml`` or ``fit_ncv`` (and ``SuperLSS.fit_reml``)
    whose model has at least one estimated smoothing parameter and at least
    ``N`` coefficients, intercept included (every distributional parameter's,
    for ``SuperLSS``), for ``N`` observations (the rows carrying weight, or
    the frequency weights' sum, which need not be a whole number). The count
    is a warning sign, not a proof that the fit can pass through every
    training row. At this size the smoothing criterion can have several
    near-equal minima: which one the search returns can depend on where it
    starts, and predictions away from the training rows can differ widely
    between them. The
    counts and the message are in
    ``model.diagnostics()["_model"]["smoothing_identification"]``, and for
    ``SuperLSS`` in ``model.diagnose()`` as the finding
    ``smoothing.identification``. To remove the warning, use fewer or simpler
    terms, fix the smoothing parameters, or fit more rows.

    In ``SuperGLM.fit_reml`` (when the coefficient-count check above does not
    already fire), this warning also fires for an estimated ``RandomEffect``
    with too few rows per level for REML's Laplace approximation (most often
    with binary responses), where the fitted standard deviation is likely 10%
    or more too small. The warning and the ``"random_effects"`` entry of
    ``model.diagnostics()["_model"]["smoothing_identification"]`` report each
    flagged term's fitted ``standard_deviation``, ``rows_per_level`` and
    estimated ``missing_share``; the fitted model itself is unchanged.
    """


def smoothing_identification_note(coefficients: int, observations: float) -> str:
    """The ``SmoothingIdentificationWarning`` message for these counts.

    An observation count that is not a whole number (fractional frequency weights)
    prints to 4 significant figures.
    """
    shown = f"{observations:,.0f}" if float(observations).is_integer() else f"{observations:,.4g}"
    return (
        f"The model has {coefficients:,} coefficients for {shown} observations, so the "
        "data may not determine its smoothing: different starts of the smoothing search can "
        "give different fits, and their predictions away from the training rows can differ "
        "widely. Use fewer or simpler terms, fix the smoothing parameters, or fit more rows."
    )


WEAK_IDENTIFICATION_NOTE = (
    "These coefficients carry information only at the noise level of the data (a factor "
    "level or column with little or no weight, observations or information, or columns that "
    "repeat one another to within rounding). They stay in "
    "the model; those whose information is at noise level are left out of "
    "smoothing-parameter selection, and their estimates and standard errors carry little "
    "information."
)


def penalized_columns(width: int, penalties: Sequence | None) -> NDArray:
    """``(width,)`` bool: the slopes some penalty component's block covers.

    A component whose ``lambda_policy`` fixes its smoothing parameter at zero
    (``LambdaPolicy.off()`` or ``fixed(0.0)``) adds nothing to ``S`` for the
    whole fit, so it identifies nothing: its slopes stay candidates.  The
    policy is part of the specification, so the classification still reads
    no data value.
    """
    mask = np.zeros(width, dtype=bool)
    for component in penalties or ():
        policy = getattr(component, "lambda_policy", None)
        if policy is not None and policy.is_off:
            continue
        mask[component.group_sl] = True
    return mask


def random_effect_columns(dm: DesignMatrix) -> NDArray:
    """Slope indices of every ``RandomEffectGroupMatrix`` block, ascending.

    In a structured factor's border such a block is complete, so its exposed
    levels sum to the intercept: a structural generator of the border's data
    part (``_structured.moments._border_generators``), which the factor's
    rebuild cannot leave out (``IdentifiedLaplace``).
    """
    columns, offset = [], 0
    for matrix in dm.group_matrices:
        width = matrix.shape[1]
        if isinstance(matrix, RandomEffectGroupMatrix):
            columns.append(np.arange(offset, offset + width))
        offset += width
    return np.concatenate(columns).astype(np.intp) if columns else np.zeros(0, dtype=np.intp)


def laplace_excluded_coefficients(
    dm: DesignMatrix,
    sample_weight: NDArray,
    penalties: Sequence | None,
) -> NDArray:
    """The slopes the Laplace approximation leaves out (module docstring), ascending.

    One-hot columns are evaluated in closed form from two transpose products
    (entries 0 and 1 about a centre in [0, 1] cannot cancel); a
    ``DenseGroupMatrix`` column is centred row by row in fixed chunks about its
    shifted prior-weighted mean, so its rounding scales with ``|x - c|`` and
    not with a column offset; a distinct-row support block weighs each distinct
    row once; any other unpenalized column is formed once by a design product.  A column with no centred mass on the weighted rows is an
    exact alias of the intercept, a rank decision, and is never in the set.
    """
    weights = np.asarray(sample_weight, dtype=np.float64)
    positive = weights > 0.0
    row_count = int(np.count_nonzero(positive))
    # Rows of weight 0, masked to an exact 0; None in the usual fit.
    zero_rows = None if row_count == weights.size else ~positive
    candidates = ~penalized_columns(dm.p, penalties)
    if row_count == 0 or not np.any(candidates):
        return np.zeros(0, dtype=np.intp)
    total = float(np.sum(weights))
    bar = _gamma(row_count) * float(np.max(weights))
    first = int(np.argmax(positive))
    curvature = np.zeros(dm.p)
    mass = np.zeros(dm.p)
    evaluated = np.zeros(dm.p, dtype=bool)
    on_weight = on_rows = None
    offset = 0
    for matrix in dm.group_matrices:
        width = matrix.shape[1]
        columns = np.arange(offset, offset + width)
        offset += width
        take = candidates[columns]
        if not np.any(take):
            continue
        evaluated[columns] = True
        if isinstance(matrix, CategoricalGroupMatrix):
            if on_weight is None:
                on_weight = dm.rmatvec(weights)
                on_rows = dm.rmatvec(positive.astype(np.float64))
            assert on_rows is not None
            level_weight, level_rows = on_weight[columns], on_rows[columns]
            share = level_weight / total
            curvature[columns] = (1.0 - share) ** 2 * level_weight + share**2 * (
                total - level_weight
            )
            mass[columns] = (1.0 - share) ** 2 * level_rows + share**2 * (row_count - level_rows)
        elif isinstance(matrix, DenseGroupMatrix):
            values = matrix.M
            reference = np.array(values[first], dtype=np.float64)
            shift = np.zeros(width)
            for lo in range(0, dm.n, _CHUNK):
                hi = min(lo + _CHUNK, dm.n)
                shift += weights[lo:hi] @ (values[lo:hi] - reference)
            centre = reference + shift / total
            for lo in range(0, dm.n, _CHUNK):
                hi = min(lo + _CHUNK, dm.n)
                centred = values[lo:hi] - centre
                if zero_rows is not None:
                    centred[zero_rows[lo:hi]] = 0.0  # a zero-weight row adds exactly 0 (#369)
                squares = centred**2
                curvature[columns] += weights[lo:hi] @ squares
                mass[columns] += positive[lo:hi].astype(np.float64) @ squares
        elif isinstance(matrix, SupportCompressedSSPGroupMatrix):
            # Accumulate each distinct row once using total weight and row count.
            table, sums = matrix.distinct_rows(positive, weights, positive)
            centre = table[0] + sums[0] @ (table - table[0]) / total
            curvature[columns], mass[columns] = sums @ (table - centre) ** 2
        else:
            for column in columns[take]:
                unit = np.zeros(dm.p)
                unit[column] = 1.0
                values = dm.matvec(unit)
                reference = float(values[first])
                centre = reference + float(weights @ (values - reference)) / total
                centred = values - centre
                if zero_rows is not None:
                    centred[zero_rows] = 0.0
                squares = centred**2
                curvature[column] = float(weights @ squares)
                mass[column] = float(np.sum(squares[positive]))
    weak = evaluated & candidates & (mass > 0.0) & (curvature <= bar * mass)
    return np.flatnonzero(weak).astype(np.intp)


def separated_directions(
    dm: DesignMatrix,
    y: NDArray,
    sample_weight: NDArray,
    penalized: NDArray,
    generator_columns: NDArray,
    weak: NDArray | Sequence[int] = (),
    boundaries: Sequence[str] = ("zero", "one"),
) -> tuple[NDArray, tuple]:
    """``(pivots, sets)``: a fit's separated unpenalized directions.

    **The class.** A set of rows the one-hot blocks move on their own
    (``mode_score.row_sets``) whose positive-weight responses are all 0, or
    all 1, along a direction no penalty touches has no interior maximum: the
    supremum is at ``eta -> -infinity`` (or the mean-space boundary), where
    the rows' log-likelihood and curvature are both 0. Where a fit stops along
    that drift would move ``log|H|``, so a binomial/log fit leaves these
    directions out of the Laplace approximation, as the weakly identified
    slopes are, and a fit with no mean-space wall holds them
    (``model.reml_level_hold.REMLLevelHold``). Decided once
    per fit from the design, responses, prior weights and penalty coverage. A
    penalized set has a finite maximum and is not in the class.

    **Pivots.** Each direction is reduced by those already taken (Gaussian
    elimination) and stands for the coordinate where it is largest among the
    unpenalized columns outside a random-effect block that hold a
    positive-weight row (pinning an empty column holds nothing); entries
    within ``sqrt(eps)`` of the largest tie, and the first such column is
    taken. That band is far above an SVD-solved direction's rounding (``u``
    times its conditioning) and far below the gap between distinct entries of
    these small-denominator rational directions, so no rounding picks the
    pivot. A level's direction is its own column; a block's reference
    direction, ``-1_B`` once the intercept is profiled, stands for one of the
    block's other columns. The change of basis is unimodular, so the leftover
    determinant differs by a constant no smoothing parameter moves. ``weak`` slopes come first, so no
    pivot is a weak column. ``pivots`` are in discovery order and ``sets``
    match them, each a tuple of ``(block's first column, level code or None
    for its reference)`` (``separated_set_labels``).

    ``boundaries`` (``diagnostics.separation.response_boundaries``) names the
    response values a set may sit at: ``"zero"``, all 0, and ``"one"``, all 1.
    Every set is a union of the one-hot blocks' joint cells, so one pass over the
    rows sums each cell, and a design with no cell at a boundary has none.
    """
    from superglm.solvers.mode_score import _joint_cells, one_hot_blocks, row_sets

    width = dm.p
    response = np.asarray(y, dtype=np.float64)
    positive = np.asarray(sample_weight, dtype=np.float64) > 0.0
    covered = np.asarray(penalized, dtype=bool)
    allowed = ~covered
    allowed[np.asarray(generator_columns, dtype=np.intp)] = False
    seeded = np.zeros(width, dtype=bool)
    seeded[np.asarray(weak, dtype=np.intp)] = True
    allowed &= ~seeded
    rising = (positive & (response > 0.0)).astype(np.float64)
    falling = (positive & (response < 1.0)).astype(np.float64)
    carried = positive.astype(np.float64)
    none = (np.zeros(0, dtype=np.intp), ())
    blocks = one_hot_blocks(dm)
    if not blocks:
        return none
    joint, row_cell = _joint_cells(blocks)
    sums = [
        np.bincount(row_cell, weights=values, minlength=len(joint))
        for values in (carried, rising, falling)
    ]
    if not np.any((sums[0] > 0.0) & _on_boundary(sums[1], sums[2], boundaries)):
        return none
    candidates: list[tuple[NDArray, tuple]] = []
    for column, (start, matrix) in enumerate(blocks):
        levels = matrix.n_levels
        count, up, down = (
            np.bincount(joint[:, column], weights=total, minlength=levels + 1) for total in sums
        )
        allowed[start : start + levels] &= count[:levels] > 0.0
        separated = (count > 0.0) & _on_boundary(up, down, boundaries)
        for level in np.flatnonzero(separated).tolist():
            if level < levels:
                if covered[start + level]:
                    continue
                direction = np.zeros(width)
                direction[start + level] = 1.0
            else:
                if np.any(covered[start : start + levels]):
                    continue
                direction = np.zeros(width)
                direction[start : start + levels] = -1.0
            candidates.append((direction, ((start, level if level < levels else None),)))
    sets = row_sets(dm)
    if sets.row_cell is not None:
        held = sets.cell_directions
        # the same joint cells, numbered alike (``mode_score._joint_cells``)
        membership = sets.cell_sets.T.tocsr()
        count, up, down = (np.asarray(membership @ total).ravel() for total in sums)
        separated = (count > 0.0) & _on_boundary(up, down, boundaries) & ~sets.bounded
        for index in np.flatnonzero(separated).tolist():
            direction = held[[index]].toarray().ravel()
            if np.any(covered & (direction != 0.0)):
                continue
            described = tuple(
                (start, code if code < matrix.n_levels else None)
                for (start, matrix), code in zip(
                    sets.blocks, sets.cell_codes[index].tolist(), strict=True
                )
                if code >= 0
            )
            candidates.append((direction, described))
    pivots: list[int] = []
    taken: list[NDArray] = []
    named: list[tuple] = []
    for direction, described in candidates:
        reduced = direction.copy()
        reduced[seeded] = 0.0  # the weak slopes' unit directions, taken first
        for pivot, basis in zip(pivots, taken, strict=True):
            if reduced[pivot] != 0.0:
                reduced = reduced - (reduced[pivot] / basis[pivot]) * basis
        size = float(np.max(np.abs(direction)))
        magnitude = np.where(allowed, np.abs(reduced), 0.0)
        largest = float(np.max(magnitude))
        if largest <= width * _UNIT_ROUNDOFF * size:
            continue
        pivots.append(int(np.argmax(magnitude >= (1.0 - SQRT_EPS) * largest)))
        taken.append(reduced)
        named.append(described)
    return np.asarray(pivots, dtype=np.intp), tuple(named)


def _on_boundary(up: NDArray, down: NDArray, boundaries: Sequence[str]) -> NDArray:
    """Where no row rises above 0 (``"zero"``) or none falls below 1 (``"one"``)."""
    return (("zero" in boundaries) & (up == 0.0)) | (("one" in boundaries) & (down == 0.0))


def separated_set_labels(
    groups: Sequence, sets: Sequence[tuple], specs: Mapping[str, Any] | None = None
) -> tuple[str, ...]:
    """Each block a separated set names, joined by `` x ``: its column or its reference.

    A column is named as ``coefficient_labels`` names it; a reference is the term's base
    level where ``specs`` gives one, ``group[reference]`` otherwise.
    """
    labels = []
    for described in sets:
        parts = []
        for start, level in described:
            group = next((g for g in groups if g.start == int(start)), None)
            if group is None:
                parts.append(f"coef[{int(start)}][{'reference' if level is None else int(level)}]")
                continue
            spec = (specs or {}).get(group.feature_name)
            if isinstance(level, str):  # Numeric value label or missing-row marker.
                parts.append(f"{group.feature_name}[{level}]")
            elif level is not None:
                parts.append(_column_label(spec, group, int(level)))
            else:
                base = getattr(spec, "_base_level", None)
                parts.append(f"{group.name}[{'reference' if base in (None, '') else base}]")
        labels.append(" x ".join(parts))
    return tuple(labels)


def dense_hessian(cache: dict | None) -> tuple | None:
    """``(H_c, sum w[, g])`` a dense PIRLS left in its ``cache_out``; ``None`` without one.

    ``H_c`` is the centred slope Hessian the fit's slope decomposition was
    taken of: the dense identified part restricts exactly that matrix.  ``g``
    is its formation bound (``reml.discrete._profiled_formation_error``),
    from the data Gram, means and row count the same cache holds, so the
    restriction is refused only where ``H_c``'s own rounding cannot explain
    a negative eigenvalue.
    """
    if not cache or "centered_hessian" not in cache:
        return None
    hessian = cache["centered_hessian"]
    sum_w = float(cache["sum_W"])
    if "n_rows" not in cache or "centered_XtWX" not in cache:
        return hessian, sum_w
    from superglm.reml.discrete import _profiled_formation_error

    data_gram = cache["centered_XtWX"]
    bound = _profiled_formation_error(
        data_gram, hessian - data_gram, cache["mean_x"], sum_w, cache["n_rows"]
    )
    return hessian, sum_w, bound


def structural_generators(dm: DesignMatrix) -> NDArray:
    """``(p, k)``: the indicator of each ``RandomEffectGroupMatrix`` block's columns.

    Each block is complete (``random_effect_columns``), so its columns sum to the
    intercept's and the indicator is a null vector of the centred design whatever the
    data: a structural generator a structured border deflates before its rank decision.
    """
    blocks, offset = [], 0
    for matrix in dm.group_matrices:
        width = matrix.shape[1]
        if isinstance(matrix, RandomEffectGroupMatrix):
            block = np.zeros(dm.p)
            block[offset : offset + width] = 1.0
            blocks.append(block)
        offset += width
    return np.column_stack(blocks) if blocks else np.zeros((dm.p, 0))


def nested_leaf_rows(dm: DesignMatrix) -> int:
    """Return the largest level's row count for the widest ``RandomEffect`` term, or zero.

    The leaf is the ``RandomEffect`` term with the most levels
    (``structured_candidates``).  ``dense_near_cut_slopes`` puts this count into
    the rounding bound that a compact fit of the same model uses.  Beside a
    ``FactorSmooth`` term the compact solver may eliminate that term instead,
    which has no such leaf; the count then only widens the bound.
    """
    effects = [
        matrix for matrix in dm.group_matrices if isinstance(matrix, RandomEffectGroupMatrix)
    ]
    if not effects:
        return 0
    leaf = max(effects, key=lambda matrix: matrix.shape[1])
    return int(np.max(np.bincount(leaf.codes, minlength=leaf.n_levels)))


def dense_near_cut_slopes(
    dense: tuple,
    inverse: NDArray,
    hessian_rank: int,
    n_rows: int,
    largest_leaf: int,
    generators: NDArray,
    identified: IdentifiedLaplace,
) -> tuple[int, ...]:
    """The slopes named by the kept directions of a dense fit's Hessian near a structured cut.

    A structured border deflates the ``generators`` exactly and decides the rest of a
    direction against its row pass's rounding, ``gamma = gamma_weight + gamma_scatter``
    (``moments.leaf_rounding`` of ``n_rows`` and ``largest_leaf``) on each column's scatter
    (per column for Fisher rows): along a unit Jacobi-scaled direction whose part off the
    generators is ``w`` it moves the curvature by at most ``gamma ||w||_1^2``, which the
    border's cut ``tau`` bounds over every direction. The kept directions within
    ``certification_band`` of it, which a structured fit may drop, name together each
    coefficient they carry half the variance of, else the largest share (``named_by_share``):
    the proportions of competing near-dependencies combine (Belsley, Kuh & Welsch 1980,
    ch. 3), the share of their eigenspace whatever its basis.

    ``dense`` is ``dense_hessian`` of the fit, ``H_c`` first; ``inverse`` and ``hessian_rank``
    are the fit's. The ``identified`` part's excluded slopes are exact nulls, as on a
    structured border, so the kept directions are those of ``H_c[I, I]`` with its rank and
    inverse decided on that matrix itself (``IdentifiedLaplace``): excluded columns aliased
    among themselves carry null directions ``H_c[I, I]`` does not have, so the full matrix's
    nullity does not carry over. ``1 / tr(D inverse D)`` bounds the smallest kept scaled
    curvature from below: a fit it clears is read no further, else by one symmetric
    eigendecomposition, kept nowhere.
    """
    from superglm.solvers._structured.border import named_by_share
    from superglm.solvers._structured.moments import leaf_rounding
    from superglm.solvers.rank import SHARED_RANK_POLICY

    hessian = dense[0]
    # an int rank stays an int: ``rank`` returns ``None`` only for a ``None`` rank
    slope_rank = cast(int, identified.rank(hessian_rank, inverse, dense)) - 1
    inverse = identified.inverse(inverse, dense)
    diagonal = np.diag(hessian)
    active = np.setdiff1d(np.flatnonzero(diagonal > 0.0), identified.excluded)
    kept = min(slope_rank, len(active))
    if kept <= 0:
        return ()
    band = SHARED_RANK_POLICY.certification_band * sum(leaf_rounding(n_rows, largest_leaf))
    trace = float(np.sum(np.diag(inverse)[active] * diagonal[active]))
    if trace * band * len(active) < 1.0:
        return ()
    scale = np.sqrt(diagonal[active])
    scaled = hessian[np.ix_(active, active)] / scale[:, None] / scale[None, :]
    values, vectors = np.linalg.eigh(0.5 * (scaled + scaled.T))
    values, vectors = values[-kept:], vectors[:, -kept:]
    structural = scale[:, None] * generators[active]
    structural = np.linalg.qr(structural[:, np.any(structural, axis=0)])[0]
    off = vectors - structural @ (structural.T @ vectors)
    near = np.flatnonzero(values <= band * np.sum(np.abs(off), axis=0) ** 2)
    if not len(near):
        return ()
    # a kept curvature is positive; one below the eigensolver's resolution reads as its floor
    contribution = vectors**2 / np.maximum(values, _UNIT_ROUNDOFF * values[-1])
    total = np.sum(contribution, axis=1)
    carried = np.sum(contribution[:, near], axis=1)
    share = np.divide(carried, total, out=np.zeros_like(total), where=total > 0.0)
    (named,) = named_by_share((share,), (share,))
    return tuple(int(active[j]) for j in np.flatnonzero(named))


@dataclasses.dataclass(frozen=True)
class _IdentifiedPart:
    """One input's identified part: its inverse (``None`` when not asked), ``log|H_II|`` and rank."""

    inverse: Any
    log_det: float
    rank: int


class IdentifiedLaplace:
    """The identified part of one fit's Laplace approximation (module docstring).

    ``excluded`` holds the slope indices ``W`` left out: the weakly identified
    slopes (``weak``) and, for binomial/log, the pivots of its separated
    directions (``separated_directions``). The identified part comes from one
    factorization of ``H_II``: a structured factor is rebuilt by its own
    engine without the ``W`` border columns, and a dense system's centred
    Hessian is restricted to ``I`` and decomposed by
    ``solvers.rank.decompose_gram``, ``log|H_II| = log(sum w) + log
    pdet(H_c[I, I])``. Jacobi's complementary-minor identity needs an
    invertible ``H``, so it is not used; a dense input therefore passes
    ``dense=(H_c, sum_w)``, optionally with its formation bound
    (``_dense_part``).

    ``unsupported`` counts inputs this cannot restrict (an excluded slope
    outside a structured border, or on a random-effect block); those keep the
    full ``H``, inverse, determinant and rank, and the count is published.

    Cache: the last input's part is memoised (owner: this object, one fit;
    invalidation: the identity of the immutable input factor or Hessian). A
    structured refusal raises ``StructuredSolverError``.
    """

    def __init__(
        self,
        excluded: NDArray | Sequence[int] = (),
        *,
        generator_columns: NDArray | Sequence[int] = (),
        weak: NDArray | Sequence[int] | None = None,
        separated_pivots: NDArray | Sequence[int] = (),
        separated_sets: tuple = (),
    ):
        self.excluded = np.asarray(excluded, dtype=np.intp)
        self.weak = self.excluded if weak is None else np.asarray(weak, dtype=np.intp)
        self.separated_pivots = np.asarray(separated_pivots, dtype=np.intp)
        self.separated_sets = tuple(separated_sets)
        self.generator_columns = np.asarray(generator_columns, dtype=np.intp)
        self.unsupported = 0
        self._memo: tuple | None = None

    @classmethod
    def for_design(
        cls,
        dm: DesignMatrix,
        sample_weight: NDArray,
        penalties: Sequence | None,
        *,
        y: NDArray | None = None,
        distribution: Any = None,
        link: Any = None,
    ) -> IdentifiedLaplace:
        """The fit's identified part: ``laplace_excluded_coefficients``, the separated directions' pivots and the generator columns."""
        weak = laplace_excluded_coefficients(dm, sample_weight, penalties)
        pivots: NDArray = np.zeros(0, dtype=np.intp)
        separated: tuple = ()
        if y is not None and pair_of(distribution, link).mean_space_violation is not None:
            pivots, separated = separated_directions(
                dm,
                y,
                sample_weight,
                penalized_columns(dm.p, penalties),
                random_effect_columns(dm),
                weak,
            )
        if not pivots.size:
            if not weak.size:  # nothing to restrict: no generator test either
                return cls(weak)
            return cls(weak, generator_columns=random_effect_columns(dm))
        return cls(
            np.union1d(weak, pivots).astype(np.intp),
            generator_columns=random_effect_columns(dm),
            weak=weak,
            separated_pivots=pivots,
            separated_sets=separated,
        )

    def __bool__(self) -> bool:
        return bool(self.excluded.size)

    @property
    def disclosed(self) -> tuple[int, ...]:
        """The left-out coordinates in disclosure order: the weak slopes, then each separated set's pivot.

        Pairs one to one with ``coefficient_labels`` of the weak slopes
        followed by ``separated_set_labels`` of ``separated_sets``.
        """
        return tuple(int(index) for index in self.weak) + tuple(
            int(index) for index in self.separated_pivots
        )

    def _part(self, inverse, dense) -> _IdentifiedPart | None:
        hessian = None if dense is None else dense[0]
        memo = self._memo
        if memo is not None and memo[0] is inverse and memo[1] is hessian:
            return memo[2]
        part = self._restrict(inverse, dense)
        self._memo = (inverse, hessian, part)
        return part

    def _restrict(self, inverse, dense) -> _IdentifiedPart | None:
        from superglm.solvers._structured.balance_tree import ProfiledSumToZeroTreeFactor
        from superglm.solvers._structured.block_leaves import ProfiledFactorSmoothLeafFactor
        from superglm.solvers._structured.nested import ProfiledNestedSchurFactor
        from superglm.solvers.hessian_factor import DenseHessianFactor

        if isinstance(
            inverse,
            ProfiledNestedSchurFactor
            | ProfiledFactorSmoothLeafFactor
            | ProfiledSumToZeroTreeFactor,
        ):
            return self._structured_part(inverse)
        if inverse is None or isinstance(inverse, np.ndarray | DenseHessianFactor):
            if dense is None:
                raise RuntimeError(
                    "The identified part of a dense system needs its centred Hessian."
                )
            part = self._dense_part(*dense, with_inverse=inverse is not None)
            if isinstance(inverse, DenseHessianFactor):
                part = dataclasses.replace(
                    part, inverse=DenseHessianFactor(inverse=part.inverse, log_det=part.log_det)
                )
            return part
        self.unsupported += 1
        return None

    def _dense_part(
        self, hessian, sum_w: float, formation_error=None, *, with_inverse: bool
    ) -> _IdentifiedPart:
        """``H_c[I, I]`` decomposed by the shared rule; ``W`` rows and columns of the inverse zero.

        ``formation_error``, a dense input's optional third entry, bounds how
        far forming ``H_c`` moved it, ``|dH_ij| <= sqrt(g_i g_j)``
        (``decompose_gram``).  A principal block inherits that bound on its
        kept indices, so ``H_c[I, I]`` is refused only where ``H_c`` itself
        would be (``reml.discrete._profiled_formation_error``).
        """
        from superglm.solvers.rank import decompose_gram

        matrix = np.asarray(hessian, dtype=np.float64)
        kept = np.ones(matrix.shape[0], dtype=bool)
        kept[self.excluded] = False
        block = matrix[np.ix_(kept, kept)]
        decomposition = decompose_gram(
            0.5 * (block + block.T),
            formation_error=(
                None if formation_error is None else np.asarray(formation_error)[kept]
            ),
        )
        inverse = None
        if with_inverse:
            inverse = np.zeros_like(matrix)
            inverse[np.ix_(kept, kept)] = decomposition.pseudo_inverse()
        return _IdentifiedPart(
            inverse=inverse,
            log_det=float(np.log(sum_w) + decomposition.log_pdet),
            rank=1 + int(decomposition.rank),
        )

    def _structured_part(self, inverse) -> _IdentifiedPart | None:
        """The structured factor rebuilt by its own engine with ``W`` left out of its border."""
        from superglm.solvers._structured.balance_tree import (
            ProfiledSumToZeroTreeFactor,
            SumToZeroTreeFactor,
        )
        from superglm.solvers._structured.block_leaves import (
            FactorSmoothLeafFactor,
            ProfiledFactorSmoothLeafFactor,
        )
        from superglm.solvers._structured.nested import (
            NestedSchurFactor,
            ProfiledNestedSchurFactor,
        )
        from superglm.solvers.irls_direct import _structured_solver_errors

        augmented = inverse.augmented_factor
        positions = self.excluded + 1
        if not np.all(np.isin(positions, augmented.small_indices)) or np.any(
            np.isin(self.excluded, self.generator_columns)
        ):
            self.unsupported += 1
            return None
        excluded = tuple(int(index) for index in positions)
        with _structured_solver_errors():
            if isinstance(inverse, ProfiledNestedSchurFactor):
                rebuilt = NestedSchurFactor(
                    augmented.operator,
                    chain_group_names=augmented.chain_group_names,
                    chain_group_indices=augmented.chain_group_indices,
                    intercept=True,
                    max_structured_inverse_block=augmented.max_structured_inverse_block,
                    excluded=excluded,
                )
                profiled = ProfiledNestedSchurFactor(
                    augmented_factor=rebuilt,
                    sum_w=inverse.sum_w,
                    xtw=inverse.xtw,
                    data_operator=inverse.data_operator,
                )
            elif isinstance(inverse, ProfiledFactorSmoothLeafFactor):
                rebuilt = FactorSmoothLeafFactor(
                    augmented.system,
                    augmented.penalized,
                    max_structured_inverse_block=augmented.max_structured_inverse_block,
                    excluded=excluded,
                )
                profiled = ProfiledFactorSmoothLeafFactor(
                    augmented_factor=rebuilt, sum_w=inverse.sum_w, xtw=inverse.xtw
                )
            else:
                assert isinstance(inverse, ProfiledSumToZeroTreeFactor)
                rebuilt = SumToZeroTreeFactor(
                    augmented.system,
                    augmented.penalized,
                    max_structured_inverse_block=augmented.max_structured_inverse_block,
                    excluded=excluded,
                )
                profiled = ProfiledSumToZeroTreeFactor(
                    augmented_factor=rebuilt, sum_w=inverse.sum_w, xtw=inverse.xtw
                )
            log_det = float(rebuilt.logdet())
        return _IdentifiedPart(inverse=profiled, log_det=log_det, rank=int(rebuilt.rank))

    def inverse(self, inverse, dense: tuple | None = None):
        """The identified inverse ``[H_II^+, 0; 0, 0]`` in the same representation."""
        if not self or inverse is None:
            return inverse
        part = self._part(inverse, dense)
        return inverse if part is None else part.inverse

    def log_det(self, inverse, log_det: float | None, dense: tuple | None = None) -> float | None:
        """``log|H_II|`` (a pseudo-determinant where ``H_II`` is singular) of the same factorization."""
        if not self or log_det is None or (inverse is None and dense is None):
            return log_det
        part = self._part(inverse, dense)
        return log_det if part is None else part.log_det

    def rank(self, rank: int | None, inverse, dense: tuple | None = None) -> int | None:
        """The coefficient rank of the identified part, from the same factorization."""
        if not self or rank is None or (inverse is None and dense is None):
            return rank
        part = self._part(inverse, dense)
        return rank if part is None else part.rank

    def geometry(self, geometry):
        """An observed REML geometry with its inverse, determinant and rank restricted."""
        if not self or geometry is None:
            return geometry
        inverse = geometry.hessian_inverse
        hessian = geometry.centered_hessian
        dense = (hessian, float(geometry.sum_w)) if isinstance(hessian, np.ndarray) else None
        if inverse is None and dense is None:
            return geometry
        part = self._part(inverse, dense)
        if part is None:
            return geometry
        return dataclasses.replace(
            geometry,
            hessian_inverse=part.inverse if inverse is not None else None,
            log_det_H=part.log_det,
            hessian_rank=part.rank,
        )


def penalty_diagonal(width: int, lambdas: dict[str, float], penalties: Sequence | None) -> NDArray:
    """``diag(S)`` ``(width,)`` from the penalty components, never forming ``S``.

    Identity blocks add ``lambda``; dense blocks ``lambda diag(Omega)``;
    repeated blocks tile it; a sum-to-zero block is ``(C'C) kron Omega`` with
    ``C = [I; -1]``, whose diagonal is ``2 diag(Omega)`` per level.
    """
    diagonal = np.zeros(width)
    for component in penalties or ():
        lam = float(lambdas.get(component.name, 0.0))
        if lam == 0.0:
            continue
        block = component.group_sl
        size = len(range(*block.indices(width)))
        if component.penalty_kind == "identity":
            diagonal[block] += lam
            continue
        local = np.diag(np.asarray(component.omega_ssp, dtype=np.float64))
        if component.penalty_kind == "repeated":
            local = np.tile(local, int(component.repeat_count))
        elif component.penalty_kind == "sum_to_zero":
            local = 2.0 * np.tile(local, int(component.repeat_count) - 1)
        if local.shape != (size,):
            raise ValueError(f"Penalty component {component.name!r} does not match its block.")
        diagonal[block] += lam * local
    return diagonal


def final_mode_weak_slopes(
    *,
    dm: DesignMatrix,
    distribution,
    link,
    sample_weight: NDArray,
    offset_arr: NDArray,
    result,
    lambdas: dict[str, float],
    penalties: Sequence | None,
) -> NDArray:
    """The §3.9 weak test at a fit's final mode, from its Fisher rows (``mode_score.weakly_identified_mask``)."""
    from superglm._family_link import working_mean
    from superglm.solvers.clip_rows import likelihood_information, on_likelihood_rows
    from superglm.solvers.irls_state import working_eta
    from superglm.solvers.mode_score import linear_predictor, weakly_identified_mask
    from superglm.solvers.working_rows import fisher_working_weights

    weights = np.asarray(sample_weight, dtype=np.float64)
    eta_unclipped = linear_predictor(dm, result, offset_arr)
    eta = working_eta(distribution, link, eta_unclipped, weights)
    mu = working_mean(distribution, link, eta)
    fisher = fisher_working_weights(
        distribution=distribution, link=link, mu=mu, eta=eta, sample_weight=weights
    )
    if on_likelihood_rows(result):
        # the rows the fit converged on where the working clip holds one
        fisher = likelihood_information(distribution, link, eta_unclipped, eta, mu, weights, fisher)
    fisher = np.where(np.isfinite(fisher), np.maximum(fisher, 0.0), 0.0)
    total = float(np.sum(fisher))
    if not total > 0.0:
        return np.zeros(0, dtype=np.intp)
    mask = weakly_identified_mask(
        dm=dm,
        fisher_weights=fisher,
        positive_prior=weights > 0.0,
        mean_x=dm.rmatvec(fisher) / total,
        penalty_diagonal=penalty_diagonal(dm.p, lambdas, penalties),
        unpenalized=~penalized_columns(dm.p, penalties),
    )
    return np.flatnonzero(mask).astype(np.intp)


def _column_label(spec: Any, group, column: int) -> str:
    """Return the display label for ``column`` of ``group``: level, cell, or position.

    A ``Categorical`` column uses its non-base level, an unshrunk ``RandomEffect`` column
    uses its level, a ``CategoricalInteraction`` column uses its cell of non-base levels,
    and an ``OrderedCategorical`` special column uses its special level. Any other column,
    or a group whose width does not match its spec, is named by its position in the group.
    """
    from superglm.features.interaction import CategoricalInteraction
    from superglm.features.missing import BLOCK, LEVEL
    from superglm.features.random_effect import is_free_factor

    if group.subgroup_type == BLOCK:
        return f"{group.feature_name}[{LEVEL}]"
    if is_free_factor(spec) and group.size == len(spec._non_base):
        return f"{group.name}[{spec._non_base[column]}]"
    if isinstance(spec, CategoricalInteraction) and group.size == len(spec._pairs):
        first, second = spec._pairs[column]
        return f"{group.name}[{first}×{second}]"
    if spec is not None and group.subgroup_type == "special":
        level = spec._fitted_specials[column]
        return f"{group.feature_name}[{level}]"
    return f"{group.name}[{column}]"


def coefficient_labels(
    groups: Sequence, indices: Sequence[int], specs: Mapping[str, Any] | None = None
) -> tuple[str, ...]:
    """The names of slope indices: ``term[level]``, ``term[level1×level2]`` or ``group[column]``.

    ``specs`` (every term by name) names a level or crossed cell by its labels;
    without it, or for any other column, the column's position within its group.
    """
    labels = []
    for index in indices:
        group = next((g for g in groups if g.start <= int(index) < g.end), None)
        if group is None:
            labels.append(f"coef[{int(index)}]")
            continue
        spec = (specs or {}).get(group.feature_name)
        labels.append(_column_label(spec, group, int(index) - group.start))
    return tuple(labels)
