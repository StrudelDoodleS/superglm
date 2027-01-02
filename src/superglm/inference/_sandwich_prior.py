"""Penalty contributions to robust (sandwich) covariances by row and by cluster.

``Bread`` holds the centred inverse solves shared by both paths; ``penalty_matrix``
and ``add_penalties`` add the smoothing-penalty and ridge contribution for covariances
by row and models without random effects or factor smooths; ``LevelShares`` records
each cluster's share of every level's Fisher working information and formats the
cluster-concentration note; ``covariance_beside_groups`` evaluates the clustered
rule whenever the model includes a ``RandomEffect`` or ``FactorSmooth``.

Method: by row, the meat is ``sum g g' + sum l_c S_c``, pairing observation scores
with each penalty component's prior variance dispersion ``l_c`` (Scheipl 2026,
arXiv:2610.04677, sec. 2.3). By cluster beside random effects or factor smooths,
with expected information ``F = X' W X``, cluster blocks ``F_j``, cluster scores
``u_j``, fitted coefficients ``b``, model covariance ``V``, noise dispersion ``phi``,
noise-scaled penalties ``T = sum (phi / l_c) S_c``, ``W = (F + T)^-1``, one-step
update ``d = W (sum u_j - T b)`` and ``b* = b + d``, each cluster takes its
information share ``q_jl`` of each level's pull (``T_j = sum_l q_jl T_l``),
``s_j = u_j - F_j d - T_j b*`` and ``A_j = F_j + T_j``:

    W [sum s_j s_j' + phi (sum A_j W A_j' + T - sum T_j T^+ T_j)] W + V - phi W.

In a linear model this has expectation ``V`` at any dispersions and cluster shares,
reduces to ``V`` when all rows sit in one cluster, and is positive semi-definite
term by term (including ``V - phi W``, the variance of ``b - b*``). This clustered
share rule is this library's own.
"""

from __future__ import annotations

from typing import Any, NamedTuple

import numpy as np
import scipy.sparse as sp
from numpy.typing import NDArray

from superglm._group_matrix._group_matrix_core import (
    ONE_HOT_CODE_TYPES,
    FactorSmoothGroupMatrix,
    RandomEffectGroupMatrix,
)
from superglm._weight_units import covariance_exponent, solver_dispersion
from superglm.features.missing import averaged_codes
from superglm.group_matrix import DesignMatrix
from superglm.inference.covariance import _active_penalty_components
from superglm.model.fit_state import fitted_penalty
from superglm.model.separated_levels import separated_coefficients
from superglm.penalties.base import penalty_targets_group

GROUPED = (RandomEffectGroupMatrix, FactorSmoothGroupMatrix)

#: Right-hand sides solved per batch; structured factors solve small blocks faster than full width.
_COLUMNS = 64


def _parts(width: int):
    return (slice(start, start + _COLUMNS) for start in range(0, width, _COLUMNS))


def dispersions(model: Any) -> tuple[float, dict[str, float]]:
    """Return the row-noise dispersion and each penalty component's variance dispersion in solver units."""
    from superglm.model.reml_finalize import variance_component_scale

    def unit(scale: Any) -> float:
        return float(np.ldexp(solver_dispersion(scale), covariance_exponent(scale)))

    components = getattr(model, "_reml_penalties", None) or ()
    own = {part.name: unit(variance_component_scale(model, part)) for part in components}
    return unit(model._solver_pirls_result()), own


class Bread(NamedTuple):
    """Centred fit inverse with the intercept first."""

    slopes: Any
    #: Sum of working weights across positive-weight rows.
    total: float
    #: Column-centring shift mapping centred slopes to the public intercept (``b_0 + shift' slopes``).
    shift: NDArray

    def solve(self, scores: NDArray) -> NDArray:
        """Return centred solutions for column-stacked right-hand sides ``scores``."""
        return np.vstack((scores[:1] / self.total, self.slopes.solve(scores[1:])))

    def public(self, scores: NDArray) -> NDArray:
        solved = self.solve(scores)
        solved[0] += self.shift @ solved[1:]
        return solved

    def add_both_sides(self, total: NDArray, middle: Any, known: float = 0.0) -> None:
        """Add ``B middle B - known B`` to public covariance ``total`` in place for symmetric ``middle``."""
        half = np.empty(total.shape)
        for part in _parts(len(half)):
            columns = middle[:, part]
            half[part] = self.public(columns.toarray() if sp.issparse(columns) else columns).T
        half[np.diag_indices_from(half)] -= known
        half[1:, 0] -= known * self.shift
        for part in _parts(len(half)):
            total[:, part] += self.public(half[:, part])


class _Inverse(NamedTuple):
    values: NDArray

    def solve(self, rhs: NDArray) -> NDArray:
        return self.values @ rhs


def _blocks(
    model: Any, design: Any, groups: list, lambdas: Any, ridge: float = 0.0
) -> list[NDArray]:
    """Return per-group penalty blocks at ``lambdas`` and ``ridge``, sized to one level for grouped terms."""
    blocks, names = {}, {}
    for group, matrix in zip(groups, design.group_matrices, strict=True):
        its = getattr(matrix, "block_size", 1) if isinstance(matrix, GROUPED) else group.size
        its = 1 if group.subgroup_type == "level" else its
        blocks[group.name], names[group.start] = np.zeros((its, its)), group.name
    components = getattr(model, "_reml_penalties", None)
    by_level = ("repeated", "sum_to_zero")
    for columns, weight, omega in _active_penalty_components(
        list(model._dm.group_matrices),
        model._groups,
        groups,
        lambdas,
        reml_penalties=components and [c for c in components if c.penalty_kind not in by_level],
    ):
        block = blocks[names[columns.start]]
        its = slice(len(block))  # Single-level slice of a ridge over curveless levels.
        block += weight * (np.eye(len(block)) if omega is None else omega[its, its])
    for part in components or ():
        if part.penalty_kind in by_level and part.group_name in blocks:
            blocks[part.group_name] += lambdas[part.name] * part.omega_ssp
    for group in model._groups if ridge > 0.0 else ():
        if group.name in blocks and penalty_targets_group(fitted_penalty(model), group):
            blocks[group.name] += ridge * np.eye(len(blocks[group.name]))
    return list(blocks.values())


def _levels(group: Any, matrix: Any, block: NDArray) -> sp.csr_matrix:
    """Map free level coordinates to all levels, including the negated sum level for ``sz``."""
    free = sp.identity(group.size // len(block))
    last = getattr(matrix, "factor_basis", "fs") == "sz"
    return sp.hstack([free, -np.ones((free.shape[0], 1))] if last else [free], format="csr")


def penalty_matrix(
    model: Any, design: Any, groups: list, lambdas: Any, ridge: float = 0.0
) -> sp.csr_matrix:
    """Return the active-coordinate penalty matrix at ``lambdas`` and ``ridge`` with a zero intercept block."""
    parts = [sp.csr_matrix((1, 1))]
    blocks = _blocks(model, design, groups, lambdas, ridge)
    for group, matrix, block in zip(groups, design.group_matrices, blocks, strict=True):
        levels = _levels(group, matrix, block)
        parts.append(sp.kron(levels @ levels.T, block))
    return sp.block_diag(parts, format="csr")


def add_penalties(
    covariance: NDArray,
    bread: Bread,
    model: Any,
    design: Any,
    groups: list,
    lambdas: Any,
    ridge: float,
) -> None:
    """Add the dispersion-weighted penalty contribution ``B (sum l_c S_c) B`` to ``covariance`` in place."""
    noise, own = dispersions(model)
    if isinstance(lambdas, dict):
        spread = {name: value * own.get(name, noise) for name, value in lambdas.items()}
    else:
        spread = lambdas * noise
    bread.add_both_sides(covariance, penalty_matrix(model, design, groups, spread, ridge * noise))


class LevelShares:
    """Per-cluster shares of expected working information for all rows and each term's levels.

    ``shares`` has shape ``(n_clusters, n_slots)``, with each positive-information
    column summing to 1 and empty columns summing to 0 (slot 0 covers all rows,
    followed by each term's levels). ``first`` maps each grouped term's and
    factor-by-spline curve's ``group.start`` to its first level column (groups
    absent from ``first`` use slot 0).
    """

    def __init__(self, model: Any, design: Any, groups: list, clusters: NDArray, weights: NDArray):
        kept = clusters >= 0
        shape = int(np.max(clusters)) + 1
        columns: list[sp.csr_matrix] = []

        def add(codes: NDArray, levels: int, weights: NDArray = weights) -> int:
            entries = (weights[kept], (clusters[kept], codes[kept]))
            columns.append(sp.csr_matrix(entries, shape=(shape, levels)))
            return sum(column.shape[1] for column in columns[:-1])

        add(np.zeros(len(clusters), dtype=np.intp), 1)
        # Columns of separated levels, whose standard errors are already blank.
        blank: list[int] = []
        separated = separated_coefficients(groups, model._specs, model._interaction_specs)
        self.first: dict[int, int] = {}
        #: Entries ``(feature_name, first_column, n_levels, last_is_base)`` for cluster notes.
        self.terms: list[tuple[Any, int, int, bool]] = []
        by_factor: dict[Any, dict[Any, tuple[NDArray, list]]] = {}
        every = {**model._specs, **model._interaction_specs}
        shared: dict[Any, NDArray] = {}
        for group, matrix in zip(groups, design.group_matrices, strict=True):
            name = group.feature_name
            averaged = averaged_codes(matrix, every.get(name))
            if averaged is not None:  # Averaged blank rows belong to no level.
                n_levels = matrix.shape[1] + 1
                first = add(np.where(averaged < 0, n_levels, averaged), n_levels + 1)
                shared[name] = averaged < 0
                based = name in model._specs  # Interaction cells have no trailing base level.
                self.terms.append((name, first, n_levels - (not based), based))
            elif type(matrix) in ONE_HOT_CODE_TYPES or isinstance(matrix, FactorSmoothGroupMatrix):
                first = add(
                    matrix.codes, matrix.n_levels + 1, _on_curves(model, name, matrix, weights)
                )
                # The code past a factor's non-base levels is its base level; past an interaction's cells, no cell.
                based = name in model._specs and not isinstance(matrix, GROUPED)
                self.terms.append((name, first, matrix.n_levels + based, based))
                if isinstance(matrix, GROUPED):
                    self.first[group.start] = first
                elif separated is not None:
                    flags = np.append(separated[group.sl], separated[-1])
                    blank.extend(first + np.flatnonzero(flags))
            elif group.subgroup_type == "level":
                self.first[group.start] = first = add(matrix.bin_idx, group.size + 1)
                self.terms.append((name, first, group.size, False))
            elif getattr(matrix, "spline_cat_level", None) is not None:
                level = by_factor.setdefault(name, {})
                level.setdefault(matrix.spline_cat_level, (matrix.row_idx, []))[1].append(group)
        for name, levels in by_factor.items():
            codes = np.full(len(clusters), len(levels), dtype=np.intp)
            for level, (rows, _) in enumerate(levels.values()):
                codes[rows] = level
            codes[shared.get(every[name].cat_name, [])] = len(levels)
            first = add(codes, len(levels) + 1)
            self.terms.append((name, first, len(levels) + 1, True))
            for level, (_, curves) in enumerate(levels.values()):
                self.first |= {group.start: first + level for group in curves}

        self.shares = shares = sp.hstack(columns, format="csr")
        total = np.bincount(shares.indices, shares.data, shares.shape[1])[shares.indices]
        shares.data = np.divide(shares.data, total, out=np.zeros_like(total), where=total > 0.0)
        #: Sum of squared cluster shares per level (1 inside one cluster, 0.5 in two equal halves).
        self.inside = np.bincount(shares.indices, shares.data**2, shares.shape[1])
        self.inside[blank] = 0.0

    def note(self, beside_groups: bool) -> str | None:
        """Describe levels concentrated in one or two clusters, or return ``None`` if none are.

        A level is counted when its squared cluster shares sum above 0.5 (excluding
        an even two-cluster split).
        """
        count: dict[Any, NDArray] = {}
        base = False
        for name, first, levels, based in self.terms:
            inside = self.inside[first : first + levels]
            few = inside > 0.5001
            count[name] = count.get(name, 0) + np.array([np.sum(few), np.sum(inside > 0.0)])
            base = base or (based and bool(few[-1]))
        said = [
            f"{few} of the {met} levels of {name!r}" for name, (few, met) in count.items() if few
        ]
        if not said:
            return None
        if beside_groups:
            what = "most of their standard error is the model's own"
        else:
            its = ", and the intercept's," if base else ""
            what = f"their standard errors{its} are too small under these clusters"
        return f"Levels in one or two clusters ({', '.join(said)}): {what}."


def _on_curves(model: Any, name: Any, matrix: Any, weights: NDArray) -> NDArray:
    """Zero out weights on rows belonging to curveless ``sz`` levels.

    Their rows are zero in the curve basis and carry no information for the level code they share.
    """
    if not getattr(model._interaction_specs.get(name), "_curveless", ()):
        return weights
    basis = matrix.B if matrix.bin_idx is None else matrix.B_unique
    on = np.asarray(abs(basis).sum(axis=1)).ravel() > 0.0
    return np.where(on if matrix.bin_idx is None else on[matrix.bin_idx], weights, 0.0)


class _Rows:
    """Row evaluator in penalty-eigenbasis coordinates where ``T`` is diagonal (``pull``).

    Places the intercept and ordinary centred columns first (``m`` columns), followed
    by one penalty-aligned block per level of each random effect and factor smooth
    (including the last level of ``sz``). ``to_fit`` maps these coordinates back to
    centred fit coordinates and ``share`` indexes each column in ``LevelShares``.
    """

    def __init__(
        self, groups: list, design: Any, blocks: list[NDArray], levels: LevelShares, centre: NDArray
    ) -> None:
        entries: list[tuple[NDArray, NDArray, NDArray]] = [(np.zeros(1), np.zeros(1), np.ones(1))]
        pull, share, self.terms = [np.zeros(1)], [np.zeros(1, dtype=np.intp)], []
        thin, axis = [np.zeros(1)], [np.zeros(1, dtype=np.intp)]
        ordinary: list[tuple[Any, Any, NDArray]] = []
        grouped: list[tuple[Any, Any, NDArray]] = []
        for part in zip(groups, design.group_matrices, blocks, strict=True):
            (grouped if isinstance(part[1], GROUPED) else ordinary).append(part)
        width = 1
        for group, matrix, block in ordinary + grouped:
            values, axes = np.linalg.eigh(block)
            across = _levels(group, matrix, block)
            place = sp.coo_matrix(sp.kron(across, axes))
            entries.append((1 + group.start + place.row, width + place.col, place.data))
            n_levels, its = across.shape[1], len(values)
            pull.append(np.tile(np.maximum(values, 0.0), n_levels))
            first = levels.first.get(group.start, 0)
            share.append(np.repeat(first + np.arange(n_levels), its))
            axis.append(np.tile(width + np.arange(its), n_levels))
            thin.append(np.full(n_levels * its, (n_levels > across.shape[0]) / n_levels))
            if isinstance(matrix, GROUPED):
                at = 1 + np.arange(group.start, group.end)
                entries.append((at, np.zeros(group.size), -centre[group.sl]))
                self.terms.append((width, matrix, axes))
            width += place.shape[1]
        rows, columns, values = (np.concatenate(part) for part in zip(*entries, strict=True))
        self.to_fit = sp.csr_matrix((values, (rows, columns)), shape=(1 + design.p, width))
        self.pull, self.share = np.concatenate(pull), np.concatenate(share)
        #: For ``sz``, the ``1 / K`` penalty share shared across all ``K`` levels on one axis; 0 elsewhere.
        self.thin, self.axis = np.concatenate(thin), np.concatenate(axis)
        self.m = 1 + sum(group.size for group, _, _ in ordinary)
        self.ordinary = DesignMatrix([part[1] for part in ordinary], design.n, self.m - 1)
        at = np.concatenate([np.arange(g.start, g.end) for g, _, _ in ordinary] or [np.empty(0)])
        at = at.astype(np.intp)
        self.centre, self.axes = centre[at], self.to_fit[1 + at][:, 1 : self.m]

    def read(self, rows: NDArray, on: NDArray) -> tuple[NDArray, sp.csr_matrix]:
        """Evaluate ``rows`` on ordinary columns (dense) and requested level columns ``on`` (sparse).

        ``rows`` must consist of equal-length runs, one row of ``on`` per run.
        """
        ordinary = np.ones((len(rows), self.m))
        if self.m > 1:
            own = self.ordinary.row_subset(rows).toarray() - self.centre
            ordinary[:, 1:] = own @ self.axes
        columns, values = [], []
        for first, matrix, axes in self.terms:
            basis = np.ones((len(rows), 1))
            if isinstance(matrix, FactorSmoothGroupMatrix):
                raw = (
                    matrix.B[rows]
                    if matrix.bin_idx is None
                    else matrix.B_unique[matrix.bin_idx[rows]]
                )
                basis = np.asarray(raw @ (matrix.natural_map @ axes))
            its = basis.shape[1]
            columns.append(first + matrix.codes[rows, None] * its + np.arange(its))
            values.append(basis)
        run, width = np.repeat(np.arange(len(on)), len(rows) // len(on))[:, None], len(self.pull)
        held = (np.arange(len(on))[:, None] * width + on).ravel()
        place = np.searchsorted(held, run * width + np.hstack(columns)) - run * on.shape[1]
        starts = np.arange(len(rows) + 1) * place.shape[1]
        entries = (np.hstack(values).ravel(), place.ravel(), starts)
        return ordinary, sp.csr_matrix(entries, shape=(len(rows), on.shape[1]))


def _middle(
    rows: _Rows,
    levels: LevelShares,
    clusters: NDArray,
    scores: NDArray,
    weights: NDArray,
    fitted: NDArray,
    inverse: NDArray,
    noise: float,
    spare: int,
) -> NDArray:
    """Return the clustered-rule meat in ``_Rows`` coordinates given ``inverse = phi W``.

    ``scores`` and ``weights`` are one-step row scores and expected working weights;
    ``fitted`` is ``b*``. Accumulates ``N_j = F_j phi W (F_j / 2 + T_j) + s_j s_j' / 2``
    in one cluster-ordered pass (batching small clusters by shape and streaming large
    ones), then symmetrises ``N + N'`` and adds the closed-form ``T_j`` terms.
    """
    m, pull, width = rows.m, rows.pull, len(rows.pull)
    order = np.flatnonzero(clusters >= 0)
    order = order[np.argsort(clusters[order], kind="stable")]
    size = np.bincount(clusters[order])
    start = np.cumsum(size) - size
    # Columns in ``_Rows`` per ``LevelShares`` slot (0 for all-rows and spline-by-categorical slots).
    its = np.bincount(rows.share[m:], minlength=levels.shares.shape[1])
    named, at = np.unique(rows.share[m:], return_index=True)
    first = np.zeros_like(its)
    first[named] = m + at
    whole, back = np.unique(rows.share[:m], return_inverse=True)
    held = levels.shares
    touched = np.diff(np.append(0, np.cumsum(its[held.indices]))[held.indptr])

    def its_columns(some: NDArray) -> tuple[NDArray, NDArray]:
        """Return level column indices and cluster penalty diagonals ``T_j`` for equal-width clusters ``some``."""
        own = held[some]
        wide = its[own.indices]
        nth = np.arange(wide.sum()) - np.repeat(np.cumsum(wide) - wide, wide)
        on = (np.repeat(first[own.indices], wide) + nth).reshape(len(some), -1)
        shares = np.repeat(own.data, wide).reshape(len(some), -1)
        return on, np.hstack((own[:, whole].toarray()[:, back] * pull[:m], shares * pull[on]))

    total = np.zeros((width, width))
    flat = total.reshape(-1)
    used = m + touched
    # Estimated working bytes for evaluating one cluster via the batched row path.
    each = 8.0 * (5 * size * used + 2 * size**2 + 6 * m * touched + 7 * touched**2)
    # Choose the row path when its flop count beats the column-Gram path (2.5e6 offsets one turn of the Python loop) and fits inside ``spare``.
    few = (size * (size + used) * used <= (m + 10.0) * used**2 + 2.5e6) & (each <= spare)
    for s, v in np.unique(np.c_[size, touched][few], axis=0):
        its_kind = np.flatnonzero(few & (size == s) & (touched == v))
        at_once = int(spare // each[its_kind[0]])
        for some in np.split(its_kind, range(at_once, len(its_kind), at_once)):
            on, pulls = its_columns(some)
            at = (order[start[some][:, None] + np.arange(s)]).ravel()
            y, z = rows.read(at, on)
            c, z = len(some), z.toarray().reshape(len(some), s, v)
            y, f = y.reshape(c, s, m), weights[at].reshape(c, s, 1)
            e = scores[at].reshape(c, 1, s)
            t0, t1 = pulls[:, None, :m], pulls[:, None, m:]
            cross = inverse[:m][:, on].transpose(1, 0, 2)
            own = inverse[on[:, :, None], on[:, None, :]]
            g0 = y @ inverse[:m, :m] + z @ cross.transpose(0, 2, 1)
            g1 = y @ cross + z @ own
            half = 0.5 * (g0 @ y.transpose(0, 2, 1) + g1 @ z.transpose(0, 2, 1))
            half *= f.transpose(0, 2, 1)
            h0, h1 = f * (half @ y + g0 * t0), f * (half @ z + g1 * t1)
            s0 = (e @ y)[:, 0] - t0[:, 0] * fitted[:m]
            s1 = (e @ z)[:, 0] - t1[:, 0] * fitted[on]
            z = z.transpose(0, 2, 1)
            total[:m, :m] += y.reshape(-1, m).T @ h0.reshape(-1, m) + 0.5 * s0.T @ s0
            low = z @ h0 + h1.transpose(0, 2, 1) @ y + s1[:, :, None] * s0[:, None, :]
            put = (np.ones(on.size), on.ravel(), np.arange(on.size + 1))
            total[:, :m] += sp.csr_matrix(put, shape=(on.size, width)).T @ low.reshape(-1, m)
            pairs = (on[:, :, None] * width + on[:, None, :]).ravel()
            np.add.at(flat, pairs, (z @ h1 + 0.5 * s1[:, :, None] * s1[:, None, :]).ravel())
    at_once = max(1, spare // (48 * (m + 2 * sum(axes.shape[1] for _, _, axes in rows.terms))))
    for j in np.flatnonzero(~few):
        on, pulls = its_columns(np.array([j]))
        t0, t1, v = pulls[0, :m], pulls[0, m:, None], on.shape[1]
        # Cluster expected information ``F_j`` split into ordinary, cross and level blocks.
        square, low, own = np.zeros((m, m)), np.zeros((v, m)), sp.csr_matrix((v, v))
        s0, s1 = -t0 * fitted[:m], -t1[:, 0] * fitted[on[0]]
        for i in range(start[j], start[j] + size[j], at_once):
            at = order[i : min(i + at_once, start[j] + size[j])]
            y, z = rows.read(at, on)
            f = weights[at, None]
            square += y.T @ (f * y)
            low += z.T @ (f * y)
            own = own + z.T @ z.multiply(f).tocsr()
            s0 += scores[at] @ y
            s1 += z.T @ scores[at]
        on = on[0]
        top, cross, solved = inverse[:m, :m], inverse[on, :m], np.zeros((v, m))
        g0, g1 = square @ top + low.T @ cross, low @ top + own @ cross
        half = g1 - 0.5 * low @ top + t1 * cross
        # Accumulate the levels' own block in column slabs while building ``solved = phi W low``.
        for part in _parts(v):
            its_own = own[part]
            met = np.unique(its_own.indices)
            g = its_own[:, met] @ inverse[np.ix_(on[met], on)]
            block = 0.5 * (own @ g.T).T + g * t1[:, 0]
            block += low[part] @ half.T + np.outer(0.5 * s1[part], s1)
            total[np.ix_(on[part], on)] += block
            solved += inverse[np.ix_(on[part], on)].T @ low[part]
        moved = cross @ square + solved
        both = g1 @ square + low @ (cross.T @ low) + own @ solved
        total[on, :m] += both + g1 * t0 + t1 * moved + np.outer(s1, s0)
        both = g0 @ square + moved.T @ low + np.outer(s0, s0)
        total[:m, :m] += 0.5 * both + g0 * t0

    by_level = levels.shares.T.tocsr()
    for part in _parts(width):
        rest = slice(part.start, width)
        met = (by_level[rows.share[part]] @ by_level.T).toarray()[:, rows.share[rest]]
        both = total[part, rest] + total[rest, part].T
        both += met * pull[part, None] * inverse[part, rest] * pull[rest]
        if np.any(rows.thin[part]):
            same = rows.axis[part, None] == rows.axis[rest]
            both += noise * met * same * (rows.thin[part] * pull[part])[:, None]
        total[part, rest] = both
        total[rest, part] = both.T
    total[np.diag_indices(width)] += noise * pull * (1.0 - levels.inside[rows.share])
    return total


def _read_against_noise(
    model: Any, design: Any, groups: list, slopes: Any, lambdas: dict, against: dict
) -> Any:
    """Return the slope block of ``W = (F + T)^-1`` by re-solving the fit's inverse at penalties ``against``."""
    from superglm.model.retired_state import retained_linear_state
    from superglm.solvers._structured.assembly import solve_cached_structured

    if against == lambdas:
        return slopes
    state = retained_linear_state(model)
    if state is not None:
        matrices = list(model._dm.group_matrices)
        return solve_cached_structured(
            state.system, matrices, model._groups, against, reml_penalties=model._reml_penalties
        ).factor
    inverse = slopes.pseudo_inverse()
    more = {name: value - lambdas[name] for name, value in against.items()}
    moved = inverse @ penalty_matrix(model, design, groups, more)[1:, 1:]
    moved[np.diag_indices_from(moved)] += 1.0
    values = np.linalg.solve(moved, inverse)
    return _Inverse(0.5 * (values + values.T))


def covariance_beside_groups(
    model: Any,
    design: Any,
    groups: list,
    levels: LevelShares,
    clusters: NDArray,
    scores: NDArray,
    weights: NDArray,
    bread: Bread,
    centre: NDArray,
    lambdas: dict,
    *,
    spare: int,
) -> NDArray:
    """Compute the clustered robust covariance in public coordinates beside grouped terms.

    Implements the information-share rule documented in the module header. ``scores``
    and ``weights`` are per-row log-likelihood scores and expected working weights in
    solver units, ``bread`` is the centred fit inverse at those weights, and ``spare``
    is the byte budget for row batches.
    """
    from superglm.model.state_ops import independent_covariance

    noise, own = dispersions(model)
    # A zero variance-component dispersion (perfect fit) leaves penalties unrescaled.
    against = {
        name: value * (noise / own[name] if own[name] else 1.0) for name, value in lambdas.items()
    }
    bread = bread._replace(
        slopes=_read_against_noise(model, design, groups, bread.slopes, lambdas, against)
    )
    rows = _Rows(groups, design, _blocks(model, design, groups, against), levels, centre)
    to_fit, beta = rows.to_fit, model._solver_pirls_result().beta
    names = {group.name: group.sl for group in model._groups}
    fitted = np.concatenate([[0.0], *(beta[names[group.name]] for group in groups)])
    found = np.concatenate([[scores.sum()], design.rmatvec(scores)])
    found[1:] -= centre * found[0]
    step = bread.solve((found - to_fit @ (rows.pull * (to_fit.T @ fitted)))[:, None])[:, 0]
    scores = scores - weights * (step[0] + design.matvec(step[1:]) - centre @ step[1:])
    fitted = to_fit.T @ (fitted + step)

    width, size = len(rows.pull), to_fit.shape[0]
    inverse, columns = np.empty((width, width)), to_fit.tocsc()
    for part in _parts(width):
        inverse[:, part] = noise * (to_fit.T @ bread.solve(columns[:, part].toarray()))
    middle = _middle(rows, levels, clusters, scores, weights, fitted, inverse, noise, spare)
    del inverse
    middle = to_fit @ (to_fit @ middle).T

    printed, unit = independent_covariance(model), np.eye(size)
    covariance = np.empty((size, size))
    for part in _parts(size):
        whole = isinstance(printed, np.ndarray)
        covariance[:, part] = noise * (printed[:, part] if whole else printed.solve(unit[:, part]))
    del unit
    bread.add_both_sides(covariance, middle, noise)
    return 0.5 * (covariance + covariance.T)
