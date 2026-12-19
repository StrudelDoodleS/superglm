"""Backend-neutral execution plans for grouped design matrices."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ._block_queue import (
    BlockTask,
    block_bytes,
    block_cost,
    diagonal_bytes,
    diagonal_cost,
    run_block_tasks,
    split_bytes,
)
from ._group_matrix_algebra import (
    _BlockWeightCache,
    _ChannelBatch,
    _cross_gram,
    _gram_any_sign,
    _HistRetention,
    _profile_count,
    _profile_elapsed,
    _runtime_group_matrix_types,
)
from ._group_matrix_discretized import DiscretizedSSPGroupMatrix, SupportCompressedSSPGroupMatrix
from ._group_matrix_kernels import _ssp_gram_needs_exact
from ._group_matrix_tabmat import _build_tabmat_split, _tabmat_vector
from ._level_partition import certified_disjoint

_MIN_AUTO_TABMAT_MOMENT_ROWS = 50_000


@dataclass(frozen=True)
class GroupSpan:
    """One group's immutable location in global solver coordinates."""

    index: int
    start: int
    end: int

    @property
    def columns(self) -> slice:
        return slice(self.start, self.end)


@dataclass(frozen=True)
class WeightedMoments:
    """Weighted products returned in global solver-column order."""

    gram: NDArray
    xtw: NDArray | None
    xt_rhs: tuple[NDArray, ...]


@dataclass(frozen=True)
class OrdinaryPartitionDecision:
    """Construction-time ordinary Tabmat partition and its stable reason."""

    indices: tuple[int, ...]
    reason: str


class MatrixExecutionPlan:
    """Partition ordinary and compressed groups behind one moment interface.

    The group layout is immutable. The ordinary Tabmat partition is built
    lazily and contains only observation-level dense, sparse, and categorical
    blocks. Discretized/support-space groups remain compressed and use their
    specialized group and cross-product kernels.
    """

    _IMMUTABLE_LAYOUT_FIELDS = frozenset({"group_matrices", "n", "p", "shape", "group_spans"})

    def __setattr__(self, name, value):
        if getattr(self, "_layout_frozen", False) and name in self._IMMUTABLE_LAYOUT_FIELDS:
            raise AttributeError(f"{name} is immutable after plan construction")
        super().__setattr__(name, value)

    def __init__(
        self,
        group_matrices,
        *,
        n: int,
        ordinary_tabmat: bool | None = None,
        prepared_ordinary_split=None,
        ordinary_split_factory=None,
    ):
        self.group_matrices = tuple(group_matrices)
        self.n = int(n)
        self._ordinary_tabmat_policy = ordinary_tabmat
        self._ordinary_split_factory = ordinary_split_factory
        widths: list[int] = []
        for group in self.group_matrices:
            if group.shape[0] != self.n:
                raise ValueError("every group matrix must match the plan row count")
            widths.append(int(group.shape[1]))
        starts = np.cumsum([0, *widths], dtype=np.intp)
        self.group_spans = tuple(
            GroupSpan(index, int(starts[index]), int(starts[index + 1]))
            for index in range(len(widths))
        )
        self.p = int(starts[-1])
        self.shape = (self.n, self.p)

        ordinary_decision = self._ordinary_partition_decision()
        ordinary_indices = ordinary_decision.indices
        self._ordinary_indices = frozenset(ordinary_indices)
        self._ordinary_partition_reason = ordinary_decision.reason
        ordinary_columns = (
            np.concatenate(
                [
                    np.arange(
                        self.group_spans[index].start,
                        self.group_spans[index].end,
                        dtype=np.intp,
                    )
                    for index in ordinary_indices
                ]
            )
            if ordinary_indices
            else np.empty(0, dtype=np.intp)
        )
        ordinary_columns.setflags(write=False)
        self._ordinary_columns = ordinary_columns
        if prepared_ordinary_split is not None and prepared_ordinary_split.shape != (
            self.n,
            len(self._ordinary_columns),
        ):
            raise ValueError("prepared ordinary split does not match the planned partition")
        self._ordinary_split = prepared_ordinary_split
        self._ordinary_split_built = prepared_ordinary_split is not None
        runtime_types = _runtime_group_matrix_types()
        from ..group_matrix import FactorSmoothGroupMatrix

        self._tensor_group_type = runtime_types[4]
        self._fused_group_types = (
            runtime_types[1],
            runtime_types[2],
            runtime_types[3],
            runtime_types[7],
            FactorSmoothGroupMatrix,
        )
        self._group_entries = tuple(zip(self.group_spans, self.group_matrices, strict=True))
        self._n_groups = len(self._group_entries)
        self._group_columns = tuple(span.columns for span in self.group_spans)
        self._ordinary_mask = tuple(
            index in self._ordinary_indices for index in range(len(self.group_matrices))
        )
        self._tensor_mask = tuple(
            isinstance(group, self._tensor_group_type) for group in self.group_matrices
        )
        self._fused_mask = tuple(
            isinstance(group, self._fused_group_types) for group in self.group_matrices
        )
        self._support_mask = tuple(
            type(group) in (DiscretizedSSPGroupMatrix, SupportCompressedSSPGroupMatrix)
            for group in self.group_matrices
        )
        self._sparse_mask = tuple(type(group) is runtime_types[6] for group in self.group_matrices)
        self._categorical_mask = tuple(
            type(group) is runtime_types[0] for group in self.group_matrices
        )
        self._raw_zero_pairs = frozenset(
            (i, j)
            for i, left in enumerate(self.group_matrices)
            for j in range(i + 1, self._n_groups)
            if certified_disjoint(left, self.group_matrices[j])
        )
        self._layout_frozen = True

    def _raw_zero(self, left: int, right: int) -> bool:
        # Public/custom groups can replace their row arrays after compilation.
        # Validate the immutable operands in O(1), never by rescanning rows.
        return (left, right) in self._raw_zero_pairs and certified_disjoint(
            self.group_matrices[left], self.group_matrices[right]
        )

    def _ordinary_partition_decision(self) -> OrdinaryPartitionDecision:
        from ..group_matrix import (
            CategoricalGroupMatrix,
            DenseGroupMatrix,
            SparseGroupMatrix,
        )

        ordinary_types = (DenseGroupMatrix, SparseGroupMatrix, CategoricalGroupMatrix)
        candidates = tuple(
            index
            for index, group in enumerate(self.group_matrices)
            if isinstance(group, ordinary_types)
        )
        if self._ordinary_tabmat_policy is False:
            return OrdinaryPartitionDecision((), "policy-disabled")
        if self._ordinary_tabmat_policy is True:
            return OrdinaryPartitionDecision(candidates, "policy-forced")

        # The automatic crossover is deliberately narrow: multiple categoricals, one
        # dense column, sparse blocks and smaller row counts all have counterexamples, and
        # compressed designs favor their grouped assembler over a partial Tabmat partition.
        if len(candidates) != len(self.group_matrices):
            return OrdinaryPartitionDecision((), "contains-compressed-group")
        categorical_groups = tuple(
            group for group in self.group_matrices if isinstance(group, CategoricalGroupMatrix)
        )
        if len(categorical_groups) != 1 or categorical_groups[0].n_levels <= 100:
            return OrdinaryPartitionDecision((), "categorical-layout")
        dense_width = sum(
            group.shape[1] for group in self.group_matrices if isinstance(group, DenseGroupMatrix)
        )
        if dense_width < 3:
            return OrdinaryPartitionDecision((), "dense-width")
        has_sparse = any(isinstance(group, SparseGroupMatrix) for group in self.group_matrices)
        if has_sparse:
            return OrdinaryPartitionDecision((), "contains-sparse-group")
        if self.n < _MIN_AUTO_TABMAT_MOMENT_ROWS:
            return OrdinaryPartitionDecision((), "row-threshold")
        return OrdinaryPartitionDecision(candidates, "auto-certified")

    @property
    def ordinary_indices(self) -> tuple[int, ...]:
        """Return the immutable ordinary Tabmat group indices without building it."""
        return tuple(sorted(self._ordinary_indices))

    @property
    def ordinary_partition_reason(self) -> str:
        """Return the stable construction-time reason for the ordinary partition."""
        return self._ordinary_partition_reason

    def _get_ordinary_split(self):
        if not self._ordinary_split_built:
            ordinary_groups = [
                self.group_matrices[index] for index in sorted(self._ordinary_indices)
            ]
            if ordinary_groups and self._ordinary_split_factory is not None:
                self._ordinary_split = self._ordinary_split_factory()
            else:
                self._ordinary_split = (
                    _build_tabmat_split(ordinary_groups) if ordinary_groups else None
                )
            if self._ordinary_split is not None and self._ordinary_split.shape != (
                self.n,
                len(self._ordinary_columns),
            ):
                raise ValueError("ordinary split factory returned the wrong partition")
            self._ordinary_split_built = True
        return self._ordinary_split

    def validate_group_spans(self, groups) -> None:
        """Validate external solver metadata against immutable plan coordinates."""
        if len(groups) != len(self.group_spans) or any(
            group.start != span.start or group.end != span.end
            for group, span in zip(groups, self.group_spans, strict=False)
        ):
            raise ValueError("group slices must be contiguous and match matrix widths")

    @staticmethod
    def _scatter_vector(target: NDArray, columns: NDArray, values: NDArray) -> None:
        target[columns] = np.asarray(values, dtype=np.float64)

    def _assembly_cache(self, profile: dict | None = None, factors=None) -> _BlockWeightCache:
        """Fresh cache for one assembly over this plan, releasing single-consumer 2D histograms."""
        return _BlockWeightCache(
            profile,
            factors,
            hist_retention=_HistRetention.for_symmetric(self.group_matrices),
        )

    def _compressed_signed_gram(
        self, weights: NDArray, *, profile: dict | None, _factors=None, row_visits: bool = False
    ) -> NDArray:
        """Return a signed Gram without the general weighted-moment dispatch."""
        gram = np.zeros((self.p, self.p), dtype=np.float64)
        tasks = self._signed_gram_tasks(weights, gram)
        run_block_tasks(
            tasks, self._assembly_cache(profile, _factors), profile, row_visits=row_visits
        )
        return gram

    def _signed_gram_tasks(self, weights: NDArray, gram: NDArray, channel=None) -> list[BlockTask]:
        """The block tasks of :meth:`_compressed_signed_gram`, writing into ``gram``."""
        tasks: list[BlockTask] = []
        for left_index, left_group in enumerate(self.group_matrices):
            tasks.append(
                BlockTask(
                    index=len(tasks),
                    cost=diagonal_cost(left_group, self.n),
                    nbytes=diagonal_bytes(left_group, self.n),
                    run=partial(self._signed_diagonal, left_index, weights),
                    place=partial(self._place_signed_diagonal, left_index, gram),
                )
            )
            for right_index in range(left_index + 1, self._n_groups):
                if self._raw_zero(left_index, right_index):
                    continue
                tasks.append(
                    self._cross_task(len(tasks), left_index, right_index, weights, gram, channel)
                )
        return tasks

    def signed_moment_tasks(
        self, weights: NDArray, *, include_xtw: bool, channel: int
    ) -> tuple[NDArray, NDArray | None, list[BlockTask]]:
        """``(gram, xtw, tasks)``: ``moments(weights, include_xtw=..., signed=True)`` once the tasks run.

        For a caller that runs several moments calls' tasks on one queue
        (``run_block_tasks``), with one cache whose pass tables take
        ``(channel, left, right)`` keys. ``weights`` must already be a finite
        row vector. Any ordinary partition's products are formed here.
        """
        if not include_xtw and not self._ordinary_indices:
            gram = np.zeros((self.p, self.p), dtype=np.float64)
            return gram, None, self._signed_gram_tasks(weights, gram, channel)
        gram, xtw, _rhs, tasks = self._moment_tasks(weights, (), include_xtw, True, None, channel)
        return gram, xtw, tasks

    def _place_signed_diagonal(self, left_index, gram, block) -> None:
        columns = self._group_columns[left_index]
        gram[columns, columns] = block

    def _signed_diagonal(self, left_index, weights, cache, profile) -> NDArray:
        """One group's diagonal block of a signed Gram."""
        left_group = self.group_matrices[left_index]
        diagonal_start = perf_counter() if profile is not None else 0.0
        support = None
        support_factors_in_range = (
            self._support_mask[left_index]
            and left_group.B_unique.dtype == left_group.R_inv.dtype == np.float64
            and not _ssp_gram_needs_exact(left_group.B_unique, left_group.R_inv)
        )
        if support_factors_in_range:
            support = cache.solver_support(left_group)
        if self._support_mask[left_index]:
            block = left_group.gram(
                weights, _support=support, _support_factors_in_range=support_factors_in_range
            )
        elif self._sparse_mask[left_index]:
            block = cache.sparse_gram(left_group, weights)[0]
        else:
            block = _gram_any_sign(left_group, weights)
        if profile is not None:
            if self._tensor_mask[left_index]:
                diagonal_profile_key = "block_diag_tensor_s"
            elif self._fused_mask[left_index]:
                diagonal_profile_key = "block_diag_discrete_ssp_s"
            else:
                diagonal_profile_key = "block_diag_other_s"
            _profile_elapsed(profile, diagonal_profile_key, diagonal_start)
        return block

    def moments(
        self,
        weights: NDArray,
        *,
        rhs: tuple[NDArray, ...] = (),
        include_xtw: bool = False,
        signed: bool = False,
        profile: dict | None = None,
        _factors=None,
        row_visits: bool = False,
    ) -> WeightedMoments:
        """Validate inputs and return weighted products through this plan.

        ``_factors`` (a ``PassFactors``) shares fixed-factor products with the
        other moments calls of one assembly. ``row_visits`` is
        ``run_block_tasks``'s.
        """
        return self._moments_impl(
            weights,
            rhs=rhs,
            include_xtw=include_xtw,
            signed=signed,
            profile=profile,
            validate_inputs=True,
            _factors=_factors,
            row_visits=row_visits,
        )

    def _fixed_support_cache(self) -> _BlockWeightCache | None:
        """A call-local owner, never retained by this mutable numerical plan."""
        from ..group_matrix import CategoricalGroupMatrix, DenseGroupMatrix, SparseSSPGroupMatrix

        support_types = (DiscretizedSSPGroupMatrix, SupportCompressedSSPGroupMatrix)
        allowed = (*support_types, CategoricalGroupMatrix, DenseGroupMatrix, SparseSSPGroupMatrix)
        if not all(type(group) in allowed for group in self.group_matrices):
            return None
        supports = [group for group in self.group_matrices if type(group) in support_types]
        if not supports or any(
            group.B_unique.dtype != np.float64 or group.R_inv.dtype != np.float64
            for group in supports
        ):
            return None
        return _BlockWeightCache()

    def _projects_no_support(self) -> bool:
        """Whether no group projects a support: each direction's cache then holds only Grams."""
        from ..group_matrix import CategoricalGroupMatrix, DenseGroupMatrix, SparseSSPGroupMatrix

        plain = (CategoricalGroupMatrix, DenseGroupMatrix, SparseSSPGroupMatrix)
        return all(type(group) in plain for group in self.group_matrices)

    def _signed_moments_fixed_support(
        self, weights: NDArray, owner: _BlockWeightCache
    ) -> WeightedMoments:
        """Validated derivative moments with fresh weight-dependent state."""
        return self._moments_impl(
            weights,
            rhs=(),
            include_xtw=True,
            signed=True,
            profile=None,
            validate_inputs=True,
            _cache=owner.for_new_weights(
                hist_retention=_HistRetention.for_symmetric(self.group_matrices)
            ),
        )

    def _signed_moments_channels(
        self, weights, owner: _BlockWeightCache | None
    ) -> list[WeightedMoments]:
        """Signed moments with ``X'W`` for several weight vectors at once.

        Entry ``c`` equals ``_signed_moments_fixed_support(weights[c], owner)``
        bit for bit, or ``moments(weights[c], include_xtw=True, signed=True)``
        without an owner. Every channel runs the same block dispatch with its
        own fresh cache; the batch only lets the row passes those blocks reach
        serve all channels at once, each channel adding its rows in the
        single-weight order. Blocks are formed one after another for every
        channel, and a block's shared summaries are released before the next.
        """
        if len(weights) < 2 or self._ordinary_indices:
            return [
                self.moments(W, include_xtw=True, signed=True)
                if owner is None
                else self._signed_moments_fixed_support(W, owner)
                for W in weights
            ]
        channels = [self._validated_weights(W, (), signed=True)[0] for W in weights]
        batch = _ChannelBatch(channels)
        caches = [
            (_BlockWeightCache() if owner is None else owner).for_new_weights(batch, channel)
            for channel in range(len(channels))
        ]
        grams = [np.zeros((self.p, self.p), dtype=np.float64) for _W in channels]
        xtws = [np.zeros(self.p, dtype=np.float64) for _W in channels]
        for left_index, (left_span, left_group) in enumerate(self._group_entries):
            for W, cache, gram, xtw in zip(channels, caches, grams, xtws, strict=True):
                self._diagonal_block(left_index, W, (), gram, xtw, [], True, cache, None)
            batch.release(caches)
            for right_index in range(left_index + 1, self._n_groups):
                right_span, right_group = self._group_entries[right_index]
                for W, cache, gram in zip(channels, caches, grams, strict=True):
                    cross = _cross_gram(left_group, right_group, W, cache, None)
                    gram[left_span.columns, right_span.columns] = cross
                    gram[right_span.columns, left_span.columns] = cross.T
                batch.release(caches)
        return [
            WeightedMoments(gram=gram, xtw=xtw, xt_rhs=())
            for gram, xtw in zip(grams, xtws, strict=True)
        ]

    def _validated_weights(
        self, weights: NDArray, rhs: tuple[NDArray, ...], *, signed: bool
    ) -> tuple[NDArray, tuple[NDArray, ...]]:
        """Coerce public moment inputs and check their shapes and domains."""
        W = np.asarray(weights, dtype=np.float64)
        rhs_vectors = tuple(np.asarray(vector, dtype=np.float64) for vector in rhs)
        if W.shape != (self.n,) or any(vector.shape != (self.n,) for vector in rhs_vectors):
            raise ValueError("weights and right-hand-side vectors must match the plan row count")
        if not np.all(np.isfinite(W)) or any(
            not np.all(np.isfinite(vector)) for vector in rhs_vectors
        ):
            raise ValueError("weights and right-hand-side vectors must be finite")
        if not signed and np.any(W < 0.0):
            raise ValueError("negative weights require signed=True")
        return W, rhs_vectors

    def _moments_prevalidated(
        self,
        weights: NDArray,
        *,
        rhs: tuple[NDArray, ...] = (),
        include_xtw: bool = False,
        signed: bool = False,
        profile: dict | None = None,
        _cache: _BlockWeightCache | None = None,
    ) -> WeightedMoments:
        """Return moments for fit-internal arrays with established domains."""
        if _cache is None and signed and not rhs and not include_xtw and not self._ordinary_indices:
            _profile_count(profile, "block_calls")
            return WeightedMoments(
                gram=self._compressed_signed_gram(weights, profile=profile),
                xtw=None,
                xt_rhs=(),
            )
        return self._moments_impl(
            weights,
            rhs=rhs,
            include_xtw=include_xtw,
            signed=signed,
            profile=profile,
            validate_inputs=False,
            _cache=_cache,
        )

    def _diagonal_block(
        self, left_index, W, rhs_vectors, gram, xtw, xt_rhs, signed, cache, profile
    ) -> None:
        """Write one group's diagonal Gram block and its transpose products."""
        values = self._diagonal_values(
            left_index, W, rhs_vectors, xtw is not None, signed, cache, profile
        )
        self._place_diagonal(left_index, values, gram=gram, xtw=xtw, xt_rhs=xt_rhs)

    def _place_diagonal(self, left_index, values, *, gram, xtw, xt_rhs) -> None:
        columns = self._group_columns[left_index]
        group_gram, group_xtw, group_rhs = values
        gram[columns, columns] = group_gram
        if xtw is not None:
            xtw[columns] = group_xtw
        for target, value in zip(xt_rhs, group_rhs, strict=True):
            target[columns] = value

    def _diagonal_values(self, left_index, W, rhs_vectors, want_xtw, signed, cache, profile):
        """One group's diagonal Gram block, its ``X'W`` (if wanted) and ``X'r`` per rhs."""
        left_span, left_group = self._group_entries[left_index]
        diagonal_start = perf_counter() if profile is not None else 0.0
        fusion_vector = rhs_vectors[0] if rhs_vectors else (W if want_xtw else None)
        group_xtw = None
        group_rhs: list = [None] * len(rhs_vectors)
        # Preserve the exact source-factor route before evaluating a
        # support product that may itself overflow or cancel to NaN.
        support = None
        support_factors_in_range = (
            self._support_mask[left_index]
            and left_group.B_unique.dtype == left_group.R_inv.dtype == np.float64
            and not _ssp_gram_needs_exact(left_group.B_unique, left_group.R_inv)
        )
        if support_factors_in_range:
            support = cache.solver_support(left_group)
        if fusion_vector is not None and self._fused_mask[left_index]:
            if self._tensor_mask[left_index]:
                w_grid, rhs_grid = cache.tensor_w_wz_grid(left_group, W, fusion_vector)
                group_gram, fused_xtw, fused_rhs = left_group.gram_rmatvec_from_grids(
                    w_grid, rhs_grid
                )
            elif self._support_mask[left_index]:
                # A batched channel's bin sums come from a pass shared by all.
                bin_sums = (
                    cache.batch_bin_sums(left_group.bin_idx, W, left_group.n_bins)
                    if fusion_vector is W
                    else None
                )
                shared = {} if bin_sums is None else {"_bin_sums": bin_sums}
                group_gram, fused_xtw, fused_rhs = left_group.gram_rmatvec(
                    W,
                    fusion_vector,
                    _support=support,
                    _support_factors_in_range=support_factors_in_range,
                    **shared,
                )
            else:
                group_gram, fused_xtw, fused_rhs = left_group.gram_rmatvec(W, fusion_vector)
            if want_xtw:
                group_xtw = fused_xtw
            if rhs_vectors:
                group_rhs[0] = fused_rhs
            first_remaining = 1
        else:
            # A batched channel sums a categorical's levels once for both
            # products, each of which forms the same bincount on its own.
            level_sums = (
                cache.batch_bin_sums(left_group.codes, W, left_group.n_levels + 1)
                if self._categorical_mask[left_index]
                else None
            )
            if level_sums is not None:
                level_sums = level_sums[: left_group.n_levels]
                group_gram = np.diag(level_sums)
            elif self._support_mask[left_index]:
                group_gram = left_group.gram(
                    W, _support=support, _support_factors_in_range=support_factors_in_range
                )
            elif self._sparse_mask[left_index]:
                group_gram = cache.sparse_gram(left_group, W)[0]
            else:
                group_gram = _gram_any_sign(left_group, W) if signed else left_group.gram(W)
            if want_xtw:
                group_xtw = left_group.rmatvec(W) if level_sums is None else level_sums
            first_remaining = 0
        for index in range(first_remaining, len(rhs_vectors)):
            group_rhs[index] = left_group.rmatvec(rhs_vectors[index])
        if profile is not None:
            if self._tensor_mask[left_index]:
                diagonal_profile_key = "block_diag_tensor_s"
            elif self._fused_mask[left_index]:
                diagonal_profile_key = "block_diag_discrete_ssp_s"
            else:
                diagonal_profile_key = "block_diag_other_s"
            _profile_elapsed(profile, diagonal_profile_key, diagonal_start)
        return group_gram, group_xtw, group_rhs

    def _diagonal_task_values(self, left_index, W, rhs_vectors, want_xtw, signed, cache, profile):
        return self._diagonal_values(left_index, W, rhs_vectors, want_xtw, signed, cache, profile)

    def _cross_task(self, task_index, left_index, right_index, W, gram, channel=None) -> BlockTask:
        """A queue task forming ``X_left' W X_right`` and placing it and its transpose.

        Its pass-table key is ``(left, right)``, or ``(channel, left, right)``
        when the task runs beside other channels' tasks on one cache.
        """
        left_group = self.group_matrices[left_index]
        right_group = self.group_matrices[right_index]
        left_columns = self._group_columns[left_index]
        right_columns = self._group_columns[right_index]
        table_key = (
            (left_index, right_index) if channel is None else (channel, left_index, right_index)
        )

        def place(cross) -> None:
            gram[left_columns, right_columns] = cross
            gram[right_columns, left_columns] = cross.T

        return BlockTask(
            index=task_index,
            cost=block_cost(left_group, right_group, self.n),
            nbytes=block_bytes(left_group, right_group, self.n),
            run=lambda cache, profile: _cross_gram(
                left_group, right_group, W, cache, profile, table_key
            ),
            place=place,
            split_bytes=split_bytes(left_group, right_group, self.n),
        )

    def _moments_impl(
        self,
        weights: NDArray,
        *,
        rhs: tuple[NDArray, ...],
        include_xtw: bool,
        signed: bool,
        profile: dict | None,
        validate_inputs: bool,
        _cache: _BlockWeightCache | None = None,
        _factors=None,
        row_visits: bool = False,
    ) -> WeightedMoments:
        """Return a Gram and transpose products through one hybrid plan.

        The public route coerces and validates its inputs. The private route
        trusts fit-internal arrays and skips coercion plus domain scans.
        Ordinary float64 supports project before accumulation. Exceptional
        factors/dtypes retain source-factor associations, so the accuracy
        contract is a bounded product error, not one bit-identical dense design.
        A supplied cache must belong to this same synchronous weighted assembly.
        """
        if validate_inputs:
            W, rhs_vectors = self._validated_weights(weights, rhs, signed=signed)
        else:
            W = weights
            rhs_vectors = rhs
        _profile_count(profile, "block_calls")

        if (
            _cache is None
            and signed
            and not rhs_vectors
            and not include_xtw
            and not self._ordinary_indices
        ):
            return WeightedMoments(
                gram=self._compressed_signed_gram(
                    W, profile=profile, _factors=_factors, row_visits=row_visits
                ),
                xtw=None,
                xt_rhs=(),
            )

        gram, xtw, xt_rhs, tasks = self._moment_tasks(W, rhs_vectors, include_xtw, signed, profile)
        if tasks:
            cache = self._assembly_cache(profile, _factors) if _cache is None else _cache
            run_block_tasks(tasks, cache, profile, row_visits=row_visits)
        return WeightedMoments(gram=gram, xtw=xtw, xt_rhs=tuple(xt_rhs))

    def _moment_tasks(self, W, rhs_vectors, include_xtw, signed, profile, channel=None):
        """``(gram, xtw, xt_rhs, tasks)``: the ordinary partition's products formed now, and
        the block tasks that write every other block of :meth:`_moments_impl`'s result."""
        ordinary_split = self._get_ordinary_split()
        ordinary_is_full = ordinary_split is not None and len(self._ordinary_indices) == len(
            self.group_matrices
        )
        gram: NDArray
        xtw: NDArray | None
        if ordinary_is_full:
            gram = np.empty((0, 0), dtype=np.float64)
            xtw = None
            xt_rhs: list[NDArray] = []
        else:
            gram = np.zeros((self.p, self.p), dtype=np.float64)
            xtw = np.zeros(self.p, dtype=np.float64) if include_xtw else None
            xt_rhs = [np.zeros(self.p, dtype=np.float64) for _vector in rhs_vectors]
        if ordinary_split is not None:
            ordinary_start = perf_counter() if profile is not None else 0.0
            tabmat_W = _tabmat_vector(W)
            ordinary_gram = np.asarray(ordinary_split.sandwich(tabmat_W), dtype=np.float64)
            if ordinary_is_full:
                gram = ordinary_gram
                xtw = (
                    np.asarray(ordinary_split.transpose_matvec(tabmat_W), dtype=np.float64)
                    if include_xtw
                    else None
                )
                xt_rhs = [
                    np.asarray(
                        ordinary_split.transpose_matvec(_tabmat_vector(vector)),
                        dtype=np.float64,
                    )
                    for vector in rhs_vectors
                ]
            else:
                gram[np.ix_(self._ordinary_columns, self._ordinary_columns)] = ordinary_gram
                if xtw is not None:
                    self._scatter_vector(
                        xtw,
                        self._ordinary_columns,
                        ordinary_split.transpose_matvec(tabmat_W),
                    )
                for target, vector in zip(xt_rhs, rhs_vectors, strict=True):
                    self._scatter_vector(
                        target,
                        self._ordinary_columns,
                        ordinary_split.transpose_matvec(_tabmat_vector(vector)),
                    )
            _profile_elapsed(profile, "block_tabmat_s", ordinary_start)
            if ordinary_is_full:
                return gram, xtw, xt_rhs, []

        tasks: list[BlockTask] = []
        for left_index, left_group in enumerate(self.group_matrices):
            left_is_ordinary = ordinary_split is not None and self._ordinary_mask[left_index]
            if not left_is_ordinary:
                tasks.append(
                    BlockTask(
                        index=len(tasks),
                        cost=diagonal_cost(left_group, self.n),
                        nbytes=diagonal_bytes(left_group, self.n),
                        run=partial(
                            self._diagonal_task_values,
                            left_index,
                            W,
                            rhs_vectors,
                            xtw is not None,
                            signed,
                        ),
                        place=partial(
                            self._place_diagonal, left_index, gram=gram, xtw=xtw, xt_rhs=xt_rhs
                        ),
                    )
                )
            for right_index in range(left_index + 1, self._n_groups):
                if left_is_ordinary and self._ordinary_mask[right_index]:
                    continue
                if self._raw_zero(left_index, right_index):
                    _profile_count(profile, "block_structural_zeros")
                    continue
                tasks.append(
                    self._cross_task(len(tasks), left_index, right_index, W, gram, channel)
                )
        return gram, xtw, xt_rhs, tasks
