"""A debug-only ledger of the expensive work a fit does.

    from superglm.diagnostics.work_ledger import work_ledger

    with work_ledger() as ledger:
        model.fit_reml(X, y)
    print(ledger.report())

For the duration of the ``with`` block the ledger replaces a declared list of
entry points (``TARGETS``: dense factorisations, equilibration, rank
decompositions, Gram builds and passes over the rows) with thin wrappers, and
puts every one back on exit, including after an exception.  Nothing in a
production code path changes, so a fit outside the block pays nothing.  A
name imported with ``from ... import`` is replaced where it is used: every
loaded ``superglm`` module is searched for a binding to the original, and a
module imported during the block is searched again on exit.  SciPy's
``get_lapack_funcs`` / ``get_blas_funcs`` caches are emptied on entry, so the
routines they hand out are the wrappers, and refilled with their old contents
on exit.

Each wrapped call is recorded under ``(operation, caller)``: its count, the
largest input shape, a flop estimate, its own seconds (children subtracted)
and two flags:

* **repeated**: the input is one that operation has seen before.  A call's input is
  its arrays, bit for bit (shape and dtype included), its numbers, strings and NumPy
  scalars by value (also inside lists and tuples), and its other arguments by identity;
  each is compared under the argument it was passed as.  Two calls are one input when every
  argument matches.  Identity means the same live object: the ledger numbers each object
  when it first sees it, and a number is never reused, so a new object is a different input
  wherever CPython happens to place it and a count never depends on an address.  A target
  may name ``carriers`` (``TARGETS`` says which and why): arguments that only steer how the
  call computes or receive its output, such as a per-solve state or a counter dictionary.
  They are left out of the input, so a call handed a new one each time is still a repeat.
  An argument that can be neither compared by value nor weakly referenced (a ``dict``, a
  slotted object) tells nothing apart, so a call that has one is never a repeat or an update
  and is counted in the row's ``uncounted``.  The ledger does not read an object's state, so
  a mutated object is the same input as before: a repeat count is a floor only as long as no
  argument is mutated between calls;
* **update candidate**: the input differs from the previous input at the same
  call site (file and line) by one row or column (a row and its column, for a symmetric
  matrix), or by one bordering row and column.  Such a result could have been
  updated from the previous one for O(n^2) work instead of rebuilt for
  O(n^3) (Gill, Golub, Murray and Saunders 1974; Davis and Hager 2005).

Inputs are hashed and the last input per call site is kept only while the
block is open; the copies share a fixed byte budget, an input too large for
it is hashed but not compared, and the copies and digests are dropped on exit.  Flop counts follow LAPACK Working Note 41 for
the factorisations and are order-of-magnitude constants for the eigensolver and
SVD; a pass over the rows counts as dense, so it overstates a binned pass.
"""

from __future__ import annotations

import functools
import hashlib
import importlib
import inspect
import sys
import threading
import time
import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.linalg

__all__ = ["LedgerRow", "WorkLedger", "work_ledger"]

_MIN_COMPARED_DIM = 4  # smaller inputs differ by "one line" by accident
_DIGESTS_PER_OPERATION = 8192
_INPUT_BYTES = 256 * 2**20  # copies kept for update detection, all call sites together
_HASH_BYTES = 16

# Library calls and passes over the rows count flops and hide the calls nested
# inside them (a library routine's own internals are one operation, a pass
# over the rows is one pass); a composite adds none and shows its children.
LIBRARY, PASS, COMPOSITE = "library", "pass", "composite"


def _dims(first) -> tuple[int, int, int]:
    """``(batch, rows, columns)`` of an input; a vector is one column."""
    if first is None:
        return 1, 0, 0
    shape = first.shape
    if len(shape) == 0:
        return 1, 1, 1
    if len(shape) == 1:
        return 1, shape[0], 1
    return int(np.prod(shape[:-2], dtype=float)), shape[-2], shape[-1]


def _cholesky(first, args, kwargs, result):
    batch, _, n = _dims(first)
    return batch * n**3 / 3.0


def _lu(first, args, kwargs, result):
    batch, m, n = _dims(first)
    lo, hi = min(m, n), max(m, n)
    return batch * (hi * lo**2 - lo**3 / 3.0)


def _qr_flops(first, forms_q: bool) -> float:
    batch, m, n = _dims(first)
    lo, hi = min(m, n), max(m, n)
    return batch * (2.0 * hi * lo**2 - 2.0 * lo**3 / 3.0) * (2.0 if forms_q else 1.0)


def _qr_at(mode_position: int, default: str):
    """``qr(a, ...)`` forms Q unless its ``mode`` (at ``mode_position`` or by keyword) is R-only."""

    def cost(first, args, kwargs, result):
        mode = kwargs.get("mode", args[mode_position] if len(args) > mode_position else default)
        return _qr_flops(first, mode not in ("r", "raw"))

    return cost


def _qr_factor_only(first, args, kwargs, result):
    return _qr_flops(first, False)


def _eigen_flops(first, values_only: bool) -> float:
    """About 4/3 n^3 for eigenvalues alone and 9 n^3 with vectors (order of magnitude)."""
    batch, _, n = _dims(first)
    return batch * (4.0 / 3.0 if values_only else 9.0) * n**3


def _eigh_vectors(first, args, kwargs, result):
    return _eigen_flops(first, False)


def _eigh_scipy(first, args, kwargs, result):
    return _eigen_flops(first, bool(kwargs.get("eigvals_only", args[3] if len(args) > 3 else 0)))


def _eigh_lapack(first, args, kwargs, result):
    return _eigen_flops(first, not kwargs.get("compute_v", args[1] if len(args) > 1 else 1))


def _eigvalsh(first, args, kwargs, result):
    batch, _, n = _dims(first)
    return batch * 4.0 / 3.0 * n**3


def _svd(first, args, kwargs, result):
    batch, m, n = _dims(first)
    lo, hi = min(m, n), max(m, n)
    vectors = kwargs.get("compute_uv", True)
    return batch * (
        4.0 * hi * lo**2 - 4.0 * lo**3 / 3.0 if not vectors else 4.0 * hi * lo**2 + 8.0 * lo**3
    )


def _solve(first, args, kwargs, result):
    batch, _, n = _dims(first)
    rhs = args[1] if len(args) > 1 else kwargs.get("b")
    columns = _dims(rhs)[2] if isinstance(rhs, np.ndarray) else 1
    return batch * (2.0 / 3.0 * n**3 + 2.0 * n**2 * columns)


def _inverse(first, args, kwargs, result):
    batch, _, n = _dims(first)
    return batch * 2.0 * n**3


def _equilibrate(first, args, kwargs, result):
    _, _, n = _dims(first)
    return 2.0 * n**2


def _triangular_inverse(first, args, kwargs, result):
    _, _, n = _dims(first)
    return n**3 / 3.0


def _factor_update(first, args, kwargs, result):
    _, m, n = _dims(first)
    return 4.0 * m * n


def _syrk(first, args, kwargs, result):
    _, rows, columns = _dims(first)
    inner, order = (
        (rows, columns) if kwargs.get("trans", args[4] if len(args) > 4 else 0) else (columns, rows)
    )
    return float(inner) * order * (order + 1)


def _moments_pass(first, args, kwargs, result):
    n = _dims(first)[1]
    p = result.gram.shape[0] if result is not None and hasattr(result, "gram") else 0
    return float(n) * p * (p + 1)


def _gram_pass(first, args, kwargs, result):
    design = kwargs.get("dm")
    channels = len(kwargs["weights"]) if "weights" in kwargs else 1
    # A rung that declines before any pass costs nothing. One whose raw moments a certificate
    # rejected made the pass first, and ``rejected.source`` names the rung that made it.
    made_a_pass = result is not None or getattr(kwargs.get("rejected"), "source", None) is not None
    if design is None or not made_a_pass:
        return 0.0
    return float(design.n) * design.p * (design.p + 1) * channels


def _lss_evaluation(first, args, kwargs, result):
    context, coefficients = args[0], args[1]
    return 2.0 * context.response.shape[0] * np.size(coefficients)


def _lss_geometry_at(score_position: int):
    def cost(first, args, kwargs, result):
        layout = args[0]
        score = args[score_position] if len(args) > score_position else kwargs["score_eta"]
        return float(np.shape(score)[0]) * layout.n_coefficients * (layout.n_coefficients + 1)

    return cost


def _signed_channels_pass(first, args, kwargs, result):
    n = _dims(first)[1]
    p = result[0].gram.shape[0] if result else 0
    return float(n) * p * (p + 1) * len(result)


def _column_sums_pass(first, args, kwargs, result):
    return 4.0 * kwargs["dm"].n * len(kwargs["columns"])


def _matvec_pass(first, args, kwargs, result):
    design = args[0]
    return 2.0 * design.n * design.p


def _no_flops(first, args, kwargs, result):
    return 0.0


@dataclass(frozen=True)
class _Target:
    owner: str  # "module" or "module:Class"
    name: str
    cost: Callable
    role: str = LIBRARY
    also: tuple[str, ...] = ()  # compiled twins of a scipy.linalg module, by short name
    input: str | None = None  # keyword whose array is hashed; default: the first array argument
    carriers: tuple[str, ...] = ()  # arguments left out of a call's identity (see TARGETS)

    @property
    def kind(self) -> str:
        module, _, cls = self.owner.partition(":")
        local = f"{cls}.{self.name}" if cls else self.name
        return local if module.startswith("superglm") else f"{module}.{self.name}"


def _library(owner, names_costs, also=()):
    return tuple(_Target(owner, name, cost, LIBRARY, also) for name, cost in names_costs)


_NUMPY = (
    ("cholesky", _cholesky),
    ("qr", _qr_at(1, "reduced")),
    ("eigh", _eigh_vectors),
    ("eigvalsh", _eigvalsh),
    ("svd", _svd),
    ("solve", _solve),
    ("inv", _inverse),
    ("lstsq", _svd),
    ("pinv", _svd),
    ("matrix_rank", _svd),
    ("slogdet", _lu),
    ("det", _lu),
)
_SCIPY = (
    ("cholesky", _cholesky),
    ("cho_factor", _cholesky),
    ("lu_factor", _lu),
    ("lu", _lu),
    ("qr", _qr_at(3, "full")),
    ("eigh", _eigh_scipy),
    ("eigvalsh", _eigvalsh),
    ("svd", _svd),
    ("svdvals", _svd),
    ("solve", _solve),
    ("inv", _inverse),
    ("lstsq", _svd),
    ("pinv", _svd),
    ("pinvh", _eigh_vectors),
    ("orth", _svd),
    ("qr_insert", _factor_update),
    ("qr_delete", _factor_update),
)
_LAPACK = (
    ("dsyequb", _equilibrate),
    ("dpotrf", _cholesky),
    ("dpstrf", _cholesky),
    ("dpotri", _inverse),
    ("dlauum", _triangular_inverse),
    ("dtrtri", _triangular_inverse),
    ("dgetrf", _lu),
    ("dgeqrf", _qr_factor_only),
    ("dgesdd", _svd),
    ("dgejsv", _svd),
    ("dsyevd", _eigh_lapack),
    ("dsyevr", _eigh_lapack),
)

_CENTERED = "superglm._group_matrix._group_matrix_centered"
_MODE_SCORE = "superglm.solvers.mode_score"
#: Stages of a fit, with no flops of their own.  Each shows the seconds it spent
#: outside the listed operations, so the table accounts for the whole fit.
PHASES = (
    ("superglm.dm_builder", "build_design_matrix"),
    ("superglm.reml.direct", "optimize_direct_reml"),
    ("superglm.reml.w_derivatives", "reml_w_correction"),
    ("superglm.solvers.irls_direct._fit", "fit_irls_direct"),
    ("superglm.solvers.mode_score", "penalized_mode_residual"),
    ("superglm.model.reml_finalize", "finalize_reml_fit"),
    ("superglm.distributional.predictor", "compile_predictors"),
    ("superglm.distributional.fit_state", "prepare_distributional_fit_state"),
    ("superglm.distributional.null_model", "fit_joint_null_model"),
    ("superglm.distributional.smoothing.loop", "fit_distributional_efs"),
    ("superglm.distributional.solver.solver", "_fit_dense_fixed_lambda_core"),
    ("superglm.distributional.solver.solver", "_certified_terminal_curvature"),
    ("superglm.distributional.solver.derivatives", "transform_natural_derivatives"),
)
_LSS_SOLVER = "superglm.distributional.solver.solver"
_LSS_ASSEMBLY = "superglm.distributional.solver.assembly"

#: Entry points the ledger wraps.  A fit that reaches a new expensive routine
#: gets it added here; ``test_work_ledger`` checks that every entry resolves.
#:
#: ``carriers`` names the arguments of a target that stay out of a call's identity: an object
#: that steers *how* a call computes (which accurate route serves it, a cache of what does not
#: depend on the weights) or receives something from it (counters, rejected moments), and so
#: differs from one call to the next while the call computes the same thing.  An object that can
#: change *what* is computed (a design, a context, a layout, a state handed in to be reused)
#: is not a carrier.  Decided per target from the code:
#:
#: * ``packed_centered_gram_rhs``: ``rejected`` is written, never read; ``state`` latches which
#:   rung served an earlier build, and every rung forms the same centred Gram.
#: * ``build_centered_system``: ``centering_state`` as above, ``profile`` is a counter dict.
#: * ``MatrixExecutionPlan.moments``: ``profile`` as above; ``_factors`` holds weight-free
#:   products of fixed design factors.
#: * ``_signed_moments_channels``: ``owner`` is a cache; its channels equal the no-owner ones bit
#:   for bit.
#: * No other pass has a carrier: ``dm``, contexts, layouts and ``prepared`` decide what is read.
TARGETS: tuple[_Target, ...] = (
    *_library("numpy.linalg", _NUMPY),
    *_library("scipy.linalg", _SCIPY),
    *_library("scipy.linalg.lapack", _LAPACK, also=("_flapack",)),
    *_library("scipy.linalg.blas", (("dsyrk", _syrk),), also=("_fblas",)),
    _Target("superglm.solvers.rank", "_leaf_qr", _qr_factor_only),
    _Target("superglm.solvers.rank", "decompose_gram", _no_flops, COMPOSITE),
    _Target("superglm.solvers.rank", "decompose_gram_if_authoritative", _no_flops, COMPOSITE),
    _Target("superglm.solvers.rank", "decompose_gram_deflated", _no_flops, COMPOSITE),
    _Target("superglm.solvers.rank", "decompose_factor", _no_flops, COMPOSITE),
    _Target(
        "superglm._group_matrix._group_matrix_execution:MatrixExecutionPlan",
        "moments",
        _moments_pass,
        PASS,
        carriers=("profile", "_factors"),
    ),
    *(
        _Target(_CENTERED, name, _gram_pass, PASS, input=key, carriers=carriers)
        for name, key, carriers in (
            ("centered_gram_rhs", "W", ()),
            ("packed_centered_gram_rhs", "W", ("state", "rejected")),
            ("anchor_support_centered_gram_rhs", "W", ()),
            ("centered_signed_grams", "weights", ()),
        )
    ),
    _Target(_LSS_SOLVER, "_evaluate_state_unmeasured", _lss_evaluation, PASS),
    _Target(_LSS_ASSEMBLY, "_assemble_dense_geometry_from_matrices", _lss_geometry_at(2), PASS),
    _Target(_LSS_ASSEMBLY, "assemble_grouped_geometry", _lss_geometry_at(1), PASS),
    _Target(
        "superglm._group_matrix._group_matrix_execution:MatrixExecutionPlan",
        "_signed_moments_channels",
        _signed_channels_pass,
        PASS,
        carriers=("owner",),
    ),
    _Target(_MODE_SCORE, "column_sums", _column_sums_pass, PASS, input="magnitudes"),
    _Target(_MODE_SCORE, "centred_matvec", _matvec_pass, PASS),
    *(_Target(module, name, _no_flops, COMPOSITE) for module, name in PHASES),
    _Target(
        "superglm.solvers.centered_system",
        "build_centered_system",
        _no_flops,
        COMPOSITE,
        carriers=("centering_state", "profile"),
    ),
    _Target("superglm.group_matrix:DesignMatrix", "matvec", _matvec_pass, PASS),
    _Target("superglm.group_matrix:DesignMatrix", "rmatvec", _matvec_pass, PASS),
)


@dataclass
class LedgerRow:
    """What one operation did at one call site."""

    operation: str
    caller: str
    via: str
    count: int = 0
    repeated: int = 0
    update_candidates: int = 0
    seconds: float = 0.0
    flops: float = 0.0
    largest_shape: tuple[int, ...] = ()
    untracked: int = 0
    uncounted: int = 0  # calls with an argument that cannot be identified: never a repeat

    def as_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "caller": self.caller,
            "via": self.via,
            "count": self.count,
            "repeated": self.repeated,
            "update_candidates": self.update_candidates,
            "seconds": self.seconds,
            "flops": self.flops,
            "largest_shape": list(self.largest_shape),
            "untracked": self.untracked,
            "uncounted": self.uncounted,
        }


class _Objects:
    """Numbers the objects a recorded call receives, in order of first sight, without their addresses.

    A number belongs to one live object and is never issued twice: the weak reference
    forgets the entry when the object dies, so a later object gets a new number whatever
    address it lands on.  ``id`` only picks a bucket; objects are told apart with ``is``,
    so buckets that collide change no number.
    """

    def __init__(self) -> None:
        self._buckets: dict[int, list[tuple[weakref.ref, int]]] = {}
        self._issued = 0
        self._lock = threading.RLock()  # a weakref callback can run inside ``number``

    def number(self, obj: object) -> int | None:
        """The object's number, or ``None`` if it cannot be weakly referenced."""
        key = id(obj)
        with self._lock:
            for ref, number in tuple(self._buckets.get(key, ())):
                if ref() is obj:
                    return number
            try:
                ref = weakref.ref(obj, functools.partial(self._forget, key))
            except TypeError:
                return None
            self._issued += 1
            self._buckets.setdefault(key, []).append((ref, self._issued))
            return self._issued

    def _forget(self, key: int, dead: weakref.ref) -> None:
        with self._lock:
            bucket = [entry for entry in self._buckets.get(key, ()) if entry[0] is not dead]
            if bucket:
                self._buckets[key] = bucket
            else:
                self._buckets.pop(key, None)

    def clear(self) -> None:
        with self._lock:
            self._buckets.clear()


@dataclass
class _Frame:
    child_seconds: float = 0.0


@dataclass
class WorkLedger:
    """The record of one ``work_ledger()`` block."""

    elapsed: float = 0.0
    bookkeeping: float = 0.0  # seconds spent hashing and recording, summed over threads
    main_bookkeeping: float = 0.0  # the part spent on the thread that opened the block
    skipped: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)  # ledger faults; the fit ran regardless
    _rows: dict[tuple[str, str], LedgerRow] = field(default_factory=dict, repr=False)
    _seen: dict[str, dict[bytes, None]] = field(default_factory=dict, repr=False)
    _last: dict[tuple, np.ndarray] = field(default_factory=dict, repr=False)
    _last_bytes: int = field(default=0, repr=False)
    _objects: _Objects = field(default_factory=_Objects, repr=False)
    _owner: int = field(default=0, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def rows(self) -> list[LedgerRow]:
        """Rows ranked by the seconds each took on its own, then by estimated flops."""
        return sorted(self._rows.values(), key=lambda r: (-r.seconds, -r.flops))

    def total_flops(self) -> float:
        return sum(row.flops for row in self._rows.values())

    def find(self, operation: str) -> list[LedgerRow]:
        """Rows for one operation, e.g. ``"numpy.linalg.solve"``."""
        return [row for row in self.rows() if row.operation == operation]

    def count(self, operation: str) -> int:
        return sum(row.count for row in self.find(operation))

    def flagged(self) -> list[tuple[float, LedgerRow]]:
        """Rows with a repeat or update flag, with the seconds those calls took (an estimate).

        The estimate takes every call of a row to cost the same.
        """
        found = [
            (row.seconds * (row.repeated + row.update_candidates) / row.count, row)
            for row in self._rows.values()
            if row.repeated + row.update_candidates
        ]
        return sorted(found, key=lambda pair: -pair[0])

    def as_dict(self) -> dict[str, Any]:
        return {
            "elapsed_seconds": self.elapsed,
            "total_flops": self.total_flops(),
            "rows": [row.as_dict() for row in self.rows()],
        }

    def report(self, top: int = 25) -> str:
        """A table of the most expensive operations.

        ``repeat`` counts calls whose input an earlier call of the same
        operation already had; ``update`` counts calls whose input differs from
        the previous call at the same place by one row or column, where
        updating the earlier result would cost far less than redoing it.
        Seconds are summed over threads, so a share can pass 100%.  A row with
        no flops is a stage of the fit: its seconds leave out the listed
        operations called inside it.
        """
        total_flops = self.total_flops() or 1.0
        elapsed = max(self.elapsed - self.main_bookkeeping, 1e-9)
        lines = [
            f"{'operation':<34}{'called from':<46}{'count':>7}{'repeat':>8}{'update':>8}"
            f"{'largest input':>16}{'Gflop':>10}{'flop %':>8}{'time %':>8}"
        ]
        for row in self.rows()[:top]:
            shape = "x".join(str(d) for d in row.largest_shape)
            lines.append(
                f"{row.operation[:33]:<34}{row.caller[:45]:<46}{row.count:>7}{row.repeated:>8}"
                f"{row.update_candidates:>8}{shape:>16}{row.flops / 1e9:>10.2f}"
                f"{100 * row.flops / total_flops:>8.1f}{100 * row.seconds / elapsed:>8.1f}"
            )
        flagged = self.flagged()[:top]
        if flagged:
            lines += [
                "",
                "flagged calls, by estimated seconds they cost (repeat + update share of the row)",
            ]
            for seconds, row in flagged:
                lines.append(
                    f"{row.operation[:33]:<34}{row.caller[:45]:<46}{row.count:>7}{row.repeated:>8}"
                    f"{row.update_candidates:>8}{seconds:>10.3f} s{100 * seconds / elapsed:>7.1f}%"
                )
        listed = sum(row.seconds for row in self._rows.values())
        lines.append(
            f"fit {elapsed:.2f} s (ledger bookkeeping {self.bookkeeping:.2f} s, "
            f"{self.main_bookkeeping:.2f} s of it on the main thread, not counted); "
            f"listed operations {listed:.2f} s; estimated {total_flops / 1e9:.1f} Gflop"
        )
        return "\n".join(lines)

    # -- recording ---------------------------------------------------------

    def _record(self, target, prepared, result, seconds):
        first, cost_input, tag, caller, via, where, uncounted = prepared
        shape = tuple(first.shape) if first is not None else ()
        flops = target.cost(first, *cost_input, result)
        digest, snapshot, oversize = tag
        site = (target.kind, caller)
        place = (target.kind, *where)
        with self._lock:
            row = self._rows.get(site)
            if row is None:
                row = self._rows[site] = LedgerRow(target.kind, caller, via)
            row.count += 1
            row.seconds += seconds
            row.flops += flops
            row.uncounted += uncounted
            if np.prod(shape, dtype=float) >= np.prod(row.largest_shape, dtype=float):
                row.largest_shape = shape
            if digest is None:
                return
            seen = self._seen.setdefault(target.kind, {})
            previous = self._last.get(place)
            if digest in seen:
                row.repeated += 1
            elif previous is not None and snapshot is not None:
                row.update_candidates += _differs_by_one_line(previous, snapshot)
            row.untracked += oversize
            self._keep(place, snapshot)
            seen[digest] = None
            if len(seen) > _DIGESTS_PER_OPERATION:
                del seen[next(iter(seen))]

    def _release_inputs(self) -> None:
        """Drop the copies and digests; the rows stay."""
        self._last.clear()
        self._last_bytes = 0
        self._seen.clear()
        self._objects.clear()

    def _keep(self, site, snapshot) -> None:
        old = self._last.pop(site, None)
        if old is not None:
            self._last_bytes -= old.nbytes
        if snapshot is None:
            return
        while self._last and self._last_bytes + snapshot.nbytes > _INPUT_BYTES:
            oldest = next(iter(self._last))
            self._last_bytes -= self._last.pop(oldest).nbytes
        self._last[site] = snapshot
        self._last_bytes += snapshot.nbytes


def _on_one_cross(rows: np.ndarray, cols: np.ndarray) -> bool:
    """Whether every changed entry lies in one row, one column or one row plus its column."""
    for line in (rows[0], cols[0]):
        if np.all((rows == line) | (cols == line)):
            return True
    return False


def _first_mismatch(big: np.ndarray, small: np.ndarray, axis: int) -> int:
    """First index along ``axis`` where ``big`` and ``small`` stop agreeing."""
    limit = small.shape[axis]
    window = big[:limit] if axis == 0 else big[:, :limit]
    unequal = window != small
    lines = unequal.any(axis=1 - axis)
    return int(np.argmax(lines)) if lines.any() else limit


def _differs_by_one_line(previous: np.ndarray, current: np.ndarray) -> bool:
    """Whether two matrices differ by one row/column, or by one bordering row and column."""
    if (
        previous.ndim != 2
        or current.ndim != 2
        or min(*previous.shape, *current.shape) < _MIN_COMPARED_DIM
    ):
        return False
    d_rows = current.shape[0] - previous.shape[0]
    d_cols = current.shape[1] - previous.shape[1]
    if (d_rows, d_cols) == (0, 0):
        rows, cols = np.nonzero(previous != current)
        return rows.size > 0 and _on_one_cross(rows, cols)
    if abs(d_rows) > 1 or abs(d_cols) > 1 or d_rows * d_cols < 0:
        return False
    big, small = (current, previous) if d_rows + d_cols > 0 else (previous, current)
    bordered = [axis for axis, d in enumerate((d_rows, d_cols)) if d]
    if len(bordered) == 2:
        lead = min(small.shape)
        unequal = big[:lead, :lead] != small[:lead, :lead]
        # Rows and columns before a deleted line agree whatever the diagonal holds, so the
        # first index whose leading principal block differs is the deleted one.
        lines = np.tril(unequal).any(axis=1) | np.triu(unequal).any(axis=0)
        index = int(np.argmax(lines)) if lines.any() else lead
        return index < min(big.shape) and np.array_equal(
            np.delete(np.delete(big, index, axis=0), index, axis=1), small
        )
    axis = bordered[0]
    index = _first_mismatch(big, small, axis)
    return np.array_equal(np.delete(big, index, axis=axis), small)


def _fingerprint(arrays, tokens, first) -> tuple[bytes | None, np.ndarray | None, int]:
    """Digest of every input, plus a private copy of ``first`` for update detection."""
    if not arrays:
        return None, None, 0
    hasher = hashlib.blake2b(digest_size=_HASH_BYTES)
    hasher.update("|".join(tokens).encode())
    for label, array in arrays:
        data = np.ascontiguousarray(array)
        hasher.update(f"{label}{data.shape}{data.dtype.str}".encode())
        hasher.update(data.reshape(-1).view(np.uint8))
    if first is None or first.ndim != 2:
        return hasher.digest(), None, 0
    if first.nbytes > _INPUT_BYTES // 4:
        return hasher.digest(), None, 1
    return hasher.digest(), first.copy(), 0


_THIS_FILE = __file__
_LIBRARY_PACKAGES = ("numpy", "scipy")


def _callers() -> tuple[str, str, tuple[str, int]]:
    """The nearest two ``superglm`` (else nearest non-library) functions above the wrapper.

    Also the file and line of the nearest one: the call site the update flag compares within.
    """
    frame = sys._getframe(2)
    found: list[str] = []
    where = None
    fallback = None
    while frame is not None and len(found) < 2:
        filename = frame.f_code.co_filename
        module = frame.f_globals.get("__name__", "")
        label = f"{module.removeprefix('superglm.')}:{frame.f_code.co_name}"
        if module.startswith("superglm") and filename != _THIS_FILE:
            if not found or found[-1] != label:
                found.append(label)
                where = where or (filename, frame.f_lineno)
        elif (
            fallback is None
            and filename != _THIS_FILE
            and module.partition(".")[0] not in _LIBRARY_PACKAGES
        ):
            fallback = (label, (filename, frame.f_lineno))
        frame = frame.f_back
    if found:
        return found[0], found[1] if len(found) > 1 else "", where
    label, where = fallback or ("<unknown>", ("", 0))
    return label, "", where


class _State(threading.local):
    def __init__(self) -> None:
        self.stack: list[_Frame] = []
        self.hidden = 0


_ACTIVE: WorkLedger | None = None
_STATE = _State()


_BY_VALUE = (bool, int, float, complex, str, bytes, type(None), slice, range, type(Ellipsis))
_NESTING = 3  # levels of lists and tuples read; a container deeper than that is not identified


def _inputs(pairs, named: Any = None, objects: _Objects | None = None, carriers=()):
    """``(arrays, tokens, first, identified)`` from ``(label, value)`` pairs.

    Arrays are labelled; every other value gives a token.  A list or tuple contributes its items,
    to ``_NESTING`` levels.  The label (a position or a keyword) is part of the digest, so the same
    value under another keyword is another input; an argument named in ``carriers`` is left out.
    Numbers, strings and the other plain values (``mode="r"`` is a different operation), and NumPy
    scalars (by dtype and value), enter by value; any other object by its number in ``objects``.
    ``identified`` is false when a value is none of these (a ``dict``, a ``set``, a slotted object
    that cannot be weakly referenced): no token tells it from another, so the call cannot be
    compared.  ``first`` is the array update detection compares: ``named`` when given, else the
    first array.
    """
    objects = objects if objects is not None else _Objects()
    arrays: list[tuple[str, np.ndarray]] = []
    tokens: list[str] = []
    identified = True

    def read(tag: str, item: Any, depth: int) -> None:
        nonlocal identified
        if isinstance(item, np.ndarray):
            arrays.append((tag, item))
        elif isinstance(item, (list, tuple)) and depth < _NESTING:
            for j, part in enumerate(item):
                read(f"{tag}[{j}]", part, depth + 1)
        elif isinstance(item, np.generic):
            tokens.append(f"{tag}={item.dtype.str}:{item.item()!r}")
        elif isinstance(item, _BY_VALUE):
            tokens.append(f"{tag}={item!r}")
        elif (number := objects.number(item)) is not None:
            tokens.append(f"{tag}={type(item).__name__}#{number}")
        else:
            identified = False

    for label, value in pairs:
        if label not in carriers:
            read(str(label), value, 0)
    if isinstance(named, (list, tuple)) and named:
        named = named[0]
    first = named if isinstance(named, np.ndarray) else (arrays[0][1] if arrays else None)
    return arrays, tokens, first, identified


def _prepare(ledger: WorkLedger, target: _Target, signature, args, kwargs):
    """What one call needs recorded, read before the call (which may overwrite its inputs)."""
    if signature is None:
        cost_input = (args, kwargs)
        pairs, named = [*enumerate(args), *kwargs.items()], None
    else:
        bound = signature.bind_partial(*args, **kwargs).arguments
        cost_input = ((), bound)
        pairs, named = bound.items(), bound.get(target.input)
    arrays, tokens, first, identified = _inputs(pairs, named, ledger._objects, target.carriers)
    # An input that cannot be identified is never compared, so it is never a repeat or an update.
    tag = _fingerprint(arrays, tokens, first) if identified else (None, None, 0)
    caller, via, where = _callers()
    return first, cost_input, tag, caller, via, where, bool(arrays) and not identified


def _wrap(target: _Target, original):
    signature = inspect.signature(original) if target.input or target.carriers else None
    hides = target.role != COMPOSITE

    @functools.wraps(original)
    def wrapper(*args, **kwargs):
        ledger, state = _ACTIVE, _STATE
        if ledger is None or state.hidden:
            return original(*args, **kwargs)
        began = time.perf_counter()
        try:
            prepared = _prepare(ledger, target, signature, args, kwargs)
        except Exception as error:  # a ledger fault must never change the fit
            ledger.errors.append(f"{target.kind}: {error!r}")
            return original(*args, **kwargs)
        frame = _Frame()
        state.stack.append(frame)
        state.hidden += hides
        result = None
        started = time.perf_counter()
        preparing = started - began
        try:
            result = original(*args, **kwargs)
            return result
        finally:
            elapsed = time.perf_counter() - started
            state.hidden -= hides
            state.stack.pop()
            if state.stack:
                state.stack[-1].child_seconds += elapsed
            recording = time.perf_counter()
            try:
                ledger._record(target, prepared, result, elapsed - frame.child_seconds)
            except Exception as error:
                ledger.errors.append(f"{target.kind}: {error!r}")
            spent = preparing + time.perf_counter() - recording
            with ledger._lock:
                ledger.bookkeeping += spent
                if threading.get_ident() == ledger._owner:
                    ledger.main_bookkeeping += spent
            if state.stack:
                state.stack[-1].child_seconds += spent

    return wrapper


def _resolve(owner: str):
    module_name, _, class_name = owner.partition(":")
    holder = importlib.import_module(module_name)
    return getattr(holder, class_name) if class_name else holder


def _get_funcs_memos() -> list[tuple[str, dict]]:
    """SciPy's lookup caches, which hold the routines ``get_lapack_funcs`` and ``get_blas_funcs`` found."""
    found = []
    for name in ("get_lapack_funcs", "get_blas_funcs"):
        memo = getattr(getattr(scipy.linalg, name), "memo", None)
        found.append((name, memo if isinstance(memo, dict) else None))
    return found


def _restore_strays(wrappers: dict[int, Any]) -> None:
    """Put the original back wherever a loaded module still holds a wrapper.

    A module first imported while the block was open binds the wrapper by ``from ... import``;
    it was not in the snapshot taken on entry.
    """
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for key, value in list(namespace.items()):
            original = wrappers.get(id(value))
            if original is not None and value is not original:
                namespace[key] = original


@contextmanager
def work_ledger() -> Iterator[WorkLedger]:
    """Record the expensive work of every fit run inside the block.

    On exit every replaced entry point is back, SciPy's lookup caches hold what they held on
    entry, and the ledger has dropped the input copies it kept.
    """
    global _ACTIVE
    if _ACTIVE is not None:
        raise RuntimeError("a work ledger is already recording; nest no ledgers")
    ledger = WorkLedger()
    ledger._owner = threading.get_ident()
    undo: list[tuple[Any, str, Any]] = []
    wrappers: dict[int, Any] = {}
    keep_alive: list[Any] = []  # keeps each wrapper's id from being reused
    memos = _get_funcs_memos()
    saved_memos = [(memo, dict(memo)) for _, memo in memos if memo is not None]
    ledger.skipped += [f"scipy.linalg.{name}.memo" for name, memo in memos if memo is None]
    superglm_modules = [
        module
        for name, module in list(sys.modules.items())
        if name.startswith("superglm") and name != __name__ and module is not None
    ]
    try:
        # A warm cache would hand back the original routines; a cold one is filled with wrappers.
        for memo, _ in saved_memos:
            memo.clear()
        for target in TARGETS:
            try:
                holder = _resolve(target.owner)
                original = (
                    holder.__dict__[target.name]
                    if isinstance(holder, type)
                    else getattr(holder, target.name)
                )
            except (ImportError, AttributeError, KeyError):
                ledger.skipped.append(target.kind)
                continue
            wrapper = _wrap(target, original)
            wrappers[id(wrapper)] = original
            keep_alive.append(wrapper)
            places = [(holder, target.name)]
            for name in target.also:
                twin = importlib.import_module("scipy.linalg." + name)
                if getattr(twin, target.name, None) is original:
                    places.append((twin, target.name))
            if not isinstance(holder, type):
                places += [
                    (module, key)
                    for module in superglm_modules
                    for key, value in list(vars(module).items())
                    if value is original
                ]
            for place, name in places:
                undo.append((place, name, original))
                setattr(place, name, wrapper)
        _ACTIVE = ledger
        started = time.perf_counter()
        try:
            yield ledger
        finally:
            ledger.elapsed = time.perf_counter() - started
    finally:
        _ACTIVE = None
        for place, name, original in reversed(undo):
            setattr(place, name, original)
        _restore_strays(wrappers)
        for memo, before in saved_memos:
            memo.clear()
            memo.update(before)
        ledger._release_inputs()
