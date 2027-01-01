"""One growing space of pair coefficients: its row vectors, their images and its small matrices.

Pair coefficients are ``u = Z' W^(1/2) B c``: ``PairSpace`` stores the row vectors ``B`` and their
images ``I = M B``, ``M = W^(1/2) Z Z' W^(1/2)``, one block of kernel products each time it grows.
The REML profile of the fit kept to the space is in ``projected``.

Method: the space is grown by the residuals of the fit and of one more regression for each random
probe, with the parameters re-chosen inside the space as it grows. That is the generalised Krylov
subspace method of Lampe, Reichel and Voss (2012, *Linear Algebra Appl.* 436(7), 2845-2865). At
fixed smoothing it is block conjugate gradients from ``[Z'Qy, C z_1, ..., C z_m]``, whose probe
columns do the work of a randomised preconditioner at every shrinkage at once (Chen, Huber, Lin and
Zaid 2025, arXiv:2501.18717, Theorem 3.3). Nothing relies on the basis being orthogonal: residuals
and the small matrices are formed from the stored vectors, so a direction left out of a block stays
in the next residual.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.block_ops import BLOCK
from superglm.all_pairs.named import NamedDesign
from superglm.all_pairs.passes import Threads, aligned_blocks

#: Rows taken at a time, so that a chunk stays in a core's own cache: 512 to 4,096 rows took the same.
#: A residual is formed in single precision, 30 ms against 49 with 100,000 rows and 168 vectors. The
#: small matrices are not: theirs would take 15 ms and not 39, but errors of 5e-8 moved the shrinkage
#: by 2e-6 when the rows were shuffled, and lost "no pairs" where it is right.
_CHUNK = 2048
#: Rows in one thread's piece of a pass. The rounding of a sum follows it, so it is not a setting.
_PIECE = 8192
#: Directions of the space whose scaled eigenvalue is a smaller share of the largest are left out of
#: the projected fit: single-precision images carry a rounding of 2**-24, about 6e-8.
SPACE_FLOOR = 1e-7


def _chunks(rows: slice) -> Iterator[slice]:
    for start in range(rows.start, rows.stop, _CHUNK):
        yield slice(start, min(start + _CHUNK, rows.stop))


class PairSpace:
    """Row vectors ``B``, their images ``M B`` in single precision, and their small Gram matrices.

    ``targets`` are the weighted responses ``W^(1/2) [y, Z z_1, ..., Z z_m]``. ``products`` counts
    the vectors passed to the kernel.
    """

    def __init__(
        self, kernel, named: NamedDesign, gram, root, targets, capacity: int, threads: Threads
    ):
        rows, width = targets.shape
        self.kernel, self.named, self.gram, self.root = kernel, named, gram, root
        self.targets = np.asarray(targets, dtype=np.float32, order="F")
        self.target_squares = np.einsum("ij,ij->j", targets, targets)
        self.named_targets = named.gather(root[:, None] * targets)
        self.capacity, self.size, self.products = capacity, 0, 0
        self.starts: list[int] = []  # where each block begins
        self.kept = 0  # one when the first of them is a compressed space, not a block
        self._threads = threads
        self._basis = np.empty((rows, capacity), dtype=np.float32, order="F")
        self._images = np.empty((rows, capacity), dtype=np.float32, order="F")
        self._inner = np.zeros((capacity, capacity))  # B' M B
        self._outer = np.zeros((capacity, capacity))
        self._cross = np.zeros((named.size, capacity))
        self._right = np.zeros((capacity, width))

    @property
    def inner(self) -> NDArray:
        """``B' M B``."""
        return self._inner[: self.size, : self.size]

    @property
    def outer(self) -> NDArray:
        """``(M B)' (M B)``."""
        return self._outer[: self.size, : self.size]

    @property
    def cross(self) -> NDArray:
        """``X' W^(1/2) M B``."""
        return self._cross[:, : self.size]

    @property
    def right(self) -> NDArray:
        """``(M B)' targets``."""
        return self._right[: self.size]

    def _pass(self, job: Callable[[slice], tuple]) -> list:
        """``job`` for every chunk of the rows, and the sums of the arrays it returns."""

        def piece(rows):
            return _summed(job(at) for at in _chunks(rows))

        rows = len(self.root)
        pieces = [slice(i, min(i + _PIECE, rows)) for i in range(0, rows, _PIECE)]
        return _summed(self._threads.each(piece, pieces))

    def product(self, rows: NDArray) -> NDArray:
        """``Z Z' rows``, counted."""
        self.products += rows.shape[1]
        return self.kernel.product(rows)

    def images(self, rest: NDArray, turn: NDArray, core: NDArray | None) -> NDArray:
        """``Z Z' W^(1/2) [core, rest turn]``, counted; ``core`` may be left out."""
        first = 0 if core is None else 1
        width = first + turn.shape[1]
        # A block of 16 on cache lines is one the kernel need not copy; zeros cost it nothing.
        sent = aligned_blocks(len(rest)) if width <= BLOCK else np.empty((len(rest), width))

        def fill(at):
            if core is not None:
                sent[at, 0] = core[at]
            sent[at, first:width] = rest[at] @ turn
            sent[at, width:] = 0.0
            sent[at] *= self.root[at, None]
            return ()

        self._pass(fill)
        self.products += width
        return self.kernel.product(sent)[:, :width]

    def grow(self, rest: NDArray, turn: NDArray, values: NDArray) -> None:
        """Append the row vectors ``b = rest turn``, given ``values = Z Z' W^(1/2) b``."""
        old, width = self.size, turn.shape[1]
        new = old + width
        weighted = np.empty((len(rest), width))

        def add(at):
            root = self.root[at, None]
            self._basis[at, old:new] = rest[at] @ turn
            self._images[at, old:new] = root * values[at]
            stored = self._images[at, :new].astype(np.float64)
            fresh = stored[:, old:]
            weighted[at] = root * fresh
            # (M B)' [b, M b]: its first half is B'M b, M being symmetric.
            both = stored.T @ np.hstack([self._basis[at, old:new].astype(np.float64), fresh])
            return both, fresh.T @ self.targets[at]

        both, right = self._pass(add)
        for small, part in ((self._inner, both[:, :width]), (self._outer, both[:, width:])):
            small[:new, old:new], small[old:new, :old] = part, part[:old].T
            small[old:new, old:new] = (part[old:] + part[old:].T) / 2.0
        self._right[old:new] = right
        self._cross[:, old:new] = self.named.gather(weighted)
        self.starts.append(old)
        self.size = new

    def residual(self, named: NDArray, pairs: NDArray, shrinkage: float) -> tuple[NDArray, NDArray]:
        """``targets - W^(1/2) X b - M B c - lam B c``, a column for each target, and its Gram matrix.

        The pair coefficients' own residual is ``Z' W^(1/2)`` times this. It is good to single
        precision, which picks directions; ``regression.true_fit`` has the fit's true one.
        """
        out, held = self.named.multiply(named), len(pairs)
        image_share, basis_share = (v.astype(np.float32) for v in (pairs, shrinkage * pairs))

        def take(at):
            part = self.targets[at] - self.root[at, None] * out[at]
            if held:
                part -= self._images[at, :held] @ image_share
                part -= self._basis[at, :held] @ basis_share
            out[at] = part
            return (part.T @ part,)

        (squares,) = self._pass(take)
        return out, squares

    def combine(self, pairs: NDArray) -> tuple[NDArray, NDArray]:
        """``B c`` and its image ``M B c`` for one vector of coordinates."""
        out, image = np.empty(len(self.root)), np.empty(len(self.root))

        def fill(at):
            out[at] = self._basis[at, : self.size].astype(np.float64) @ pairs
            image[at] = self._images[at, : self.size].astype(np.float64) @ pairs
            return ()

        self._pass(fill)
        return out, image

    def against(self, rows: NDArray) -> NDArray:
        """``(M B)' rows`` for one row vector."""

        def gathered(at):
            return (self._images[at, : self.size].astype(np.float64).T @ rows[at],)

        return self._pass(gathered)[0]

    def spread(self, named: NDArray, pairs: NDArray) -> float:
        """Weighted sum of squares of the fitted values of coefficients ``b`` and coordinates ``c``."""
        cross = 2.0 * named @ (self.cross @ pairs)
        own = pairs @ self.outer @ pairs
        return max(float(named @ self.gram @ named + cross + own), 0.0)

    def gains(self, outer: NDArray, right: NDArray, shrinkage: float) -> NDArray:
        """What each block took off every target's penalised loss, (blocks, targets).

        ``outer`` and ``right`` are the space's with the named terms taken off
        (``projected.Eliminated``). Blocks from before the last compression are not among them. A
        block Cholesky factorisation of the projected normal equations: its leading blocks factor
        the equations of every earlier space. Directions that ``M`` annihilates are skipped.
        """
        k, width = right.shape
        inner = outer + shrinkage * self.inner
        spread = np.sqrt(np.maximum(np.diag(inner), SPACE_FLOOR * np.diag(inner).max()))
        inner, right = inner / spread / spread[:, None], right / spread[:, None]
        upper, part, out = np.zeros((0, k)), np.zeros((0, width)), []
        for start, stop in zip(self.starts, [*self.starts[1:], k], strict=True):
            at = slice(start, stop)
            rest = inner[at] - upper[:, at].T @ upper
            values, vectors = np.linalg.eigh(rest[:, at])
            kept = values > SPACE_FLOOR
            turn = (vectors[:, kept] / np.sqrt(values[kept])).T
            fresh = turn @ (right[at] - upper[:, at].T @ part)
            upper, part = np.vstack([upper, turn @ rest]), np.vstack([part, fresh])
            out.append(np.sum(fresh**2, axis=0))
        return np.array(out)[self.kept :]

    def compress(self, keep: NDArray) -> float:
        """Replace the space by its combinations ``B keep``, in place and without a product.

        ``keep`` has orthonormal pair coefficients. They are scaled to the size of the vectors
        replaced, and the scale is returned.
        """
        old, new = self.size, keep.shape[1]
        scale = float(np.sqrt(np.diag(self.inner).max()))
        keep = keep * scale

        def turn(at):
            for store in (self._basis, self._images):
                store[at, :new] = store[at, :old].astype(np.float64) @ keep
            return ()

        self._pass(turn)
        for small in (self._inner, self._outer):
            small[:new, :new] = keep.T @ small[:old, :old] @ keep
        self._right[:new] = keep.T @ self.right
        self._cross[:, :new] = self.cross @ keep
        self.starts, self.size, self.kept = [0], new, 1
        return scale

    def whiten(self) -> NDArray:
        """Basis coordinates of orthonormal pair coefficients that span the space."""
        own = np.diag(self.inner)
        spread = np.sqrt(np.where(own > SPACE_FLOOR * own.max(initial=0.0), own, np.inf))
        values, vectors = np.linalg.eigh(self.inner / spread / spread[:, None])
        kept = values > SPACE_FLOOR * values.max(initial=0.0)
        return vectors[:, kept] / spread[:, None] / np.sqrt(values[kept])


def _summed(parts) -> list:
    """The parts' arrays added up, in order."""
    total: list = []
    for part in parts:
        if not total:
            total = [np.array(array, dtype=np.float64) for array in part]
            continue
        for whole, array in zip(total, part, strict=True):
            whole += array
    return total
