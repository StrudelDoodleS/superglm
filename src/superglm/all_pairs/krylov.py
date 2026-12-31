"""One growing space of pair coefficients, and the REML profile of the fit kept to it.

Pair coefficients are ``u = Z' W^(1/2) B c``: ``PairSpace`` stores the row vectors ``B`` and their
images ``I = M B``, ``M = W^(1/2) Z Z' W^(1/2)``, one block of kernel products each time it grows.
``ProjectedProfile`` is the exact fit with ``u`` kept to that space. It needs only small matrices,
so it is available at any smoothing of the named terms and any shrinkage without a further product.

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

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from numpy.typing import NDArray

from superglm.all_pairs.named import NamedDesign, Smoothing, SmoothingPoint
from superglm.all_pairs.profile import Point

#: Rows converted to double precision at a time, so that a chunk stays in a core's own cache. With
#: 100,000 rows and 96 vectors, 512 to 4,096 rows took 24 ms, 8,192 took 30 and 32,768 took 37.
_CHUNK = 2048
#: Directions of the space whose scaled eigenvalue is a smaller share of the largest are left out of
#: the projected fit: single-precision images carry a rounding of 2**-24, about 6e-8.
SPACE_FLOOR = 1e-7


class PairSpace:
    """Row vectors ``B``, their images ``M B`` in single precision, and their small Gram matrices.

    ``targets`` are the weighted responses ``W^(1/2) [y, Z z_1, ..., Z z_m]``. ``products`` counts
    the vectors passed to the kernel.
    """

    def __init__(self, kernel, named: NamedDesign, gram, root, targets: NDArray, capacity: int):
        rows, width = targets.shape
        self.kernel, self.named, self.gram, self.root = kernel, named, gram, root
        self.targets = np.asarray(targets, dtype=np.float32, order="F")
        self.target_squares = np.einsum("ij,ij->j", targets, targets)
        self.named_targets = named.gather(root[:, None] * targets)
        self.capacity, self.size, self.products = capacity, 0, 0
        self.starts: list[int] = []  # where each block begins
        self.kept = 0  # one when the first of them is a compressed space, not a block
        self._basis = np.empty((rows, capacity), dtype=np.float32, order="F")
        self._images = np.empty((rows, capacity), dtype=np.float32, order="F")
        self._inner = np.zeros((capacity, capacity))  # B' M B
        self._outer = np.zeros((capacity, capacity))  # (M B)' (M B)
        self._named = np.zeros((named.size, capacity))  # X' W^(1/2) M B
        self._right = np.zeros((capacity, width))  # (M B)' targets

    def product(self, rows: NDArray) -> NDArray:
        """``Z Z' rows``, counted."""
        self.products += rows.shape[1]
        return self.kernel.product(np.ascontiguousarray(rows))

    def grow(self, directions: NDArray, images: NDArray) -> None:
        """Append row vectors and their images under ``M``."""
        old, new = self.size, self.size + directions.shape[1]
        self._basis[:, old:new] = directions
        self._images[:, old:new] = images
        width = new - old
        both = np.zeros((new, 2 * width))  # (M B)' [b, M b]; its first half is B'M b, M symmetric
        right = np.zeros((width, self.targets.shape[1]))
        for start in range(0, len(images), _CHUNK):
            at = slice(start, start + _CHUNK)
            stored = self._images[at, :new].astype(np.float64)
            fresh = stored[:, old:]
            both += stored.T @ np.hstack([self._basis[at, old:new].astype(np.float64), fresh])
            right += fresh.T @ self.targets[at]
        for small, part in ((self._inner, both[:, :width]), (self._outer, both[:, width:])):
            small[:new, old:new], small[old:new, :old] = part, part[:old].T
            small[old:new, old:new] = (part[old:] + part[old:].T) / 2.0
        self._right[old:new] = right
        self._named[:, old:new] = self.named.gather(self.root[:, None] * self._images[:, old:new])
        self.starts.append(old)
        self.size = new

    def residual(self, named: NDArray, pairs: NDArray, shrinkage: float) -> NDArray:
        """``targets - W^(1/2) X b - M B c - lam B c``, a column for each target.

        The pair coefficients' own residual is ``Z' W^(1/2)`` times this.
        """
        out = -self.root[:, None] * self.named.multiply(named)
        for start in range(0, len(out), _CHUNK):
            at = slice(start, start + _CHUNK)
            out[at] += self.targets[at]
            if len(pairs):
                out[at] -= self._images[at, : len(pairs)].astype(np.float64) @ pairs
                out[at] -= self._basis[at, : len(pairs)].astype(np.float64) @ (shrinkage * pairs)
        return out

    def combine(self, pairs: NDArray) -> tuple[NDArray, NDArray]:
        """``B c`` and its image ``M B c`` for one vector of coordinates."""
        out, image = np.empty(len(self.root)), np.empty(len(self.root))
        for start in range(0, len(out), _CHUNK):
            at = slice(start, start + _CHUNK)
            out[at] = self._basis[at, : self.size].astype(np.float64) @ pairs
            image[at] = self._images[at, : self.size].astype(np.float64) @ pairs
        return out, image

    def against(self, rows: NDArray) -> NDArray:
        """``(M B)' rows`` for one row vector."""
        out = np.zeros(self.size)
        for start in range(0, len(rows), _CHUNK):
            at = slice(start, start + _CHUNK)
            out += self._images[at, : self.size].astype(np.float64).T @ rows[at]
        return out

    def spread(self, named: NDArray, pairs: NDArray) -> float:
        """Weighted sum of squares of the fitted values of coefficients ``b`` and coordinates ``c``."""
        k = self.size
        cross = 2.0 * named @ (self._named[:, :k] @ pairs)
        own = pairs @ self._outer[:k, :k] @ pairs
        return max(float(named @ self.gram @ named + cross + own), 0.0)

    def gains(self, fixed: SmoothingPoint, shrinkage: float) -> NDArray:
        """What each block took off every target's penalised loss, (blocks, targets).

        Blocks from before the last compression are not among them. A block Cholesky factorisation of the projected normal equations: its leading blocks factor
        the equations of every earlier space. Directions that ``M`` annihilates are skipped.
        """
        k, width = self.size, self._right.shape[1]
        named = self._named[:, :k]
        half = fixed.solve(named)
        inner = self._outer[:k, :k] - named.T @ half + shrinkage * self._inner[:k, :k]
        right = self._right[:k] - half.T @ self.named_targets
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
        scale = float(np.sqrt(np.diag(self._inner)[:old].max()))
        keep = keep * scale
        for start in range(0, len(self.root), _CHUNK):
            at = slice(start, start + _CHUNK)
            for store in (self._basis, self._images):
                store[at, :new] = store[at, :old].astype(np.float64) @ keep
        for small in (self._inner, self._outer):
            small[:new, :new] = keep.T @ small[:old, :old] @ keep
        self._right[:new] = keep.T @ self._right[:old]
        self._named[:, :new] = self._named[:, :old] @ keep
        self.starts, self.size, self.kept = [0], new, 1
        return scale

    def project(self) -> Projection:
        """The small matrices in coordinates where the pair coefficients are orthonormal."""
        k = self.size
        inner = self._inner[:k, :k]
        own = np.diag(inner)
        spread = np.sqrt(np.where(own > SPACE_FLOOR * own.max(initial=0.0), own, np.inf))
        values, vectors = np.linalg.eigh(inner / spread / spread[:, None])
        kept = values > SPACE_FLOOR * values.max(initial=0.0)
        whiten = vectors[:, kept] / spread[:, None] / np.sqrt(values[kept])
        return Projection(
            whiten=whiten,
            outer=whiten.T @ self._outer[:k, :k] @ whiten,
            named=self._named[:, :k] @ whiten,
            right=whiten.T @ self._right[:k],
            named_targets=self.named_targets,
            target_squares=self.target_squares,
        )


@dataclass(frozen=True)
class Projection:
    """The regressions with pair coefficients kept to an orthonormal set of ``k`` directions."""

    whiten: NDArray  # basis coordinates of the k directions
    outer: NDArray  # Z'WZ
    named: NDArray  # X'WZ
    right: NDArray  # Z'W targets
    named_targets: NDArray  # X'W targets
    target_squares: NDArray


class ProjectedProfile:
    """``profile.Profile`` for the pairs kept to a ``Projection``, with traces from the probes.

    The effective coefficients come from the probes as the penalised residual sum of squares of
    the regression on ``Z z``, over ``lam``: ``z'C(C + lam I)^-1 z = (z'Cz - z'C(C + lam I)^-1 Cz)
    / lam``. Its error is second order in the residual of that regression.
    """

    def __init__(self, small: Projection, smoothing: Smoothing, lambdas: NDArray, freedom: int):
        self.small, self.freedom = small, freedom
        self.fixed = fixed = smoothing.at(lambdas)
        self._half = fixed.solve(small.named)  # A^-1 X'WZ
        self._plain = fixed.solve(small.named_targets)  # A^-1 X'W targets
        self.squares = small.target_squares - np.sum(small.named_targets * self._plain, axis=0)
        self.squares = np.maximum(self.squares, 0.0)
        values, self.vectors = np.linalg.eigh(small.outer - small.named.T @ self._half)
        self._values = np.maximum(values, 0.0)
        right = small.right - self._half.T @ small.named_targets
        self._loads = self.vectors.T @ right
        self.largest = float(self._values.max(initial=0.0))

    @cached_property
    def _log_weights(self) -> tuple[NDArray, NDArray]:
        """Weights ``w`` with ``z' log(I + C/lam) z = sum w log(1 + e/lam)``, and what ``e = 0`` holds."""
        squares = np.mean(self._loads[:, 1:] ** 2, axis=1)
        clear = self._values > 1e-12 * self.largest
        first = np.divide(squares, self._values, where=clear, out=np.zeros_like(squares))
        weights = np.divide(first, self._values, where=clear, out=np.zeros_like(squares))
        return weights, np.mean(self.squares[1:]) - first.sum()

    def _losses(self, shrinkages: NDArray) -> NDArray:
        """Each target's penalised residual sum of squares, (targets, shrinkages)."""
        shrunk = 1.0 / (self._values[:, None] + shrinkages)
        return self.squares[:, None] - (self._loads.T**2) @ shrunk

    def criterion(self, shrinkages: NDArray) -> NDArray:
        shrinkages = np.asarray(shrinkages, dtype=float)
        weights, rest = self._log_weights
        ratio = np.log1p(self._values[:, None] / shrinkages)
        logs = weights @ ratio + rest / shrinkages
        loss = np.maximum(self._losses(shrinkages)[0], np.finfo(float).tiny)
        return self.freedom * np.log(loss) + logs + self.fixed.log_det

    def slope(self, shrinkages: NDArray) -> NDArray:
        shrinkages = np.asarray(shrinkages, dtype=float)
        losses = self._losses(shrinkages)
        shrunk = 1.0 / (self._values[:, None] + shrinkages)
        energy = shrinkages * (self._loads[:, 0] ** 2 @ shrunk**2)
        scale = np.maximum(losses[0], np.finfo(float).tiny) / self.freedom
        return losses[1:].mean(axis=0) / shrinkages - energy / scale

    def solutions(self, shrinkage: float) -> tuple[NDArray, NDArray]:
        """Named coefficients and pair directions of every target's regression."""
        shrunk = self._loads / (self._values[:, None] + shrinkage)
        pairs = self.vectors @ shrunk
        return self._plain - self._half @ pairs, pairs

    def correction(self, right: NDArray, shrinkage: float) -> NDArray:
        """Coordinates of the change in ``u`` that takes off a pair residual with ``(M B)' rest = right``."""
        loads = self.vectors.T @ (self.small.whiten.T @ right)
        return self.small.whiten @ (self.vectors @ (loads / (self._values + shrinkage)))

    def at(self, shrinkage: float) -> Point:
        named, pairs = self.solutions(shrinkage)
        fixed, b, c = self.fixed, named[:, 0], pairs[:, 0]
        losses = self._losses(np.array([shrinkage]))[:, 0]
        probes = named.shape[1] - 1
        shares = np.zeros((probes, len(fixed.parts) + 1))
        energy = np.empty(len(fixed.parts) + 1)
        if np.isfinite(shrinkage):
            for j, (at, part) in enumerate(fixed.parts):
                shares[:, j] = -np.sum(self._plain[at, 1:] * (part @ named[at, 1:]), axis=0)
            shares[:, -1] = losses[1:]
            shares /= shrinkage
        pull = fixed.apply(b)
        energy[:-1] = b @ pull
        energy[-1] = shrinkage * (c @ c) if np.isfinite(shrinkage) else 0.0
        edf = np.append(fixed.rank_terms - fixed.traces(fixed.inverse), 0.0)
        edf = self._with_probes(edf, shares, shrinkage) if probes else edf
        return Point(
            lambdas=fixed.lambdas,
            shrinkage=shrinkage,
            scale=float(losses[0]) / self.freedom,
            freedom=self.freedom,
            named=b,
            pairs=c,
            edf=edf,
            energy=energy,
            coupling=self._coupling(pull, c, shrinkage),
            probe_scores=shares,
        )

    def _with_probes(self, edf: NDArray, shares: NDArray, shrinkage: float) -> NDArray:
        """The named terms' own ``edf`` less what the pairs take from it, and the pairs' own.

        What they take lies between its value in the stored space and the whole. The probes' mean
        counts by its precision against that range, so noise larger than the range leaves the
        space's value.
        """
        least = np.empty(len(edf) - 1)
        for j, (at, part) in enumerate(self.fixed.parts):
            half = self._half[at] @ self.vectors
            least[j] = np.sum(np.sum(half * (part @ half), axis=0) / (self._values + shrinkage))
        means, most = shares.mean(axis=0), edf[:-1]
        noise = np.var(shares[:, :-1], axis=0, ddof=1) / len(shares)
        room = np.maximum(most - least, np.finfo(float).tiny) ** 2
        taken = least + (-means[:-1] - least) * room / (room + noise)
        return np.append(most - np.clip(taken, least, most), means[-1])

    def _coupling(self, pull: NDArray, pairs: NDArray, shrinkage: float) -> NDArray:
        """``F' H^-1 F`` by eliminating the named coefficients; ``F``'s last column is ``lam u``."""
        out = np.zeros((pull.shape[1] + 1,) * 2)
        out[:-1, :-1] = pull.T @ self.fixed.solve(pull)
        if np.isfinite(shrinkage):
            rest = np.column_stack([-self._half.T @ pull, shrinkage * pairs])
            turned = self.vectors.T @ rest
            out += turned.T @ (turned / (self._values[:, None] + shrinkage))
        return out
