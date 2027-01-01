"""Weighted joint bin tables kept across steps of one binned smoothing search.

:func:`keep_tables` starts a store in a design's layout cache, :func:`share_kept_tables`
carries it to the designs rebuilt or split from that one, :func:`kept_tables` reads it
and :func:`release_kept_tables` ends it.

Method: A joint table sums the working weights over two terms' bin codes, so it stays the
same across steps whose working weights do not change (Gaussian with the identity link),
whatever spline coordinates a step chooses. Wood, Goude & Shaw (2015, *JRSS C* 64(1),
139-155) form such a model's cross-products once for the same reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from superglm._parallel import resolve_max_memory

_KEY = "kept_tables"
_CODES = ("codes", "bin_idx", "row_idx", "bin_idx_level")


@dataclass
class _KeptTables:
    """The joint tables by pair, with the working weights, sizes and codes they were summed from.

    Owner: one smoothing search, until :func:`release_kept_tables` at the fit's publication,
    which sets ``tables`` to ``None`` so that no design still holding the store keeps more.
    """

    weights: NDArray | None = None
    read: list = field(default_factory=list)
    tables: dict[tuple[int, int], NDArray] | None = field(default_factory=dict)


def keep_tables(layout_cache: dict) -> None:
    """Start an empty store for one smoothing search."""
    layout_cache[_KEY] = _KeptTables()


def kept_tables(layout_cache: dict, W: NDArray, group_matrices, rows: list[int]) -> dict | None:
    """Return the mutable ``(left, right) -> table`` map for these weights and bins, or ``None``.

    ``rows`` gives each term's support size. ``None`` means keep no table: no search is running,
    all pairs' tables (at most ``4 * sum(rows) ** 2`` bytes) could pass a quarter of
    ``max_memory``, or ``W`` differs from the last call's. Only a second Gram at the same
    weights starts to keep tables, so a search whose weights always change holds just a copy
    of ``W``. Changed sizes or codes empty the map; code arrays must not be written in place.
    """
    store = layout_cache.get(_KEY)
    if store is None or store.tables is None or 4 * sum(rows) ** 2 > resolve_max_memory() // 4:
        return None
    if store.weights is None or not np.array_equal(store.weights, W):
        store.weights, store.read, store.tables = W.copy(), [], {}
        return None
    read: list = [*rows, *(getattr(gm, name, None) for gm in group_matrices for name in _CODES)]
    if len(read) != len(store.read) or not all(
        a is b or np.array_equal(a, b) for a, b in zip(read, store.read, strict=True)
    ):
        store.read, store.tables = read, {}
    return store.tables


def share_kept_tables(source: dict, target: dict) -> None:
    """Give ``target`` the store that ``source`` holds, if any."""
    if _KEY in source:
        target[_KEY] = source[_KEY]


def release_kept_tables(layout_cache: dict) -> None:
    """End the store for every design that shares it, and free its arrays."""
    store = layout_cache.pop(_KEY, None)
    if store is not None:
        store.weights, store.read, store.tables = None, [], None
