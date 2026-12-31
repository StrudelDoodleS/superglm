"""Explicit matrices for the all-pairs term, written from the definition and nothing else.

The feature of a pair ``(a, b)`` is ``sqrt(scale[a, b])`` times the row-wise product of the two
columns' centred level indicators (indicator minus the level's share). Nothing here imports
the kernel: the tests compare the two.
"""

from __future__ import annotations

import numpy as np

_MASK = (1 << 64) - 1


def centred_indicator(codes, levels, shares):
    """One column's centred indicator; the row of an unseen level (-1) is zero."""
    indicator = np.zeros((len(codes), levels))
    seen = codes >= 0
    indicator[np.flatnonzero(seen), codes[seen]] = 1.0
    indicator[seen] -= shares
    return indicator


def explicit_pairs(columns, codes=None):
    """``{(a, b): Z_ab}`` for every pair kept, one column of ``Z_ab`` per cell in row-major order."""
    codes = columns.codes if codes is None else np.asarray(codes)
    width = codes.shape[1]
    centred = [
        centred_indicator(
            codes[:, c],
            int(columns.levels[c]),
            columns.shares[columns.offsets[c] : columns.offsets[c + 1]],
        )
        for c in range(width)
    ]
    return {
        (a, b): np.sqrt(columns.scale[a, b])
        * (centred[a][:, :, None] * centred[b][:, None, :]).reshape(
            len(codes), columns.levels[a] * columns.levels[b]
        )
        for a in range(width)
        for b in range(a + 1, width)
        if columns.scale[a, b] > 0
    }


def explicit_matrix(columns, codes=None):
    """``Z``: the pairs side by side, in the order ``(0, 1), (0, 2), ...``."""
    blocks = list(explicit_pairs(columns, codes).values())
    rows = len(columns.codes if codes is None else codes)
    return np.column_stack(blocks) if blocks else np.zeros((rows, 0))


def _mix(z):
    """The finaliser of SplitMix64 (Steele, Lea and Flood 2014), on Python integers."""
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & _MASK
    return z ^ (z >> 31)


def explicit_signs(columns, count, seed):
    """``z``: one row per column of :func:`explicit_matrix`, one column per probe, each +1 or -1.

    Bit ``q`` of word ``q // 64`` of a stream keyed by seed, then pair, then cell.
    """
    golden = 0x9E3779B97F4A7C15
    rows = []
    for a in range(len(columns.levels)):
        for b in range(a + 1, len(columns.levels)):
            if columns.scale[a, b] == 0:
                continue
            pair = _mix(_mix((seed + golden) & _MASK) ^ (a << 32 | b))
            for i in range(columns.levels[a]):
                for j in range(columns.levels[b]):
                    cell = _mix(pair ^ (i << 32 | j))
                    words = [
                        _mix((cell + golden * (w + 1)) & _MASK) for w in range(count // 64 + 1)
                    ]
                    rows.append(
                        [1.0 if words[q // 64] >> (q % 64) & 1 else -1.0 for q in range(count)]
                    )
    return np.array(rows).reshape(-1, count)
