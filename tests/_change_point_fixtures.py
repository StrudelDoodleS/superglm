"""The books the change-point tests fit, each drawn in the order that makes its numbers."""

from __future__ import annotations

import numpy as np
import pandas as pd


def turn_book(seed=3, n=4000, truth="turn", mirrored=False):
    """``x`` on [18, 90], a related ``z``, an exposure and Poisson counts.

    ``truth`` is the log relativity of ``x``: ``"turn"`` falls to 45 and rises after it, ``"two"``
    dips near 35 and 70, ``"rise"`` rises throughout. ``mirrored`` swaps left and right.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(18.0, 90.0, n)
    z = 0.6 * (x - 54.0) / 36.0 + rng.normal(0.0, 0.8, n)
    exposure = rng.uniform(0.2, 1.0, n)
    curve = {
        "turn": 0.0009 * (x - 45.0) ** 2,
        "two": -0.35 * np.cos((x - 35.0) * 2.0 * np.pi / 35.0) - 0.004 * (x - 18.0),
        "rise": 0.01 * (x - 18.0),
    }[truth]
    y = rng.poisson(np.exp(-1.2 + curve + 0.3 * np.sin(z) + np.log(exposure))).astype(float)
    if mirrored:
        x, z = 108.0 - x, -z
    return pd.DataFrame({"x": x, "z": z}), y, exposure


def knee_book(seed=11, n=8000, truth="corner"):
    """``x`` on [0, 12], a standard normal ``z`` of slope 0.2, an exposure and Poisson counts.

    ``truth`` is the log relativity of ``x``: ``"corner"`` rises to 6 and is level from it,
    ``"rise"`` rises throughout, ``"level"`` is zero.
    """
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.0, 12.0, n)
    z = rng.normal(size=n)
    exposure = rng.uniform(0.2, 1.0, n)
    curve = {"corner": 0.2 * np.minimum(x, 6.0), "rise": 0.2 * x, "level": 0.0 * x}[truth]
    y = rng.poisson(exposure * np.exp(-1.0 + curve + 0.2 * z)).astype(float)
    return pd.DataFrame({"x": x, "z": z}), y, exposure


def sparse_book():
    """Twenty-four counts whose best turn a quick score of the positions would miss.

    Fitted with ``Spline(kind="ps", knots=[1, ..., 6])`` at ``spline_penalty=0.002``, every
    row weighing 0.2.
    """
    rng = np.random.default_rng(17)
    y = rng.integers(1, 20, 24).astype(float)
    exposure = np.exp(rng.uniform(-2.8, 2.8, 24))
    return pd.DataFrame({"x": np.linspace(0.0, 7.0, 24)}), y, exposure


def related_book():
    """Two related inputs whose best turns a search of one term at a time would miss.

    Gaussian, fitted with ``Spline(kind="ps", n_knots=4)`` on each at ``spline_penalty=0.05``.
    """
    rng = np.random.default_rng(43)
    x = rng.uniform(size=180)
    z = x + 0.055 * rng.normal(size=180)
    return pd.DataFrame({"x": x, "z": z}), np.array(_RELATED.split(), dtype=np.float64)


_RELATED = """
1.86 -4.91 -6.47 0.49 1.25 1.07 2.19 0.87 1.27 1.53 -2.60 -1.42 1.11 2.12 0.41 -6.99 1.19
-2.33 0.89 2.16 2.01 -2.69 1.44 -2.26 -3.82 -9.13 -2.21 1.92 -1.49 1.24 1.35 1.36 -5.66
0.34 1.47 -2.19 1.45 1.60 0.96 1.57 1.50 -4.08 1.52 -4.11 1.32 -6.27 0.92 0.17 1.99 -2.14
1.05 1.74 1.99 -1.02 -8.21 1.69 1.48 1.94 1.22 1.86 0.15 1.21 0.59 -10.18 1.01 1.65 0.96
-0.67 -0.22 2.17 -2.74 1.16 -1.33 -0.56 2.32 1.72 0.87 1.91 2.07 0.80 0.51 1.21 0.05 1.53
0.44 1.15 0.93 1.50 1.63 1.26 -2.08 0.40 1.35 2.25 0.69 -4.31 2.33 0.95 1.96 2.79 1.18
-2.82 -3.13 0.16 1.82 0.16 1.49 1.91 -2.28 1.03 1.22 1.61 0.81 1.92 -1.86 2.36 -0.94 1.94
1.43 -2.79 1.58 0.40 1.39 2.41 1.03 0.99 -1.38 0.87 1.73 -2.08 -3.34 1.20 1.45 -1.26 -3.33
1.45 -6.28 0.26 0.81 -0.63 2.03 2.20 -6.15 -2.72 -2.27 1.59 -2.22 1.08 1.80 -1.24 2.01 2.23
-0.95 -2.94 1.40 0.56 1.06 1.67 0.22 1.69 0.83 -3.67 -4.42 1.62 1.12 -0.36 1.41 1.81 0.35
0.28 0.98 1.19 -3.34 -2.68 1.92 -1.67 0.97 -4.15 1.31 1.05
"""
