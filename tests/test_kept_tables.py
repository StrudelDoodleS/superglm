"""The joint tables one smoothing search keeps (``_group_matrix/_kept_tables.py``).

The trap is reusing a table after working weights or bin codes have changed, so fits here
are compared bit for bit with fits that keep none, and the store is queried after each
change.
"""

import numpy as np
import pandas as pd
import pytest

import superglm._group_matrix._group_matrix_centered as centred
import superglm._group_matrix._kept_tables as kept_tables
import superglm.reml.discrete as discrete
import superglm.solvers.centered_system as system
from superglm import Categorical, Numeric, RandomEffect, Spline, SuperGLM
from superglm.group_matrix import CategoricalGroupMatrix


def _rows(seed=0, n=3000):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({name: rng.integers(0, 6, n).astype(str) for name in "abc"})
    frame["ab"] = frame["a"] + frame["b"]
    frame["x"], frame["z"] = rng.integers(0, 25, (2, n)) / 24.0
    signal = np.sin(5.0 * frame["x"]) + 0.5 * (frame["ab"] == "23") + 0.2 * frame["z"]
    return frame, signal.to_numpy(), rng


def _model(family="gaussian", pair=None):
    features = {name: RandomEffect() for name in ("a", "b", "ab")}
    features |= {"c": Categorical(), "x": Spline(n_knots=6)}
    features["z"] = Spline(n_knots=6) if pair == ("x", "z") else Numeric()
    return SuperGLM(
        family=family,
        features=features,
        interactions=None if pair is None else [pair],
        discrete=True,
        direct_solve="gram",
    )


@pytest.fixture
def tables_summed(monkeypatch):
    """Every joint table summed from the rows, as the pair of bin-code arrays it read."""
    summed = []
    original = centred._disc_disc_2d_hist

    def counted(left, right, *args):
        summed.append((left.tobytes(), right.tobytes()))
        return original(left, right, *args)

    monkeypatch.setattr(centred, "_disc_disc_2d_hist", counted)
    return summed


@pytest.mark.parametrize("family", ["gaussian", "poisson"])
def test_a_search_sums_a_pair_again_only_when_the_weights_change(family, tables_summed):
    """Gaussian: each pair twice (first two Grams). Poisson: re-summed as weights change.

    The published model holds no table.
    """
    frame, signal, rng = _rows()
    y = signal + rng.normal(size=len(signal))
    if family == "poisson":
        y = rng.poisson(np.exp(signal - 1.0)).astype(float)
    model = _model(family).fit_reml(frame, y)
    repeats = len(tables_summed) / len(set(tables_summed))
    assert model._reml_result.n_reml_iter > 3
    assert repeats == 2 if family == "gaussian" else repeats > 3
    model.summary()
    assert kept_tables._KEY not in model._dm._structured_layout_cache


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("pair", [None, ("x", "c"), ("x", "z")])
def test_a_search_that_keeps_tables_fits_the_same_bits(pair, weighted, tables_summed, monkeypatch):
    """Curves get new coordinates at every step; two fits on different rows follow one another.

    A curve per level and a surface come to the joint tables only when their own routes
    decline, so those are made to.
    """
    monkeypatch.setattr(system, "try_raw_moment_centering", lambda **kwargs: None)
    monkeypatch.setattr(centred, "_try_pattern_tensor_centering", lambda **kwargs: (True, None))
    fits, sums = [], []
    for keep in (True, False):
        if not keep:
            monkeypatch.setattr(discrete, "keep_tables", lambda layout_cache: None)
        tables_summed.clear()
        for seed in (1, 2):
            frame, signal, rng = _rows(seed)
            y = signal + rng.normal(size=len(signal))
            weights = rng.choice([0.0, 0.5, 3.0], len(y)) if weighted else None
            offset = rng.normal(size=len(y)) if weighted else None
            model = _model(pair=pair).fit_reml(frame, y, sample_weight=weights, offset=offset)
            fits.append((model.result.beta, model.result.effective_df, model.result.deviance))
        sums.append(len(tables_summed))
    assert 0 < sums[0] < sums[1]
    for one, other in zip(fits[:2], fits[2:], strict=True):
        assert one[0].tobytes() == other[0].tobytes() and one[1:] == other[1:]


def test_the_store_answers_only_for_the_weights_and_bins_it_was_filled_from(monkeypatch):
    """A changed weight, bin or size, a release or a tight memory cap hands out no old table."""
    rng = np.random.default_rng(3)
    weights, codes = rng.uniform(size=50), rng.integers(0, 4, (2, 50))
    groups = [CategoricalGroupMatrix(code, 4) for code in codes]
    cache: dict = {}

    def held(W=weights, terms=groups, rows=(5, 5)):
        return kept_tables.kept_tables(cache, W, terms, list(rows))

    def fill():
        held()
        held()[0, 1] = np.ones((5, 5))
        assert held()

    assert held() is None  # no search is running
    kept_tables.keep_tables(cache)
    fill()
    assert held(W=weights.copy(), terms=[CategoricalGroupMatrix(c.copy(), 4) for c in codes])
    other = weights.copy()
    other[7] = np.nextafter(other[7], 1.0)
    assert held(W=other) is None and held(W=other) == {}
    fill()
    moved = codes[1].copy()
    moved[7] = (moved[7] + 1) % 4
    assert held(terms=[groups[0], CategoricalGroupMatrix(moved, 4)]) == {}
    fill()
    assert held(rows=(5, 6)) == {}
    fill()
    shared: dict = {}
    kept_tables.share_kept_tables(cache, shared)
    assert shared == cache
    kept_tables.release_kept_tables(cache)
    assert cache == {}
    assert kept_tables.kept_tables(shared, weights, groups, [5, 5]) is None
    kept_tables.keep_tables(cache)
    monkeypatch.setattr(kept_tables, "resolve_max_memory", lambda: 1000)
    assert held() is None and held() is None
