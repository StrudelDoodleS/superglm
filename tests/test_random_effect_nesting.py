"""Which grouping factors nest (one-engine design §3.13, decision 11).

The level-code pattern decides the elimination tree, as the pattern of ``Z``
decides a sparse Cholesky's symbolic analysis.  ``RandomEffect(nested_in=)``
declares a hierarchy: it is validated on the training rows, a violating row is
an error naming the row and both parent levels, and a declared hierarchy is
always used.  Qualifying undeclared near-nested pairs (``near_nesting_note``)
are named in one warning that never changes the route: one broken row makes
the pair crossed.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import NegativeBinomial, Numeric, RandomEffect, SuperGLM, Tweedie
from superglm.features.random_effect import near_nesting_note, validate_declared_nesting
from superglm.group_matrix import DenseGroupMatrix, RandomEffectGroupMatrix
from superglm.solvers._structured.selection import (
    resolve_structured_backend,
)
from superglm.types import GroupSlice


def _frame(seed: int = 0, n: int = 1200, leaves: int = 60, per_parent: int = 6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    leaf = rng.integers(0, leaves, n)
    return pd.DataFrame(
        {
            "x": rng.normal(size=n),
            "region": [f"r{code:02d}" for code in leaf],
            "country": [f"c{code // per_parent}" for code in leaf],
        }
    )


def _response(frame: pd.DataFrame, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    region = frame["region"].str[1:].astype(int).to_numpy()
    effect = rng.normal(0.0, 0.3, region.max() + 1)[region]
    return rng.poisson(np.exp(0.2 * frame["x"].to_numpy() + effect)).astype(float)


def _model(**region) -> SuperGLM:
    return SuperGLM(
        family="poisson",
        features={
            "x": Numeric(),
            "country": RandomEffect(),
            "region": RandomEffect(**region),
        },
        selection_penalty=0,
        direct_solve="auto",
    )


def test_a_declared_nesting_is_checked_on_the_training_rows() -> None:
    """A row that breaks ``nested_in`` is an error naming the row and both parent levels.

    Mutation: without ``validate_declared_nesting`` the fit runs (the pair is
    then crossed).
    """
    frame = _frame()
    frame.loc[7, "country"] = "c9"  # region frame.region[7] also occurs under another country
    region, first = frame.loc[7, "region"], frame.index[frame["region"] == frame.loc[7, "region"]]
    home = frame.loc[first[first != 7][0], "country"]
    with pytest.raises(ValueError) as broken:
        _model(nested_in="country").fit_reml(frame, _response(frame))
    message = str(broken.value)
    assert "nested_in='country'" in message
    assert repr(region) in message and "'c9'" in message and repr(home) in message
    assert "(row 7)" in message


_PROFILED_ENTRY_POINTS = pytest.mark.parametrize(
    ("family", "entry"),
    [(NegativeBinomial(theta=5.0), "estimate_theta"), (Tweedie(p=1.5), "estimate_p")],
)


def _profiled_model(family, **region) -> SuperGLM:
    model = _model(**region)
    model.family = family
    return model


@_PROFILED_ENTRY_POINTS
def test_every_reml_entry_point_checks_a_declared_nesting(family, entry) -> None:
    """``estimate_theta`` and ``estimate_p`` check ``nested_in`` at their entry, as ``fit_reml`` does.

    Mutation: without the check in ``estimate_theta`` the broken row is
    accepted and the pair is fitted as crossed (``estimate_p`` raised it from
    its search's first candidate fit before).
    """
    frame = _frame()
    frame.loc[7, "country"] = "c9" if frame.loc[7, "country"] != "c9" else "c8"
    model = _profiled_model(family, nested_in="country")
    with pytest.raises(ValueError, match=r"nested_in='country'.*\(row 7\)"):
        getattr(model, entry)(frame, _response(frame), fit_mode="reml")


@_PROFILED_ENTRY_POINTS
def test_every_reml_entry_point_names_a_near_nested_pair_once(family, entry) -> None:
    """The near-nesting warning is raised once per call, by every REML entry point.

    Mutation: ``estimate_theta`` without the check raises none; ``estimate_p``
    without its search's candidates marked as checked raises one per candidate.
    """
    frame = _frame()
    frame.loc[11, "country"] = "c9" if frame.loc[11, "country"] != "c9" else "c8"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        # a coarse power search: the warning count does not depend on its length
        search = {"xatol": 0.1} if entry == "estimate_p" else {}
        getattr(_profiled_model(family), entry)(frame, _response(frame), fit_mode="reml", **search)
    notes = [str(item.message) for item in caught if "is nested in 'country'" in str(item.message)]
    assert len(notes) == 1 and "row 11" in notes[0]


def test_a_declared_parent_must_be_another_random_effect() -> None:
    frame = _frame()
    for parent in ("x", "region", "missing"):
        with pytest.raises(ValueError, match="not another RandomEffect feature"):
            _model(nested_in=parent).fit_reml(frame, _response(frame))
    with pytest.raises(TypeError, match="nested_in"):
        RandomEffect(nested_in=["country"])


def test_a_valid_declaration_fits_the_chain_the_pattern_finds() -> None:
    """Declared or detected, a strict hierarchy is eliminated as one chain, with no warning."""
    frame = _frame()
    y = _response(frame)
    fits = {}
    for declared in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            model = _model(**({"nested_in": "country"} if declared else {})).fit_reml(frame, y)
        assert model._reml_profile["structured_chain"] == ("country", "region")
        fits[declared] = model
    np.testing.assert_array_equal(fits[True].result.beta, fits[False].result.beta)


def _two_parent_case(*, declared: bool):
    """A leaf nested in two crossed coarsenings; the one with more levels is Rule B's."""
    rng = np.random.default_rng(3)
    n, leaves = 900, 60
    leaf = rng.integers(0, leaves, n)
    small = leaf // 10  # 6 levels
    large = leaf % 20  # 20 levels, crossed with ``small``
    matrices = [
        DenseGroupMatrix(rng.normal(size=(n, 2))),
        RandomEffectGroupMatrix(small, 6),
        RandomEffectGroupMatrix(large, 20),
        RandomEffectGroupMatrix(leaf, leaves, nested_in="small" if declared else None),
    ]
    names = ["x", "small", "large", "leaf"]
    groups, start = [], 0
    for matrix, name in zip(matrices, names, strict=True):
        groups.append(GroupSlice(name, start, start + matrix.shape[1], penalized=name != "x"))
        start += matrix.shape[1]
    return matrices, groups


@pytest.mark.parametrize("direct_solve", ["auto", "structured"])
def test_a_declared_hierarchy_is_always_used(direct_solve: str) -> None:
    """Rule B takes the heaviest chain; a declared parent is in the chain whatever it weighs.

    Mutation: a chain rule that ignores the declaration keeps ``large``.
    """
    lambdas = {"small": 1.0, "large": 1.0, "leaf": 1.0}
    chains = {}
    for declared in (False, True):
        matrices, groups = _two_parent_case(declared=declared)
        decision = resolve_structured_backend(
            matrices,
            groups,
            direct_solve=direct_solve,
            coefficient_width=groups[-1].end,
            lambda2=lambdas,
        )
        chains[declared] = tuple(groups[index].name for index in decision.chain_group_indices)
    assert chains == {False: ("large", "leaf"), True: ("small", "leaf")}


def test_one_broken_row_makes_the_pair_crossed_and_is_named() -> None:
    """T1 pin: with one row that breaks nesting the decision is the crossed one, and a
    warning names the row; the warning never changes the route.

    Mutation: without ``near_nesting_note`` no warning is raised.
    """
    frame = _frame()
    y = _response(frame)
    broken = frame.copy()
    broken.loc[11, "country"] = "c9" if broken.loc[11, "country"] != "c9" else "c8"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        crossed = _model().fit_reml(broken, y)
    notes = [str(item.message) for item in caught if "is nested in 'country'" in str(item.message)]
    assert len(notes) == 1
    assert "except for 1 row(s)" in notes[0] and "row 11" in notes[0]
    assert "RandomEffect(nested_in=" in notes[0]
    assert crossed._reml_profile["structured_chain"] == ("region",)
    # the warning decides nothing: the same fit with the warning silenced
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = _model().fit_reml(broken, y)
    np.testing.assert_array_equal(again.result.beta, crossed.result.beta)


def test_a_crossed_pair_and_a_nested_pair_are_not_named() -> None:
    """Crossed factors break nesting on most rows; strictly nested ones on none."""
    frame = _frame()
    rng = np.random.default_rng(9)
    frame["brand"] = [f"b{code}" for code in rng.integers(0, 8, len(frame))]
    specs = {"country": RandomEffect(), "region": RandomEffect(), "brand": RandomEffect()}
    assert near_nesting_note(specs, lambda name: frame[name].to_numpy()) is None
    validate_declared_nesting(
        {"country": RandomEffect(), "region": RandomEffect(nested_in="country")},
        lambda name: frame[name].to_numpy(),
    )


@pytest.mark.parametrize("parents", [3, 40])
def test_a_near_nested_pair_names_each_level_majority_parent(monkeypatch, parents) -> None:
    """The broken rows and majority parents named, against a row-by-row count.

    Fifty child levels under three parents give a table with fewer cells than
    rows, counted in one ``np.bincount``; under forty, one with more, counted
    over its sorted occupied cells.  A level split one row each between two
    parents has the parent seen first as its majority.  Mutations: taking the
    last of tied counts on either route, or sorting the small table, fail.
    """
    rng = np.random.default_rng(4)
    child = np.concatenate([rng.permutation(np.repeat(np.arange(50), 12)), [50, 50]])
    parent = child % parents
    parent[[7, 300]] = (parent[[7, 300]] + 1) % parents
    parent[-2:] = [1, 0]
    frame = {"child": [f"c{v}" for v in child], "parent": [f"p{v}" for v in parent]}
    seen = {value: row for row, value in reversed(list(enumerate(frame["parent"])))}
    tally: dict[str, dict[str, int]] = {}
    for level, value in zip(frame["child"], frame["parent"], strict=True):
        tally.setdefault(level, {}).setdefault(value, 0)
        tally[level][value] += 1
    majority = {
        level: max(counts, key=lambda value: (counts[value], -seen[value]))
        for level, counts in tally.items()
    }
    broken = [
        row for row, level in enumerate(frame["child"]) if frame["parent"][row] != majority[level]
    ]
    sorts = []
    unique = np.unique
    monkeypatch.setattr(np, "unique", lambda *a, **k: sorts.append(1) or unique(*a, **k))

    specs = {"child": RandomEffect(), "parent": RandomEffect()}
    note = near_nesting_note(specs, lambda name: np.asarray(frame[name], dtype=object))

    assert len(sorts) == (parents == 40)
    assert f"except for {len(broken)} row(s)" in note
    for row in broken:
        level, value = frame["child"][row], frame["parent"][row]
        assert (
            f"row {row}: 'child' level {level!r} under 'parent' level {value!r}, where most "
            f"of its rows are under {majority[level]!r}"
        ) in note


def test_one_warning_names_every_near_nested_pair_and_no_unrelated_rare_level() -> None:
    """Six near-nested pairs give one warning, ordered by broken share of non-modal parent rows.

    ``seldom`` has a rare level on 48 of 3,000 rows (all but two of one 50-row child level),
    so its ``broken / outside`` (2/48) sorts after ``parent5`` (5 over ~2,250). ``flag`` has
    a rare level on 12 unrelated rows, so all but 12 rows "nest" in it under every child;
    before this change ``flag`` was named too, with one warning per pair.
    """
    rng = np.random.default_rng(12)
    every = np.arange(3000)
    child = rng.permutation(np.repeat(np.arange(60), 50))
    frame = {"child": child, "flag": np.where(rng.permutation(3000) < 12, "rare", "usual")}
    for broken in (5, 1, 3, 2, 4):
        parent = rng.permutation(np.repeat(np.arange(4), 15))[child]
        off = np.isin(every, rng.choice(3000, broken, replace=False))
        frame[f"parent{broken}"] = np.where(off, (parent + 1) % 4, parent)
    frame["seldom"] = child == 7
    frame["seldom"][np.flatnonzero(child == 7)[:2]] = False
    specs = {name: RandomEffect() for name in frame}

    note = near_nesting_note(specs, frame.__getitem__)

    named = [line.split(" except for ")[0].strip() for line in note.splitlines()[1:]]
    parents = [f"parent{broken}" for broken in (1, 2, 3, 4, 5)] + ["seldom"]
    assert named == [f"'child' is nested in {parent!r}" for parent in parents]
    assert note.count("where most of its rows") == 1 + 2 + 3


def test_the_re_helper_declares_nesting() -> None:
    """``re(column, nested_in=)`` declares the hierarchy the terms API validates on its rows.

    Fails on the helper without ``nested_in`` (``TypeError``).
    """
    from superglm.terms import normalize_terms, re

    features = normalize_terms((re("country"), re("region", nested_in="country"))).features
    assert features["region"].nested_in == "country"
    frame = _frame()
    validate_declared_nesting(features, lambda name: frame[name].to_numpy())
    frame.loc[7, "country"] = "c9" if frame.loc[7, "country"] != "c9" else "c8"
    with pytest.raises(ValueError, match=r"nested_in='country'.*\(row 7\)"):
        validate_declared_nesting(features, lambda name: frame[name].to_numpy())
