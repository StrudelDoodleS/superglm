"""Public contracts for unified FS and sum-to-zero factor smooths."""

from __future__ import annotations

import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    FactorSmooth,
    LambdaPolicy,
    RandomEffect,
    Spline,
    SuperGLM,
)


def test_sum_to_zero_geometry_matches_explicit_contrast() -> None:
    from superglm.factor_smooth_geometry import (
        adjoint_sum_to_zero_blocks,
        expand_sum_to_zero_blocks,
        sum_to_zero_contrast,
        sum_to_zero_penalty,
    )

    contrast = sum_to_zero_contrast(4)
    expected_contrast = np.vstack((np.eye(3), -np.ones((1, 3))))
    np.testing.assert_array_equal(contrast, expected_contrast)

    free = np.arange(18, dtype=np.float64).reshape(3, 6) / 10.0
    raw = expand_sum_to_zero_blocks(free)
    np.testing.assert_allclose(raw, contrast @ free, atol=0.0)
    np.testing.assert_allclose(raw.sum(axis=0), 0.0, atol=0.0)

    raw_probe = np.arange(24, dtype=np.float64).reshape(4, 6) / 7.0
    np.testing.assert_allclose(
        adjoint_sum_to_zero_blocks(raw_probe),
        contrast.T @ raw_probe,
        atol=0.0,
    )

    local = np.diag(np.arange(1.0, 7.0))
    np.testing.assert_allclose(
        sum_to_zero_penalty(local, 4),
        np.kron(contrast.T @ contrast, local),
        atol=0.0,
    )


def test_sum_to_zero_geometry_rejects_invalid_shapes() -> None:
    from superglm.factor_smooth_geometry import (
        adjoint_sum_to_zero_blocks,
        expand_sum_to_zero_blocks,
        sum_to_zero_contrast,
        sum_to_zero_penalty,
    )

    with pytest.raises(ValueError, match="at least two"):
        sum_to_zero_contrast(1)
    with pytest.raises(TypeError, match="integer"):
        sum_to_zero_contrast(True)
    with pytest.raises(ValueError, match=r"shape \(K-1, k"):
        expand_sum_to_zero_blocks(np.ones(3))
    with pytest.raises(ValueError, match=r"shape \(K, k"):
        adjoint_sum_to_zero_blocks(np.ones((1, 3)))
    with pytest.raises(ValueError, match="square"):
        sum_to_zero_penalty(np.ones((2, 3)), 3)


def test_sz_build_has_k_minus_one_blocks_and_one_wiggle_component() -> None:
    x = np.tile(np.linspace(-1.0, 1.0, 12), 3)
    group = np.repeat(["a", "b", "c"], 12)
    spec = FactorSmooth("x", group="g", basis="sz", k=6, m=2)

    info = spec.build(x, group, {})

    assert info.n_cols == 12
    assert info.factor_smooth_factor_basis == "sz"
    assert info.factor_smooth_n_levels == 3
    assert info.repeated_penalty_components is not None
    assert [name for name, _ in info.repeated_penalty_components] == ["wiggle"]
    assert info.repeated_penalty_components[0][1].shape == (6, 6)


@pytest.mark.pins_behaviour
def test_sz_takes_the_fs_natural_parameterization() -> None:
    """Control. One-engine design §3.5, decision 5: sz on fs's natural parameterization.

    The same per-level change of basis as fs (its natural map), under which
    the raw second-difference penalty is exactly the diagonal wiggle
    component, zero on the ``m`` polynomial coordinates, and the column space
    is the raw basis's.  sz keeps the wiggle component alone.  fs sets its
    null coordinates by degree, as each has its own smoothing parameter, and
    builds its wiggle columns by an SVD in their complement; sz penalizes the
    null block as one, so it keeps the eigenbasis.  Master held this exactly,
    as fs and sz shared one map; the test pins that the change keeps sz on
    fs's wiggle space.  Wiggle columns are free within a repeated whitened
    eigenvalue, so the comparison is on what does not rotate: the wiggle and
    null subspaces, the reconstructed penalty, and a diagonal row Gram with
    fs's column norms in the same order.  Tolerances are ``u`` times the
    magnitudes read and ``cond`` of the factor each check depends on: the raw
    basis for the maps' construction, the sz null block for its projection.
    Mutation checks: mixing a tenth of a null column into sz's wiggle fails
    the wiggle subspace (the penalty cannot see it); adding a wiggle column
    to sz's null block fails the null projection.
    """
    x = np.tile(np.linspace(-1.0, 1.0, 12), 3)
    group = np.repeat(["a", "b", "c"], 12)
    sz = FactorSmooth("x", group="g", basis="sz", k=6, m=2)
    fs = FactorSmooth("x", group="g", basis="fs", k=6, m=2)
    info = sz.build(x, group, {})
    fs_info = fs.build(x, group, {})

    import scipy.linalg as la

    u = np.finfo(np.float64).eps / 2
    sz_map, fs_map = info.factor_smooth_transform, fs_info.factor_smooth_transform
    raw = np.asarray(sz._spline._raw_basis_matrix(x), dtype=np.float64)
    construction = 64 * 6 * u * np.linalg.cond(raw)
    assert float(np.max(la.subspace_angles(sz_map[:, :4], fs_map[:, :4]))) <= construction
    sz_null, fs_null = sz_map[:, 4:], fs_map[:, 4:]
    rotation = np.linalg.lstsq(sz_null, fs_null, rcond=None)[0]
    projection = 64 * 6 * u * np.linalg.cond(sz_null) * float(np.max(np.abs(fs_null)))
    np.testing.assert_allclose(sz_null @ rotation, fs_null, rtol=0.0, atol=projection)
    sz_gram = (raw @ sz_map).T @ (raw @ sz_map)
    sz_norms = np.sqrt(np.diag(sz_gram))
    np.testing.assert_allclose(
        sz_gram[:4, :4] / np.outer(sz_norms[:4], sz_norms[:4]),
        np.eye(4),
        rtol=0.0,
        atol=construction,
    )
    fs_norms = np.linalg.norm(raw @ fs_map[:, :4], axis=0)
    np.testing.assert_allclose(sz_norms[:4], fs_norms, rtol=construction, atol=0.0)
    wiggle = info.repeated_penalty_components[0][1]
    np.testing.assert_allclose(wiggle, fs_info.repeated_penalty_components[0][1], rtol=1e-12)
    assert np.count_nonzero(np.diag(wiggle)) == 4
    np.testing.assert_array_equal(wiggle, np.diag(np.diag(wiggle)))
    raw_penalty = sz._spline._build_penalty()
    natural = info.factor_smooth_transform
    transformed = natural.T @ raw_penalty @ natural
    # |dP| <= gamma_k-sized products of |N|'|P||N| (Higham 2002, §3.5)
    tolerance = (
        4
        * 6
        * np.finfo(float).eps
        * np.max(np.abs(natural).T @ np.abs(raw_penalty) @ np.abs(natural))
    )
    np.testing.assert_allclose(transformed, wiggle, rtol=0.0, atol=tolerance)


def test_sz_transform_and_score_sum_to_zero_over_levels() -> None:
    x = np.tile(np.linspace(-1.0, 1.0, 12), 3)
    group = np.repeat(["a", "b", "c"], 12)
    spec = FactorSmooth("x", group="g", basis="sz", k=6)
    spec.build(x, group, {})
    beta = np.linspace(-0.4, 0.7, 12)
    grid = np.linspace(-0.7, 0.7, 11)

    level_scores = np.stack(
        [spec.score(grid, np.repeat(level, len(grid)), beta) for level in spec._levels]
    )
    np.testing.assert_allclose(level_scores.sum(axis=0), 0.0, atol=1e-13)

    rows = np.array(["a", "b", "c", "unseen"])
    matrix = spec.transform(np.repeat(0.2, len(rows)), rows)
    assert matrix.shape == (4, 12)
    np.testing.assert_allclose(
        matrix @ beta,
        spec.score(np.repeat(0.2, len(rows)), rows, beta),
        atol=1e-13,
    )
    np.testing.assert_allclose(matrix[-1], 0.0, atol=0.0)
    np.testing.assert_allclose(matrix[2, :6], matrix[2, 6:], atol=0.0)


def test_sz_reconstruct_returns_all_levels_with_exact_zero_sum() -> None:
    x = np.tile(np.linspace(-1.0, 1.0, 12), 3)
    group = np.repeat(["a", "b", "c"], 12)
    spec = FactorSmooth("x", group="g", basis="sz", k=6, m=2)
    spec.build(x, group, {})
    beta = np.linspace(-0.4, 0.7, 12)

    reconstructed = spec.reconstruct(beta)
    blocks = np.stack(list(reconstructed["coefficients"].values()))

    assert reconstructed["basis"] == "sz"
    assert reconstructed["levels"] == ["a", "b", "c"]
    np.testing.assert_allclose(blocks.sum(axis=0), 0.0, atol=0.0)


def test_sz_requires_two_fitted_levels() -> None:
    with pytest.raises(ValueError, match="at least two"):
        FactorSmooth("x", group="g", basis="sz").build(
            np.linspace(0.0, 1.0, 20),
            np.repeat("only", 20),
            {},
        )


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_factor_smooth_reports_clear_marginal_rank_error(basis) -> None:
    with pytest.raises(ValueError, match=r"smaller k.*non-smooth"):
        FactorSmooth("x", group="g", basis=basis, k=6).build(
            np.resize([0.0, 0.5, 1.0], 30),
            np.repeat(["a", "b"], 15),
            {},
        )


@pytest.mark.parametrize("basis", ["fs", "sz"])
@pytest.mark.parametrize("discrete", [False, True])
def test_factor_smooth_reports_clear_rank_error_when_rows_are_fewer_than_k(
    basis: str,
    discrete: bool,
) -> None:
    spec = FactorSmooth("x", group="g", basis=basis, k=6)
    x = np.linspace(0.0, 1.0, 5)
    group = np.array(["a", "b", "a", "b", "a"], dtype=object)

    with pytest.raises(ValueError, match=r"smaller k.*non-smooth"):
        if discrete:
            spec.build_discrete(x, group, {}, 8)
        else:
            spec.build(x, group, {})


_FEW = np.resize([0.0, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], 70)
_GAP = np.r_[np.zeros(20), np.linspace(0.5, 1.0, 50)]
_ALIKE = np.resize([0.0, 1e-17, 0.3, 0.5, 0.6, 0.7, 0.9, 1.0], 16)


@pytest.mark.parametrize(
    ("x", "weight", "wiggle", "k", "largest", "words"),
    [
        (_FEW, None, None, 9, 7, r"7 distinct values.*between 0 and 0\.5\. "),
        (np.r_[_FEW, 0.2, 0.3], np.r_[np.ones(70), 0, 0], None, 9, 7, r"7 distinct.*0 and 0\.5\. "),
        (_GAP, None, 0.0, 8, 6, r"51 distinct values.*between 0 and 0\.5, .*fixed at 0"),
        (_ALIKE, None, 0.0, 8, 7, r"8 distinct values.*between 1e-17 and 0\.3, .*fixed at 0"),
    ],
    ids=["few_values", "few_values_with_weight", "wiggle_fixed_at_zero", "two_values_as_one"],
)
@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_a_refused_margin_names_its_empty_stretch_and_the_largest_k_that_fits(
    basis, x, weight, wiggle, k, largest, words
) -> None:
    """A refused factor-smooth margin reports its widest gap and the largest ``k`` that fits.

    If this fails, users hitting too few distinct values or an unpenalised wiggle over a gap
    (a range of ``x`` that no row falls in) get inaccurate ``k`` advice or no gap range.
    """
    policy = None if wiggle is None else {"wiggle": LambdaPolicy.fixed(wiggle)}

    def build(k):
        smooth = FactorSmooth("x", group="g", basis=basis, k=k, lambda_policy=policy)
        smooth.build(x, np.resize([*"ab"], len(x)), {}, sample_weight=weight)

    for refused in range(largest + 1, k + 1):
        with pytest.raises(ValueError, match=rf"'x' has {words}.*smaller k, at most {largest}"):
            build(refused)
    build(largest)


@pytest.mark.parametrize(
    ("x", "k", "m", "wiggle", "words"),
    [
        (np.repeat(np.arange(4.0), 300), 5, 1, None, "4 distinct values.*No smaller k fits"),
        *(
            (
                np.r_[np.zeros(2000), np.linspace(top / 2, top, 2000)],
                7,
                2,
                {"wiggle": LambdaPolicy.fixed(0.0)},
                "2001 distinct values.*fixed at 0.*smaller k, at most 6",
            )
            for top in (1.0, 0.7)
        ),
    ],
    ids=["fewer_values_than_k", "wiggle_fixed_at_zero", "knot_rounded_past_a_value"],
)
@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_rows_that_leave_the_curve_free_are_refused_whatever_rounding_says(
    basis, x, k, m, wiggle, words, monkeypatch
) -> None:
    """Underdetermined margins are refused regardless of row order or marginal QR roundoff.

    If this fails, shuffling rows or a marginal QR factor with a tiny spurious singular value
    (forced to ``4 * k * eps`` of the largest) lets an unidentifiable factor smooth fit through.
    """
    from superglm.features import factor_smooth

    combine = factor_smooth._combine_qr_r

    def rounded_up(R, rows):
        left, values, right = np.linalg.svd(combine(R, rows))
        values[-1] = 4 * k * np.finfo(np.float64).eps * values[0]
        return np.linalg.qr(left * values @ right, mode="r")

    shuffled = np.random.default_rng(42).permutation(x)
    for rows, factor in ((x, combine), (x[::-1], combine), (shuffled, combine), (x, rounded_up)):
        monkeypatch.setattr(factor_smooth, "_combine_qr_r", factor)
        smooth = FactorSmooth("x", group="g", basis=basis, k=k, m=m, lambda_policy=wiggle)
        with pytest.raises(ValueError, match=words):
            smooth.build(rows, np.resize([*"ab"], len(x)), {})


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_a_difference_order_that_leaves_the_curve_free_is_told_the_largest_that_fits(basis) -> None:
    """A high difference order that leaves the curve underdetermined names the largest ``m`` that fits.

    If this fails, a column with at least ``k`` distinct values and large ``m`` either fits an
    underdetermined curve or tells the user to lower ``k`` instead of ``m``.
    """
    x = np.r_[np.resize(np.linspace(0.0, 1.0, 11), 110), 50.0, 50.0]

    def build(m):
        smooth = FactorSmooth("x", group="g", basis=basis, k=9, m=m)
        smooth.build(x, np.resize([*"ab"], len(x)), {})

    with pytest.raises(ValueError, match="k=9 with m=6: .*1 and 50. Use a smaller m, at most 5"):
        build(6)
    build(5)


def test_factor_smooth_basis_defaults_and_names() -> None:
    fs = FactorSmooth("age", group="region")
    sz = FactorSmooth("age", group="region", basis="sz")

    assert (fs.basis, fs.kind, fs.name) == ("fs", "ps", "age:region:fs")
    assert (sz.basis, sz.kind, sz.name) == ("sz", "ps", "age:region:sz")


def test_factor_smooth_rejects_invalid_basis() -> None:
    with pytest.raises(ValueError, match=r"basis must be 'fs' or 'sz'"):
        FactorSmooth("age", group="region", basis="reference")


def test_sz_rejects_fs_only_lambda_components() -> None:
    with pytest.raises(ValueError, match=r"null_0.*valid names.*wiggle"):
        FactorSmooth(
            "age",
            group="region",
            basis="sz",
            lambda_policy={"null_0": LambdaPolicy.fixed(1.0)},
        )


def test_clone_unfitted_preserves_sz_constructor_intent() -> None:
    model = SuperGLM(
        features={"age": Spline()},
        interactions=[
            FactorSmooth(
                "age",
                group="region",
                basis="sz",
                kind="ps",
                k=7,
                m=2,
                unseen="error",
                lambda_policy={"wiggle": LambdaPolicy.fixed(2.5)},
            )
        ],
    )

    cloned = model.clone_unfitted()
    original = model._interaction_specs["age:region:sz"]
    copied = cloned._interaction_specs["age:region:sz"]

    assert copied is not original
    assert copied.basis == "sz"
    assert copied.kind == "ps"
    assert copied.k == 7
    assert copied.m == 2
    assert copied.unseen == "error"
    assert copied._lambda_policy == {"wiggle": LambdaPolicy.fixed(2.5)}


def test_sz_requires_explicit_global_spline() -> None:
    with pytest.raises(ValueError, match=r"basis='sz'.*features=.*Spline"):
        SuperGLM(
            interactions=[FactorSmooth("age", group="region", basis="sz")],
        )

    model = SuperGLM(
        features={"age": Spline(kind="ps", k=7, m=2)},
        interactions=[FactorSmooth("age", group="region", basis="sz")],
    )

    assert model._interaction_order == ["age:region:sz"]


@pytest.mark.parametrize("group_spec", [Categorical(), RandomEffect()])
@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_factor_smooth_rejects_duplicate_group_geometry(group_spec, basis) -> None:
    with pytest.raises(ValueError, match=r"region.*duplicates.*group-intercept"):
        SuperGLM(
            features={"age": Spline(), "region": group_spec},
            interactions=[FactorSmooth("age", group="region", basis=basis)],
        )


def test_factor_smooth_rejects_duplicate_pair_despite_custom_names() -> None:
    with pytest.raises(ValueError, match=r"\('age', 'region'\).*more than once"):
        SuperGLM(
            features={"age": Spline()},
            interactions=[
                FactorSmooth("age", group="region", name="first"),
                FactorSmooth("age", group="region", basis="sz", name="second"),
            ],
        )


def test_fs_remains_valid_with_or_without_global_spline() -> None:
    standalone = SuperGLM(
        interactions=[FactorSmooth("age", group="region")],
    )
    with_global = SuperGLM(
        features={"age": Spline()},
        interactions=[FactorSmooth("age", group="region")],
    )

    assert standalone._interaction_order == ["age:region:fs"]
    assert with_global._interaction_order == ["age:region:fs"]


@pytest.mark.parametrize("basis", ["fs", "sz"])
def test_auto_detection_cannot_bypass_group_geometry_validation(basis) -> None:
    model = SuperGLM(
        splines=["age"],
        interactions=[FactorSmooth("age", group="region", basis=basis)],
    )
    X = pd.DataFrame(
        {
            "age": np.linspace(18.0, 80.0, 20),
            "region": np.repeat(["north", "south"], 10),
        }
    )
    y = np.linspace(0.2, 1.4, len(X))

    with pytest.raises(ValueError, match=r"region.*duplicates.*group-intercept"):
        model.fit_reml(
            X,
            y,
            max_reml_iter=1,
        )


def test_public_docs_use_explicit_spline_features_and_cover_factor_smooth_choices() -> None:
    module_path = Path("src/superglm/__init__.py")
    module_doc = ast.get_docstring(ast.parse(module_path.read_text(encoding="utf-8")))
    python_fence = re.compile(r"```(?:python|py)\n(.*?)```", re.DOTALL)
    violations = [
        str(path)
        for path in Path("docs").rglob("*.md")
        if "superpowers" not in path.parts
        for example in python_fence.findall(path.read_text(encoding="utf-8"))
        if re.search(r"\bsplines\s*=", example)
    ]
    if re.search(r"\bsplines\s*=", module_doc or ""):
        violations.append(str(module_path))

    assert violations == []
    interactions = Path("docs/how-to/specify-interactions.md").read_text(encoding="utf-8")
    for required in (
        'basis="fs"',
        'basis="sz"',
        "group=",
        "by=",
        "SplineCategorical",
        'random_effects="population"',
        "unseen",
    ):
        assert required in interactions
