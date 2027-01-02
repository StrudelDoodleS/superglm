"""Tests for blank covariate values (``missing=``) inside interaction terms.

A categorical ``(missing)`` level gets its own cells or slice, a factor's blank without a level reads
every level's by its share, a numeric slope margin reads its training average, and blank curve,
polynomial or ordered margins contribute 1.0.
"""

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm._group_matrix._group_matrix_algebra import PassFactors
from superglm._group_matrix._lookup_tables import lookup_plan, table_centred_system
from superglm.distributional import NegativeBinomialLS
from superglm.distributional.family import COMPLETE_OBSERVATION
from superglm.distributional.solver.chunks import assemble_chunked_geometry
from superglm.distributional.weights import WeightContract, resolve_likelihood_weights

from .test_missing_level import EITHER, OPTION, in_turn, model, warned
from .test_missing_level_factors import typed

LEVEL = "(missing)"
MISSING = pytest.mark.parametrize("missing", OPTION)
BANDS = ["1", "2", "3", "4", "5"]


def book(n=1600):
    """Build a Poisson dataset with independent blanks in ``age``, ``power``, ``band``, and
    ``region``, plus row weights."""
    rng = np.random.default_rng(11)
    age, power = rng.integers(18, 81, n).astype(float), rng.integers(1, 21, n).astype(float)
    at, region = rng.integers(0, 5, n), rng.choice(["A", "B", "C", "D"], n, p=[0.4, 0.3, 0.2, 0.1])
    eta = 0.01 * age + 0.03 * power + 0.1 * at + (region == "B") * (0.02 * age - 0.8)
    weight = np.where(np.arange(n) % 19 == 0, 0.0, rng.uniform(0.3, 1.0, n))
    X = pd.DataFrame({"age": age, "power": power, "band": np.array(BANDS)[at], "region": region})
    for column, share in {"age": 0.1, "power": 0.08, "band": 0.12, "region": 0.15}.items():
        blank = (rng.random(n) < share) | (np.arange(n) == 0)
        X[column] = X[column].astype(object).where(~blank, None)
    X[["age", "power"]] = X[["age", "power"]].astype(float)
    y = rng.poisson(weight * np.exp(eta - 0.8)).astype(float)
    return X, y, {"sample_weight": weight}


KNOTS = {"age": [35.0, 50.0, 65.0], "power": [6.0, 12.0]}


def curve(column, **options):
    return sg.s(column, kind="ps", knots=KNOTS[column], **options)


def cubic(column, **options):
    return sg.s(column, k=6, **options)


def closed(column, **options):
    """Build a closed spline on ``column`` with period 63 over ``(17, 80)``."""
    turn = {"period": 63.0, "boundary": (17.0, 80.0), "knots": KNOTS[column]}
    return sg.s(column, **turn, **options)


def slope(column, **options):
    return sg.term(column, sg.Numeric(**options))


def polynomial(column, **options):
    return sg.term(column, sg.Polynomial(2, **options))


def band(column, **options):
    basis = sg.Spline(knots=["2", "4"])
    return sg.term(column, sg.OrderedCategorical(order=BANDS, basis=basis, **options))


# Interaction fixtures: blank curve, polynomial, or ordered margins contribute 1.0 (zero on the
# link scale), a categorical ``(missing)`` level gets its own slice or cell, and a slope margin
# reads its training average.
PAIRS = {
    "curve by level": (curve, "age", sg.cat, "region"),
    "polynomial by level": (polynomial, "age", sg.cat, "region"),
    "ordered by level": (band, "band", sg.cat, "region"),
    "surface": (curve, "age", curve, "power"),
    "ordered surface": (band, "band", cubic, "power"),
    "polynomial surface": (polynomial, "age", polynomial, "power"),
    "stretch by level": (curve, "age", sg.cat, "region"),
    "stretch of a surface": (curve, "age", curve, "power"),
    "closed surface": (closed, "age", cubic, "power"),
    "slope along a curve": (cubic, "age", slope, "power"),
    "slope along a closed curve": (closed, "age", slope, "power"),
    "slope along bands": (band, "band", slope, "power"),
    "slope by level": (slope, "power", sg.cat, "region"),
}


def pair(kind, missing="level"):
    one, left, other, right = PAIRS[kind]
    terms = one(left, missing=missing), other(right, missing=missing)
    crossed = (terms[0].below(50.0), terms[1]) if kind.startswith("stretch") else terms
    return [*terms, sg.interaction(*crossed)], [left, right]


def block(fitted):
    """Return the dense interaction columns from ``fitted`` on the training rows."""
    matrices = zip(fitted._groups, fitted._dm.group_matrices, strict=True)
    return np.hstack([m.toarray() for g, m in matrices if g.feature_name not in fitted._specs])


ROWS = "curve by level", "polynomial by level", "surface", "ordered surface", "stretch of a surface"
SLOPES = "slope along a curve", "slope along bands"


@in_turn("kind, discrete", [*ROWS, *SLOPES], EITHER)
def test_a_pair_is_that_of_the_rows_with_both_values(kind, discrete):
    X, y, rows = book()
    terms, columns = pair(kind)
    seen = X[columns].notna().to_numpy()
    # Blank ``region`` has its own slice; blank ``power`` reads its mean (zero in centred slopes).
    kept = seen[:, 0] if columns[1] == "region" or kind in SLOPES else seen.all(axis=1)
    fitted = model(*terms, discrete=discrete).fit(X, y, **rows)
    some = {name: values[kept] for name, values in rows.items()}
    alone = model(*terms, discrete=discrete).fit(X[kept], y[kept], **some)
    assert not block(fitted)[~kept].any()
    same = seen[kept].all(axis=1) if kind in SLOPES else slice(None)
    np.testing.assert_allclose(block(fitted)[kept][same], block(alone)[same], atol=1e-10)


def test_no_curve_of_a_level_is_held_where_the_fit_is_told_to_ignore_it():
    """Under ``separation="ignore"``, a level's curve with zero response above 50 is left unheld.

    Ignoring separation allows predictions in that zero-response range to drop well below the
    held fit.
    """
    X, y, _ = book()
    late = ((X.region == "D") & (X.age > 50.0)).to_numpy()
    y, family, price = np.where(late, 0.0, y), NegativeBinomialLS(), []
    for policy in ("warn", "ignore"):
        predictors = family.mean(*pair("curve by level")[0]), family.theta()
        built = sg.SuperLSS(family, *predictors, separation=policy)
        price.append(warned(lambda b=built: b.fit_reml(X, y).predict(X[late]))[0].mean())
    assert price[1] < 0.5 * price[0]


def test_a_polynomial_surface_multiplies_the_columns_of_its_terms():
    X, y, rows = book()
    terms, columns = pair("polynomial surface")
    fitted = model(*terms).fit(X, y, **rows)
    curves = [fitted._specs[name].transform(X[name].to_numpy())[:, :2] for name in columns]
    one, two = (
        np.where(X[[name]].isna(), 0.0, curve) for name, curve in zip(columns, curves, strict=True)
    )
    both = np.einsum("ij,ik->ijk", one, two).reshape(len(X), -1)
    np.testing.assert_allclose(block(fitted), both, atol=1e-12)


@in_turn("kind, discrete, missing", PAIRS, EITHER, OPTION)
def test_a_pair_is_priced_as_it_was_fitted(kind, discrete, missing):
    X, y, rows = book()
    terms, columns = pair(kind, missing)
    fitted = model(*terms, discrete=discrete).fit_reml(X, y, **rows)
    eta = fitted._dm.matvec(fitted.result.beta) + fitted._solver_result.intercept
    np.testing.assert_allclose(np.log(fitted.predict(X)), eta, atol=1e-10)
    blank = X[columns[0]].isna().to_numpy()
    np.testing.assert_allclose(fitted.predict(X[blank]), fitted.predict(X)[blank], rtol=1e-13)


def test_a_surface_on_many_values_is_priced_as_it_was_fitted():
    """A dense row-by-row tensor surface zeroes blank rows and predicts its fitted linear predictor.

    Continuous jitter prevents row-support compression so the uncompressed surface path runs.
    """
    X, y, rows = book()
    X[["age", "power"]] += np.random.default_rng(6).random((len(X), 2))
    terms, columns = pair("surface")
    fitted = model(*terms).fit(X, y, **rows)
    assert not block(fitted)[X[columns].isna().any(axis=1)].any()
    eta = fitted._dm.matvec(fitted.result.beta) + fitted._solver_result.intercept
    np.testing.assert_allclose(np.log(fitted.predict(X)), eta, atol=1e-10)


@in_turn("beside, missing", ["factor", "slope"], OPTION)
def test_a_slopes_blank_is_its_average_value_in_a_pair(beside, missing):
    X, y, rows = book()
    age, other = slope("age", missing=missing), sg.cat("region", missing="level")
    if beside == "slope":
        other = slope("power", missing=missing)
    fitted = model(age, other, sg.interaction(age, other)).fit(X, y, **rows)
    # Numeric slope averages count each positive-weight non-blank row once.
    means = X[["age", "power"]][rows["sample_weight"] > 0].mean()
    hand = typed(X, LEVEL).fillna(means.to_dict())
    hand = hand.assign(no_age=X.age.isna() * 1.0, no_power=X.power.isna() * 1.0)
    twins = slope("age"), sg.cat("region") if beside == "factor" else slope("power")
    flags = ["no_age"] + ["no_power"] * (beside == "slope") if missing == "level" else []
    twin = model(*twins, *flags, sg.interaction(*twins)).fit(hand, y, **rows)
    np.testing.assert_allclose(fitted.predict(X), twin.predict(hand), rtol=1e-9)


@in_turn("beside, discrete", [cubic, slope, polynomial, sg.cat], EITHER)
def test_a_factors_missing_level_is_crossed_as_any_level(beside, discrete):
    X, y, rows = book()
    X = X.assign(power=X.power.fillna(9.0), area=np.where(X.age.fillna(30) > 45, "old", "young"))
    other = beside("area" if beside is sg.cat else "power")
    region, plain = sg.cat("region", missing="level"), sg.cat("region")
    fitted, twin = (
        model(term, other, sg.interaction(term, other), discrete=discrete).fit_reml(
            frame, y, **rows
        )
        for term, frame in ((region, X), (plain, typed(X)))
    )
    np.testing.assert_allclose(fitted.predict(X), twin.predict(typed(X)), rtol=1e-8)


# Partners of an averaged factor: the partner's term, its column and whether the fit smooths it.
PARTNERS = {
    "slope": (slope, "power", False),
    "polynomial": (polynomial, "age", False),
    "factor": (sg.cat, "area", False),
    "curve": (cubic, "age", True),
}


def averaged_pair(kind, base, discrete=False, engine="glm"):
    """Fit ``region`` (blank at the average, reference level ``base``) crossed with a partner.

    Returns the fit, the training rows and each level's share of ``region``'s weighted rows.
    """
    X, y, rows = book()
    other, column, smooth = PARTNERS[kind]
    X, weight = X.assign(power=X.power.fillna(9.0), age=X.age.fillna(30.0)), rows["sample_weight"]
    X["area"] = np.where(X.age > 50.0, "old", np.where(X.age > 30.0, "mid", "young"))
    region, other = sg.cat("region", base=base, missing="average"), other(column)
    terms = region, other, sg.interaction(other, region)
    if engine == "lss":
        X, y, rows = X[weight > 0], y[weight > 0], {}
        weight, family = np.ones(len(X)), sg.PoissonLS()
        fitted = sg.SuperLSS(family, family.mean(*terms), discrete=discrete)
    else:
        fitted = model(*terms, discrete=discrete)
    tight = {} if smooth or engine == "lss" else {"tol": 1e-12}
    fitted = (fitted.fit_reml if smooth else fitted.fit)(X, y, **rows, **tight)
    return (
        fitted,
        X,
        pd.Series(weight).groupby(X.region.to_numpy()).sum() / weight[X.region.notna()].sum(),
    )


@in_turn("kind, engine, discrete", PARTNERS, ["glm", "lss"], EITHER)
def test_a_factors_blank_reads_its_levels_average_in_a_pair(kind, engine, discrete):
    """A blank's linear predictor is the share-weighted average of what each level predicts there.

    If this fails, a blank reads the reference level's slope, curve or cell: choosing another
    reference moves its price, and its standard error, by a factor of several.
    """
    price, error = [], []
    for base in ("A", "D"):
        fitted, X, share = averaged_pair(kind, base, discrete, engine)
        blank = X[X.region.isna()][:60]
        link, shown = (np.asarray(v).ravel() for v in fitted.predict_link(blank, se_fit=True))
        levels = [
            np.ravel(fitted.predict_link(blank.assign(region=level))) for level in share.index
        ]
        np.testing.assert_allclose(link, share.to_numpy() @ levels, rtol=1e-9, atol=1e-9)
        moves = fitted.explain(blank, reference=X.iloc[[0]]).parameters[0].moves.values()
        start = np.ravel(fitted.predict_link(X.iloc[[0]]))
        np.testing.assert_allclose(start + sum(map(np.ravel, moves)), link, atol=1e-9)
        price, error = [*price, link], [*error, shown]
    # A smoothed curve per level is pulled towards the reference level's: no price is free of it.
    if not PARTNERS[kind][2]:
        np.testing.assert_allclose(*price, atol=1e-6)
        np.testing.assert_allclose(*error, rtol=1e-5)


def claims_by_year(blanks):
    """Return rows of ten years: region B has claims in year 0 alone, a blank ``blanks[year]``."""
    claims = {"A": 20 + np.arange(10), "B": 16 * (np.arange(10) == 0), None: blanks}
    size = {"A": 100, "B": 100, None: 40}
    rows = [(r, t, i < claims[r][t]) for r in claims for t in range(10) for i in range(size[r])]
    X = pd.DataFrame(rows, columns=["region", "years", "y"]).astype({"years": float, "y": float})
    X["age"] = np.random.default_rng(16).integers(18, 76, len(X)).astype(float)
    return X, X.pop("y").to_numpy()


@in_turn("kind, engine", [slope, cubic], ["glm", "lss"])
def test_claims_on_blank_rows_tell_of_every_levels_slope(kind, engine):
    """NEON: Blank rows have claims in every year, which a slope of B alone could not follow.

    The reference gives the shares by hand, as numbers. If this fails, B's slope is held as if no row
    told of it, and the price of a blank in year 9 is 0.0007 with base A and 0.053 with base B.
    """
    X, y = claims_by_year(np.full(10, 6))
    hand = X.assign(b=np.where(X.region.isna(), 0.5, X.region == "B"))
    hand["b_years"] = hand.b * hand.years
    asked = X[X.years == 9.0].drop_duplicates("region").assign(age=40.0).index
    direct = model(slope("years"), "b", "b_years", cubic("age")).fit_reml(hand, y)
    wanted, known = direct.predict_link(hand.loc[asked], se_fit=True)
    for base in "AB":
        terms = sg.cat("region", base=base, missing="average"), kind("years"), cubic("age")
        terms, family = (*terms, sg.interaction(terms[1], terms[0])), sg.PoissonLS()
        built = model(*terms) if engine == "glm" else sg.SuperLSS(family, family.mean(*terms))
        ((link, error), said, _) = warned(
            lambda b=built: b.fit_reml(X, y).predict_link(X.loc[asked], se_fit=True)
        )
        assert not said
        # A smoothed curve may bend, and is pulled towards the base's.
        straight = kind is slope
        np.testing.assert_allclose(np.ravel(link), wanted, atol=1e-4 if straight else 0.9)
        np.testing.assert_allclose(np.ravel(error), known, rtol=1e-3 if straight else 0.5)


def test_a_blank_beside_a_held_slope_reads_it_where_it_is_held():
    """No row of B or of a blank has a claim after year 0, so B's slope runs off and is held.

    If this fails, a blank is no average of the levels beside a held slope, the deviance is not that
    of the predictions, or a rating table gives a blank's price as one factor per year, which is
    right only between the ends of the hold.
    """
    X, y = claims_by_year(6 * (np.arange(10) == 0))
    terms = sg.cat("region", base="A", missing="average"), slope("years")
    asked = pd.DataFrame({"region": None, "years": [0.0, 5.0, 9.0, 30.0], "age": 40.0})

    def late(X):
        return X.region.eq("B") & (X.years > 4.0)

    young = X.region.notna() & ~late(X)
    for rows in (slice(None), young):
        share = X[rows].region.value_counts(normalize=True)
        with pytest.warns(sg.SeparationWarning, match="per-level slope"):
            fitted = model(*terms, cubic("age"), sg.interaction(*terms[::-1]))
            fitted.fit_reml(X[rows], y[rows])
        blank, a, b = (fitted.predict_link(asked.assign(region=at)) for at in (None, "A", "B"))
        np.testing.assert_allclose(blank, share["A"] * a + share["B"] * b, atol=1e-10)
        mean, claim = fitted.predict(X[rows]), y[rows] > 0.0  # Each claim counts 1.
        deviance = 2.0 * (np.sum(mean - y[rows]) - np.sum(np.log(mean[claim])))
        np.testing.assert_allclose(fitted.result.deviance, deviance, rtol=1e-9)
    with pytest.raises(NotImplementedError, match="'years:region' cannot be exported"):
        fitted.rating_table_payload(X[young], y[young], impact_bins=())
    # NEON: A blank with a slope of its own is one more level of the table, beside B's held slope.
    X, y = claims_by_year(np.full(10, 6))
    X, y = X[~late(X)], y[~late(X)]
    own = sg.cat("region", base="A", missing="level"), slope("years")
    fitted = warned(lambda: model(*own, sg.interaction(*own[::-1])).fit(X, y))[0]
    (block,) = fitted.rating_table_payload(X, y, impact_bins=()).interactions
    blank, a = (fitted.predict_link(asked[:2].assign(region=at)) for at in (None, "A"))
    factors = block.table.set_index("region").Relativity
    np.testing.assert_allclose(factors[LEVEL] ** (5.0 / block.per), np.exp(np.diff(blank - a)))


def shared_blanks(seed):
    """Return rows and terms: two or three pairs by factors whose blank rows agree or not.

    By ``seed % 4`` the factors have the same rows at every level and blank, none in common off
    their bases (or ten of them), rows of one's levels on the other's blanks, or rows drawn apart.
    ``x`` and ``z`` have equal values in another order, as two whole-number columns do.
    """
    rng, n = np.random.default_rng(seed), 400
    a, b = rng.choice([*"pqrs", None], n), rng.choice([*"uvw", None], n)
    if seed % 4 == 0:
        b = np.array([{"p": "u", "q": "v", "r": "w", "s": "u"}.get(level) for level in a])
    elif seed % 4 == 1:
        odd, few = np.arange(n) % 2 == 1, np.arange(n) < 10 * (seed % 8 == 5)
        a, b = np.where(odd | few, a, "p"), np.where(odd & ~few, "u", b)
    elif seed % 4 == 2:
        b = np.where(np.isin(a, [*"qrs"]), "u", rng.choice([*"uvw"], n))
    x = (np.arange(n) % rng.integers(8, 20)).astype(float)
    X = pd.DataFrame({"x": rng.permutation(x), "z": rng.permutation(x), "a": a, "b": b})
    some = {"missing": "average"}
    made = {"a": sg.cat("a", base="p", **some), "b": sg.cat("b", base="u", **some)}
    made |= {"x": cubic("x"), "z": cubic("z")}
    pairs = [("x", "a"), ("z", "a"), ("x", "b"), ("z", "b"), ("a", "b")]
    picked = [pairs[i] for i in rng.choice(5, rng.integers(2, 4), replace=False)]
    terms = [*made.values(), *(sg.interaction(made[one], made[two]) for one, two in picked)]
    return rng, X, rng.poisson(1.0, n).astype(float), terms


def assert_near(found, wanted, size):
    """Compare within 1e-10 of ``size``, the sum of the absolute terms of ``wanted`` or a bound."""
    assert np.max(np.abs(found - wanted) - 1e-10 * size) <= 0.0


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("discrete", EITHER)
@pytest.mark.parametrize("seed", range(10))
def test_products_of_pairs_that_share_blank_rows_are_those_of_dense_arrays(seed, discrete):
    """Pin that ``Xb``, ``X'Wz`` and ``X'WX`` are the expanded design's, whatever route forms them.

    NEON: Blank rows are read once for all the levels that share them. If this fails, one pair reads
    another's blank rows or products, and prices and errors are wrong without a warning.
    """
    rng, X, y, terms = shared_blanks(seed)
    fitted = model(*terms, discrete=discrete, spline_penalty=0.1).fit(X, y)
    dm, beta = fitted._dm, fitted.result.beta
    D = np.hstack([np.asarray(each.toarray()) for each in dm.group_matrices])
    size = np.abs(D) @ np.abs(beta) + 1.0
    assert_near(D @ beta + fitted._solver_result.intercept, fitted.predict_link(X), size)
    assert_near(dm.matvec(beta), D @ beta, size)
    plan = lookup_plan(dm)
    for W in (np.ones(dm.n), rng.integers(1, 8, dm.n).astype(float), rng.normal(0.4, 1.0, dm.n)):
        z, root = rng.normal(size=dm.n), np.sqrt(np.abs(W) @ D**2)
        side, entry = root * np.sqrt(np.abs(W) @ z**2), np.outer(root, root)
        found = dm.execution_plan.moments(W, rhs=(W * z,), signed=True)
        assert_near(found.gram, D.T @ (W[:, None] * D), entry)
        assert_near(found.xt_rhs[0], D.T @ (W * z), side)
        if plan is not None and (tables := table_centred_system(plan, dm, W, z, W.sum())):
            mean = W @ D / W.sum()
            more = 1.0 + np.sqrt(np.abs(W).sum()) * np.max(np.abs(mean) / (root + 1e-300))
            assert_near(tables[1], D.T @ (W[:, None] * (D - mean)), more**2 * entry)
            assert_near(tables[2], (D - mean).T @ (W * z), more * side)
    # The same terms on a SuperLSS mean: a Poisson's row weights are its weights times its mean.
    weight, family = rng.integers(1, 5, dm.n).astype(float), sg.PoissonLS()
    lss = sg.SuperLSS(
        family, family.mean(*terms), discrete=discrete, weight_semantics="frequency"
    ).fit(X, y, weight, lambdas=0.1)
    layout, contract = lss._require_fitted().layout, WeightContract(semantics="frequency")
    weights = resolve_likelihood_weights(weight, n_observations=dm.n, contract=contract)
    blocks = [np.asarray(m.toarray()) for m in layout.predictors[0].design.group_matrices]
    D = np.hstack([np.ones((dm.n, 1)), *blocks])
    beta = 0.1 * rng.normal(size=D.shape[1])
    found = assemble_chunked_geometry(
        family,
        layout,
        y,
        family.bind_likelihood(y, weights, COMPLETE_OBSERVATION),
        beta,
        penalty=np.zeros((D.shape[1],) * 2),
        chunk_size="auto",
        curvature_source="observed",
        pass_factors=PassFactors(),
    )
    W = weight * np.exp(D @ beta)
    entry = np.sqrt(np.outer(W @ D**2, W @ D**2))
    assert_near(found.data_curvature, D.T @ (W[:, None] * D), entry)
    score = D.T @ (weight * y - W)
    assert_near(np.abs(found.score_data), np.abs(score), np.abs(D).T @ (weight * y + W))


def test_levels_that_share_blank_rows_are_one_term_of_the_lookup_tables():
    """NEON: The curves of a factor's levels are one term, and a pair's cells are read as levels are.

    If this fails, every product is still right, and large fits are slower.
    """
    curve, factor = (averaged_pair(kind, "A", True)[0]._dm for kind in ("curve", "factor"))
    assert len(lookup_plan(curve).terms) == 3 and lookup_plan(factor).terms[-1].cells


def crossed_books(claims):
    """Return ``(grid, rows, y, prices, link_se)`` with direct Poisson MLE predictions and link SEs.

    ``claims`` maps ``{region: {cover: (count, positives)}}``, with base levels first and ``None``
    for blanks. NEON: A blank carries the known levels' row shares, and is a sum of the rows of the
    cells with claims that keeps them: their products on those cells, corrected by least squares in
    the cells' rows. A cell without claims is left out of the fit. NEON: A level with no cell with
    claims keeps an effect of its own beside a blank, and that row is one more in the sum.
    """
    cells = [(r, c, *claims[r][c]) for r in claims for c in claims[r]]
    grid = pd.DataFrame(cells, columns=["region", "cover", "policies", "claims"])
    rows = grid.loc[grid.index.repeat(grid.policies)].reset_index(drop=True)
    y = np.concatenate([np.arange(n) < k for n, k in zip(grid.policies, grid.claims)]).astype(float)
    n, k = grid.policies.to_numpy(float), grid.claims.to_numpy(float)
    known, mains = grid[["region", "cover"]].notna().to_numpy(), []
    for at, column in enumerate(["region", "cover"]):
        own = np.array([grid[column] == level for level in grid[column].dropna().unique()[1:]]).T
        mains.append(np.where(known[:, [at]], own, n @ own / n[known[:, at]].sum()))
    crossed = np.einsum("ij,ik->ijk", *mains).reshape(len(n), -1)
    cell = known.all(axis=1)
    one, two = (np.column_stack([1.0 - main.sum(axis=1), main]) for main in mains)
    told, own = cell & (k > 0), np.column_stack([one * known[:, [0]], two * known[:, [1]]])
    alone = (known.sum(axis=1) == 1) & (own @ own[told].any(axis=0) == 0.0)
    crossed[alone], told = 0.0, told | alone
    margins, root = np.column_stack([one, two])[told].T, np.sqrt(n[told])
    for blank in np.flatnonzero(~cell & ~alone):
        weights = (one[blank] @ one[told].T) * (two[blank] @ two[told].T)
        short = np.append(one[blank], two[blank]) - margins @ weights
        weights += root * np.linalg.lstsq(margins * root, short, rcond=1e-9)[0]
        crossed[blank] = weights @ crossed[told]
    D = np.column_stack([np.ones(len(n)), *mains, crossed[:, crossed[cell].any(0)]])
    n = np.where(cell & ~told, 0.0, n)
    b = np.r_[np.log(k.sum() / n.sum()), np.zeros(D.shape[1] - 1)]
    for _ in range(50):
        mean = n * np.exp(D @ b)
        b = b + np.linalg.pinv(D.T @ (mean[:, None] * D), hermitian=True) @ D.T @ (k - mean)
    inverse = np.linalg.pinv(D.T @ (mean[:, None] * D), hermitian=True)
    errors = np.sqrt(np.sum(D @ inverse * D, axis=1))
    return grid[["region", "cover"]], rows[["region", "cover"]], y, np.exp(D @ b), errors


def crossed_fit(engine, rows, y, **options):
    region, cover = (
        sg.cat(name, base=rows[name][0], missing="average") for name in ("region", "cover")
    )
    terms, family = (region, cover, sg.interaction(region, cover)), sg.PoissonLS()
    if engine == "lss":
        return sg.SuperLSS(family, family.mean(*terms), **options).fit(rows, y, inner_tol=1e-10)
    return model(*terms, **options).fit(rows, y, tol=1e-10)


@in_turn("engine, blanks, discrete", ["glm", "lss"], [False, True], EITHER)
def test_a_cell_without_claims_and_a_blank_beside_it_leave_each_other_alone(
    engine, blanks, discrete
):
    """NEON: Region A has no claims under "new": a blank there reads the other cells, for any base.

    If this fails, the blank's price collapses with the cell's, or blank training rows with claims
    give the cell a finite estimate that none of its own rows supports.
    """
    claims = {
        "A": {"old": (400, 37), "new": (20, 0)},
        "B": {"old": (400, 54), "new": (60, 6)},
        "C": {"old": (300, 31), "new": (90, 12)},
    }
    claims |= {None: {"old": (80, 10), "new": (30, 3)}} if blanks else {}
    asked = pd.DataFrame({"region": [None, None], "cover": ["old", "new"]})
    price, error = [], []
    for regions in (["A", "B", "C"], ["C", "B", "A"]):
        ordered = {region: claims[region] for region in [*regions, *([None] if blanks else [])]}
        grid, rows, y, prices, errors = crossed_books(ordered)
        with pytest.warns(sg.SeparationWarning, match="'A'.*'new'|'A:new'"):
            fitted = crossed_fit(engine, rows, y, discrete=discrete)
        told = ~((grid.region == "A") & (grid.cover == "new")).to_numpy()
        (link, shown), *_ = warned(lambda: fitted.predict_link(grid, se_fit=True))
        np.testing.assert_allclose(np.exp(np.ravel(link))[told], prices[told], rtol=1e-6)
        np.testing.assert_allclose(np.ravel(shown)[told], errors[told], rtol=1e-5)
        assert np.exp(np.ravel(link)[~told]) < 1e-4 and np.isnan(np.ravel(shown)[~told])
        link, shown = fitted.predict_link(asked, se_fit=True)
        price, error = [*price, np.ravel(link)], [*error, np.ravel(shown)]
    np.testing.assert_allclose(*price, atol=1e-6)
    np.testing.assert_allclose(*error, rtol=1e-5)
    assert np.all(np.exp(price[0]) > 0.08) and np.all(np.isfinite(error))


@in_turn("family, cap", [("poisson", (0.5, None)), ("binomial", (None, 2.0))])
def test_a_cap_gives_no_cell_an_estimate_of_its_own(family, cap):
    """NEON: Base region A has no claims under "new", or claims alone: a cap on B and C holds neither.

    If this fails, a blank reads the cell where the fit stopped, and its price is 0.003 for 0.12, or
    0.98 for 0.50.
    """
    claims = {
        "A": {"old": (400, 200), "new": (60, 0)},
        "B": {"old": (400, 240), "new": (100, 55)},
        "C": {"old": (300, 150), "new": (90, 50)},
    }
    _, rows, y, *_ = crossed_books(claims)
    y = y if cap[0] else 1.0 - y
    asked, found = pd.DataFrame({"region": None, "cover": ["old", "new"]}), []
    for rule in ({}, {"constraint": sg.Constraint.fit.cap(*cap).with_interactions}):
        terms = sg.cat("region", base="A", missing="average", **rule), sg.cat("cover", base="old")
        built = sg.SuperGLM(
            family=family, selection_penalty=0.0, terms=[*terms, sg.interaction(*terms)]
        )
        found.append(warned(lambda b=built: b.fit(rows, y).predict_link(asked, se_fit=True))[0])
    np.testing.assert_allclose(found[1], found[0], rtol=1e-4)
    assert np.all(np.isfinite(found))


def test_a_blank_reads_a_region_without_claims_where_a_cap_holds_it():
    """NEON: Region C has no claims, and its cap holds it at half of region A beside either cover.

    If this fails, a blank takes C's share of the region's own effect without its share of the cells,
    so its price is no average of the regions' and it has no standard error.
    """
    claims = {
        "A": {"old": (400, 37), "new": (200, 24)},
        "B": {"old": (400, 54), "new": (60, 6)},
        "C": {"old": (100, 0), "new": (50, 0)},
    }
    _, rows, y, *_ = crossed_books(claims)
    floor = sg.Constraint.fit.cap(0.5, None).with_interactions
    region = sg.cat("region", base="A", missing="average", constraint=floor)
    cover = sg.cat("cover", base="old")
    fitted = model(region, cover, sg.interaction(region, cover)).fit(rows, y, tol=1e-10)
    asked = pd.DataFrame({"region": [None, None], "cover": ["old", "new"]})
    link, shown = fitted.predict_link(asked, se_fit=True)
    levels = [fitted.predict_link(asked.assign(region=name)) for name in "ABC"]
    np.testing.assert_allclose(link, np.array([600, 460, 150]) / 1210 @ levels, atol=1e-9)
    np.testing.assert_allclose(levels[2] - levels[0], np.log(0.5), atol=1e-6)
    assert np.all(np.isfinite(shown))


ONE_COVER = {
    "A": {"old": (400, 42), "new": (190, 17)},
    "B": {"old": (300, 35), "new": (220, 26)},
    "C": {"new": (210, 41)},
    None: {"old": (120, 12), "new": (50, 4)},
}
TWO_NEW_REGIONS = {
    "A": {"old": (400, 40), "new": (140, 17)},
    "B": {"old": (290, 32), "new": (230, 29)},
    "C": {"new": (200, 39), None: (18, 0)},
    "D": {"new": (150, 21), None: (6, 0)},
    None: {"old": (120, 11), "new": (70, 7)},
}
# NEON: Region C and cover Z have no cell in common with the others. Their shares are equal, so a
# blank in both factors still reads every cell.
SAME_ROWS = {
    "A": {"X": (400, 40), "Y": (160, 16)},
    "B": {"X": (300, 30), "Y": (220, 26)},
    "C": {"Z": (200, 40)},
    None: {None: (100, 7)},
}
# NEON: No row of region C gives its cover.
NO_COVER_GIVEN = {
    "A": {"X": (300, 30), "Y": (200, 66)},
    "B": {"X": (250, 75), "Y": (200, 20)},
    "C": {None: (100, 20)},
    None: {"X": (40, 9), "Y": (90, 15)},
}
# NEON: Every claim of region C is on a row without a cover.
CLAIMS_BESIDE_BLANKS = {
    "A": {"old": (400, 42), "new": (190, 17)},
    "B": {"old": (300, 35), "new": (220, 26)},
    "C": {"old": (30, 0), "new": (20, 0), None: (40, 6)},
}
# NEON: No region has both covers.
IN_PARTS = {
    "A": {"old": (400, 40)},
    "B": {"old": (290, 32)},
    "C": {"new": (200, 39)},
    "D": {"new": (150, 21)},
}


@pytest.mark.parametrize("discrete", EITHER)
@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_a_level_sold_under_one_cover_beside_averaged_blanks_matches_a_direct_fit(engine, discrete):
    """NEON: Compare prices and errors with a direct fit where some pairs of levels have no rows.

    If this fails, blank rows read a pair nobody has as the base level's, or move the cells' own
    prices through a column that was dropped as a copy.
    """
    for claims in (ONE_COVER, TWO_NEW_REGIONS, SAME_ROWS, NO_COVER_GIVEN):
        grid, rows, y, prices, errors = crossed_books(claims)
        fitted = crossed_fit(engine, rows, y, discrete=discrete)
        link, shown = (np.asarray(v).ravel() for v in fitted.predict_link(grid, se_fit=True))
        np.testing.assert_allclose(np.exp(link), prices, rtol=1e-4)
        np.testing.assert_allclose(shown, errors, rtol=1e-4)


@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_a_blanks_own_effect_is_open_where_the_base_region_lacks_a_cover(engine):
    """NEON: Region A is never sold "new", so no row gives "new" an effect of its own beside A.

    If this fails, the share of it that a blank cover reads is reported with a standard error, while
    the effect of "new" itself has none.
    """
    claims = {
        "A": {"old": (400, 42)},
        "B": ONE_COVER["B"],
        "C": ONE_COVER["A"],
        None: ONE_COVER[None],
    }
    _, rows, y, *_ = crossed_books(claims)
    fitted = crossed_fit(engine, rows, y)
    pairs = [("C", "new"), ("B", None), (None, "new"), (None, None), ("B", "old"), (None, "old")]
    asked = pd.DataFrame(pairs, columns=["region", "cover"])
    (_, error), *_ = warned(lambda: fitted.term_contributions(asked, reference=None, se_fit=True))
    is_open = [[False, True, True]] * 4 + [[False] * 3] * 2
    np.testing.assert_array_equal(np.isnan(error.to_numpy(float)[:, -3:]), is_open)
    # Region C has no "old" row, so beside "old" a blank region's effect is open, and so is the rest
    # of its price, the pair's.
    _, rows, y, *_ = crossed_books(ONE_COVER)
    fitted = crossed_fit(engine, rows, y)
    (_, error), *_ = warned(lambda: fitted.term_contributions(asked, reference=None, se_fit=True))
    is_open = [[True, False, True], [False] * 3, *[[True, False, True]] * 2, [False] * 3]
    is_open += [[True, False, True]]
    np.testing.assert_array_equal(np.isnan(error.to_numpy(float)[:, -3:]), is_open)


def test_an_unseen_region_leaves_the_error_of_a_blank_in_the_same_frame():
    """NEON: The blank region's effect, cell and errors are those it has on its own.

    If this fails, one new region in a file takes the pair's standard error off every blank row, and
    the warning counts those rows as rows of the new region.
    """
    _, rows, y, *_ = crossed_books(ONE_COVER)
    region = sg.cat("region", base="A", missing="average", unseen="base")
    cover = sg.cat("cover", base="new", missing="average")
    fitted = model(region, cover, sg.interaction(region, cover)).fit(rows, y)
    asked = pd.DataFrame({"region": [None, None, "Z"], "cover": ["old", None, "old"]})
    parts = {"reference": None, "se_fit": True}
    with pytest.warns(sg.NonEstimablePredictionWarning, match="'Z'") as said:
        together = fitted.term_contributions(asked, **parts)
    assert [each.message.rows.tolist() for each in said] == [[2]]
    for beside, alone in zip(together, fitted.term_contributions(asked[:2], **parts), strict=True):
        np.testing.assert_allclose(beside[:2], alone, rtol=1e-12)
        assert np.isfinite(alone.to_numpy(float)).all()


@pytest.mark.parametrize("discrete", EITHER)
@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_a_blank_that_reads_parts_of_a_table_with_no_level_in_common_has_no_error(engine, discrete):
    """NEON: Warn once at the fit, and return NaN errors, with or without such blanks in training.

    Where no region has both covers, nothing says how the covers compare, so the price of a blank
    region beside either follows from the base levels. Where one region has both, every blank is
    settled, but for a region whose claims are all on rows without a cover: it shares one effect
    between those rows and its cell beside the base. If this fails, an open price gets a confident
    error, or a settled one gets none.
    """
    blanks = {None: {"old": (120, 12), "new": (50, 4)}}
    nested = {name: ONE_COVER[name] for name in "ABC"}
    average = [(None, "old"), (None, "new"), (None, None)]
    for claims, asked, left_open in (
        (IN_PARTS, average, [0, 1]),
        (IN_PARTS | blanks, average[:2], [0, 1]),
        (nested, [("B", None), ("C", None), *average], []),
        (TWO_NEW_REGIONS, [("B", None), ("C", None), ("D", None), *average], []),
        (CLAIMS_BESIDE_BLANKS, [("A", None), ("C", None), *average], [1]),
    ):
        _, rows, y, *_ = crossed_books(claims)
        fitted, told, _ = warned(lambda r=rows, y=y: crossed_fit(engine, r, y, discrete=discrete))
        told = [text for text in told if "'region:cover'" in text and "missing='level'" in text]
        assert len(told) == bool(left_open)
        asked = pd.DataFrame(asked, columns=["region", "cover"])
        (_, shown), said, _ = warned(lambda: fitted.predict_link(asked, se_fit=True))
        assert np.flatnonzero(np.isnan(np.asarray(shown).ravel())).tolist() == left_open
        assert bool(said) == bool(left_open)


@in_turn("kind, discrete", ["curve by level", "surface", "slope along a closed curve"], EITHER)
def test_a_pair_of_each_parameter_is_priced_as_it_was_fitted(kind, discrete):
    X, y, rows = book()
    # SuperLSS stores fitted eta for positive-weight rows only.
    live = rows["sample_weight"] > 0
    family, terms = NegativeBinomialLS(), pair(kind)[0]
    lss = sg.SuperLSS(family, family.mean(*terms), family.theta(*terms), discrete=discrete)
    lss.fit_reml(X, y, np.ceil(rows["sample_weight"]), max_reml_iter=5)
    eta = lss._model.fit_state.solver_result.eta
    np.testing.assert_allclose(lss._model.predict_eta(X)[live], eta, atol=1e-10)


@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_a_level_with_no_value_of_the_curves_column_has_no_curve(engine):
    """A factor level whose rows are all blank in the curve column gets no interaction curve.

    Predicting with a non-blank value in that level warns and returns NaN error, while a blank
    stays estimable because the interaction contributes zero there.
    """
    X, y, _ = book()
    X["age"], X["region"] = X.age.where(X.region != "D"), X.region.fillna("A")
    age, region = curve("age", missing="level"), sg.cat("region")
    terms, family = (age, region, sg.interaction(age, region)), NegativeBinomialLS()
    fitted = model(*terms)
    if engine == "lss":
        fitted = sg.SuperLSS(family, family.mean(*terms), family.theta())
    fitted.fit_reml(X, y)
    quote = pd.DataFrame({"age": [40.0, np.nan], "region": ["D", "D"]})
    (_, errors), said, _ = warned(lambda: fitted.predict_link(quote, se_fit=True))
    errors = np.asarray(errors).reshape(2, -1)[:, 0]
    assert np.isnan(errors[0]) and np.isfinite(errors[1])
    why = "no training rows for this level: "
    assert [text for text in said if why in text and "'age:region' 'D'" in text]


def test_two_columns_never_filled_in_together_make_no_pair():
    X, y, rows = book()
    X["power"] = X.power.fillna(9.0).where(X.age.isna())
    terms, _ = pair("surface")
    with pytest.raises(ValueError, match="no row has a value in both"):
        model(*terms).fit(X, y, **rows)


def test_a_pair_that_no_row_fills_is_not_screened():
    X, y, rows = book()
    X["power"] = X.power.fillna(9.0).where(X.age.isna())
    terms = cubic("age", missing="average"), cubic("power", missing="average")
    table = model(*terms).fit_reml(X, y, **rows).screen_interactions(X, y, **rows)
    assert np.isnan(table.statistic[0]) and table.rows_left_out[0] == len(X)


@MISSING
def test_a_pair_is_screened_on_the_rows_with_both_values(missing):
    X, y, rows = book()
    numbers = cubic("age", missing=missing), slope("power", missing=missing)
    factors = band("band", missing=missing), sg.cat("region", missing=missing)
    fitted = model(*numbers, *factors).fit_reml(X, y, **rows)
    table = fitted.screen_interactions(X, y, **rows)
    values = {"age": 40.0, "power": 3.0, "band": "2"}
    for _, row in table.iterrows():
        names = [row.feature_a, row.feature_b]
        filled = X.fillna({name: values[name] for name in names if name != "region"})
        gap = X[[name for name in names if name != "region"]].isna().any(axis=1).to_numpy()
        without = np.where(gap, 0.0, rows["sample_weight"])
        options = {"candidates": [tuple(names)], "phi": table.attrs["phi"]}
        hand = fitted.screen_interactions(filled, y, without, **options)
        np.testing.assert_allclose(row.statistic, hand.statistic[0], rtol=1e-9)
        assert row.rows_left_out == gap.sum()
    assert len(table) == 6
