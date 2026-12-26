"""Tests for blank covariate values (``missing=``) inside interaction terms.

A categorical ``(missing)`` level gets its own cells or slice, a numeric slope margin reads its
training average, and blank curve, polynomial, ordered, or averaged-factor margins contribute 1.0.
"""

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional import NegativeBinomialLS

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


@pytest.mark.parametrize("beside", [polynomial, sg.cat])
def test_a_factors_blank_without_a_level_is_one_in_a_pair(beside):
    X, y, rows = book()
    X = X.assign(power=X.power.fillna(9.0), area=np.where(X.age.fillna(30) > 45, "old", "young"))
    column = "area" if beside is sg.cat else "power"
    region, other = sg.cat("region", missing="average"), beside(column)
    fitted = model(region, other, sg.interaction(region, other)).fit_reml(X, y, **rows)
    blank = X[X.region.isna()][:40]
    without = fitted.predict(blank) / fitted.predict(
        blank.assign(region=None, **{column: "old"})
        if beside is sg.cat
        else blank.assign(power=9.0)
    )
    base = fitted._specs["region"]._base_level
    there = blank.assign(region=base)
    at_base = fitted.predict(there) / fitted.predict(
        there.assign(**{column: "old"}) if beside is sg.cat else there.assign(power=9.0)
    )
    np.testing.assert_allclose(without, at_base, rtol=1e-12)


def crossed_books(claims):
    """Return ``(grid, rows, y, prices, link_se)`` with direct Poisson MLE predictions and link SEs.

    ``claims`` maps ``{region: {cover: (count, positives)}}``, with base levels first and ``None``
    for blanks; each blank carries the known levels' row shares and zero on every cross column.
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
    crossed = np.einsum("ij,ik->ijk", *mains).reshape(len(n), -1) * known.all(axis=1)[:, None]
    D = np.column_stack([np.ones(len(n)), *mains, crossed[:, crossed.any(axis=0)]])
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
        return sg.SuperLSS(family, family.mean(*terms), **options).fit(rows, y)
    return model(*terms, **options).fit(rows, y, tol=1e-10)


@pytest.mark.parametrize("discrete", EITHER)
@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_a_cell_without_claims_is_finite_where_averaged_blanks_have_some(engine, discrete):
    """Keep finite estimates and standard errors for a zero-response crossed cell tied down by averaged blank rows.

    If this fails, an identifiable cell raises a false separation warning, is refused under
    ``separation="error"``, or loses its standard error; removing responses on those blanks restores the warning.
    """
    claims = {
        "A": {"old": (400, 37), "new": (20, 0)},
        "B": {"old": (400, 54), "new": (60, 6)},
        None: {"old": (80, 10), "new": (30, 3)},
    }
    grid, rows, y, prices, errors = crossed_books(claims)
    options = {"discrete": discrete}
    fitted, said, _ = warned(lambda: crossed_fit(engine, rows, y, separation="error", **options))
    link, shown = (np.asarray(v).ravel() for v in fitted.predict_link(grid, se_fit=True))
    assert not said
    np.testing.assert_allclose(np.exp(link), prices, rtol=1e-6)
    np.testing.assert_allclose(shown, errors, rtol=1e-6)
    y = np.where(rows.region.isna() & (rows.cover == "new"), 0.0, y)
    with pytest.warns(sg.SeparationWarning, match="'A'.*'new'|'A:new'"):
        crossed_fit(engine, rows, y, **options)


ONE_COVER = {
    "A": {"old": (400, 42), "new": (190, 17)},
    "B": {"old": (300, 35), "new": (220, 26)},
    "C": {"new": (210, 41)},
    None: {"old": (120, 12), "new": (50, 4)},
}
# Blank-region claims fix a weighted sum of C and D, so both C:None and D:None remain
# identifiable even though neither has claims of its own.
TWO_NEW_REGIONS = {
    "A": {"old": (400, 40), "new": (140, 17)},
    "B": {"old": (290, 32), "new": (230, 29)},
    "C": {"new": (200, 39), None: (18, 0)},
    "D": {"new": (150, 21), None: (6, 0)},
    None: {"old": (120, 11), "new": (70, 7)},
}
# Region C and cover Z occur on the same rows (with equal shares on blanks), so only keeping
# their crossed cell distinguishes the blank rows from C:Z.
SAME_ROWS = {
    "A": {"X": (400, 40), "Y": (160, 16)},
    "B": {"X": (300, 30), "Y": (220, 26)},
    "C": {"Z": (200, 40)},
    None: {None: (100, 7)},
}

# Only cover is blank on A and B, so no blank row distinguishes C or D from its crossed cell:
# both crossed columns are data aliases and are dropped.
STILL_COPIES = {
    "A": {"old": (400, 40), "new": (140, 17), None: (90, 8)},
    "B": {"old": (290, 32), "new": (230, 29), None: (60, 9)},
    "C": {"new": (200, 39)},
    "D": {"new": (150, 21)},
}


@pytest.mark.parametrize("discrete", EITHER)
@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_a_level_sold_under_one_cover_keeps_its_cell_where_averaged_blanks_tell_it(
    engine, discrete
):
    """Keep crossed columns that averaged blank rows distinguish and drop true data aliases.

    If this fails, dropping an identifiable column biases blank-row predictions and understates their
    standard errors, or keeping a true data alias leaves redundant cells to the solver.
    """
    for claims, kept in ((ONE_COVER, 2), (TWO_NEW_REGIONS, 3), (SAME_ROWS, 2), (STILL_COPIES, 1)):
        grid, rows, y, prices, errors = crossed_books(claims)
        fitted = crossed_fit(engine, rows, y, discrete=discrete)
        if engine == "glm":
            assert len(fitted._interaction_specs["region:cover"]._pairs) == kept
        link, shown = (np.asarray(v).ravel() for v in fitted.predict_link(grid, se_fit=True))
        np.testing.assert_allclose(np.exp(link), prices, rtol=1e-4)
        np.testing.assert_allclose(shown, errors, rtol=1e-4)


@pytest.mark.parametrize("discrete", EITHER)
@pytest.mark.parametrize("engine", ["glm", "lss"])
def test_a_new_blank_row_the_training_rows_leave_open_has_no_standard_error(engine, discrete):
    """Warn and return NaN standard errors on averaged blank rows left open by nested levels.

    Regions C and D occur only under "new", so new blank rows reading them stay open unless blank
    training rows settle them; if this fails, an open price gets a confident standard error.
    """
    no_blanks = {name: {"old": (300, 31), "new": (200, 24)} for name in ("A", "B")}
    no_blanks["C"] = {"new": (200, 39)}
    average = [(None, "old"), (None, "new"), (None, None)]
    for claims, asked, left_open in (
        (no_blanks, [("B", None), ("C", None), *average], [1, 2, 3, 4]),
        (STILL_COPIES, [("B", None), ("C", None), ("D", None), *average], [1, 2, 3, 4, 5]),
        (ONE_COVER, [("B", None), ("C", None), *average], []),
        (TWO_NEW_REGIONS, [("B", None), ("C", None), ("D", None), *average], []),
    ):
        _, rows, y, *_ = crossed_books(claims)
        fitted = crossed_fit(engine, rows, y, discrete=discrete)
        asked = pd.DataFrame(asked, columns=["region", "cover"])
        (_, shown), said, _ = warned(lambda: fitted.predict_link(asked, se_fit=True))
        assert np.flatnonzero(np.isnan(np.asarray(shown).ravel())).tolist() == left_open
        assert bool(said) == bool(left_open)


def test_a_cover_sold_ten_times_keeps_its_cell_beside_averaged_blanks():
    """Keep a rare level's crossed cell when its one-in-a-million share in a blank row settles it.

    If this fails, a blank row with 199,999 claims shows roughly half its 1 / sqrt(claims)
    standard error (0.00108 instead of 0.00224).
    """
    sold = {("A", "X"): 458_000, ("A", "Z"): 90_000, ("C", "X"): 200_000, ("C", "Z"): 50_000}
    sold |= {("B", "Z"): 2_000, ("C", "Y"): 1, (None, "X"): 199_999, ("B", None): 2_000}
    grid, claims = pd.DataFrame([*sold], columns=["region", "cover"]), np.array([*sold.values()])
    rows, y = pd.concat([grid, grid], ignore_index=True), np.repeat([1.0, 0.0], len(grid))
    region, cover = (sg.cat(name, base=grid[name][0], missing="average") for name in grid)
    terms = region, cover, sg.interaction(region, cover)
    fitted = model(*terms, weight_semantics="frequency")
    fitted.fit(rows, y, sample_weight=np.r_[claims, 9 * claims], tol=1e-10)
    _, shown = fitted.predict_link(grid, se_fit=True)
    np.testing.assert_allclose(shown, claims**-0.5, rtol=1e-3)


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
