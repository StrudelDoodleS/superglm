"""An interaction on a stretch of a term: exactly 1.0 outside it, on the link scale."""

import copy
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
import sklearn.base

import superglm as sg
from superglm import Spline

KINDS = ("cr", "ps", "bs")
AGES = np.arange(18.0, 91.0)
NAME = "Interaction 'DrivAge:Area'"


def _fade(age, start=26.0, end=30.0):
    """1 up to ``start``, falling smoothly to 0 at ``end``."""
    t = np.clip((end - np.asarray(age, dtype=float)) / (end - start), 0.0, 1.0)
    return t**3 * (10 - 15 * t + 6 * t**2)


# ── The margin ────────────────────────────────────────────────────────────────


def _parent(kind, x, weight=None, **options):
    spec = Spline(kind=kind, **{"k": 10, **options})
    spec.build(x, weight)
    return spec


def _margin(kind, lo=None, hi=30.0, *, x=AGES, weight=None, **options):
    from superglm.features._stretch import stretch_margin

    parent = _parent(kind, x, weight, **options)
    return stretch_margin(parent, x, weight, lo, hi, column="DrivAge", name=NAME)


def _rows(margin, x):
    from superglm.features._stretch import stretch_rows

    return stretch_rows(margin, np.asarray(x, dtype=float)) @ margin._interaction_projection


@pytest.mark.parametrize("kind", KINDS)
def test_the_margin_is_exactly_zero_outside_the_stretch(kind):
    below = _rows(_margin(kind), [30.0, 30.5, 60.0, 90.0, 500.0, 29.0])
    assert not below[:5].any() and below[5].any()
    above = _rows(_margin(kind, 70.0, None), [70.0, 69.5, 18.0, -40.0, 71.0])
    assert not above[:4].any() and above[4].any()
    within = _rows(_margin(kind, 25.0, 40.0), [25.0, 40.0, 18.0, 90.0, 32.0])
    assert not within[:4].any() and within[4].any()


@pytest.mark.parametrize(
    "kind, degree",
    [("cr", 3), ("ps", 3), ("bs", 3), ("ps", 2), ("bs", 2), ("ps", 1)],
)
@pytest.mark.parametrize("ends", [(None, 30.0), (70.0, None), (25.0, 40.0)])
def test_the_margin_fades_as_smoothly_as_its_degree_allows(kind, degree, ends):
    """Value and every derivative below the degree are zero at each stretch end."""
    from superglm.features._spline_ranges import derivative_design

    options = {} if kind == "cr" else {"degree": degree}
    margin = _margin(kind, *ends, **options)
    Z, width = margin._interaction_projection, margin._hi - margin._lo
    assert Z.shape[1] >= 1
    for end in (end for end in ends if end is not None):
        for order in range(degree):
            row = derivative_design(margin._knots, degree, np.array([end]), order) @ Z
            assert np.abs(row).max() <= 1e-9 / width**order, (end, order)
        if degree < 3:
            # A spline of lower degree has a corner in its next derivative there.
            corner = derivative_design(margin._knots, degree, np.array([end]), degree) @ Z
            assert np.abs(corner).max() > 1e-3 / width**degree


@pytest.mark.parametrize("kind", KINDS)
def test_the_margin_is_not_centred(kind):
    """It holds a loading on the whole stretch, which a centred margin cannot."""
    ages = np.arange(18.0, 30.0)
    target = 0.3 * _fade(ages)
    B = _rows(_margin(kind), ages)
    fitted = B @ np.linalg.lstsq(B, target, rcond=None)[0]
    assert np.abs(fitted - target).max() < 0.05


@pytest.mark.parametrize(
    "kind, options, nullity",
    [
        ("cr", {}, 0),
        ("ps", {}, 0),
        ("bs", {}, 0),
        ("ps", {"m": 4}, 1),
        ("ps", {"degree": 1}, 1),
    ],
)
def test_the_penalty_keeps_the_directions_the_fade_leaves_it(kind, options, nullity):
    """A cubic margin with a second-order penalty has no unpenalised direction; others may."""
    margin = _margin(kind, **options)
    Z = margin._interaction_projection
    values = np.linalg.eigvalsh(Z.T @ margin._build_penalty() @ Z)
    assert np.count_nonzero(values <= 1e-8 * values[-1]) == nullity


@pytest.mark.parametrize("m, nullity", [(1, 1), (2, 2), (3, 2)])
def test_a_margin_that_is_a_straight_line_has_no_second_derivative_penalty(m, nullity):
    """Two levels leave a natural spline no knot, and so a straight line. A penalty on its
    second derivative or a higher one is zero, not the rounding of one."""
    from superglm.features._spline_build import tensor_marginal_info
    from superglm.features._stretch import stretch_margin

    x = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    parent = _parent("cr", x, k=5, m=m)
    margin = stretch_margin(parent, x, None, None, 0.2, column="Band", name=NAME, levels=True)
    info = tensor_marginal_info(margin, x)
    assert info.K_eff == 2
    if nullity == 2:
        assert not margin._build_penalty().any() and not info.penalty.any()
        assert info.penalty_nullity == 2
    else:
        assert np.linalg.matrix_rank(info.penalty) == 1


@pytest.mark.parametrize("policy", ["clip", "extend", "error"])
def test_the_parents_policy_applies_at_the_free_end_only(policy):
    margin = _margin("cr", extrapolation=policy)
    assert not _rows(margin, [45.0, 500.0]).any()
    if policy == "error":
        with pytest.raises(ValueError, match="outside training range"):
            _rows(margin, [10.0])
    else:
        held = np.allclose(_rows(margin, [10.0]), _rows(margin, [18.0]))
        assert held == (policy == "clip")


def test_the_margin_keeps_the_parents_k_on_the_rows_inside():
    """Knots are placed on the rows inside: ten below 30 are spread over 18 to 30."""
    for kind, width in (("cr", 8), ("ps", 7), ("bs", 7)):
        margin = _margin(kind, knot_strategy="quantile")
        assert margin._interaction_projection.shape[1] == width
        interior = margin.fitted_knots
        assert interior.min() > 18.0 and interior.max() < 30.0
        assert (margin._lo, margin._hi) == (18.0, 30.0)


def test_a_short_stretch_gets_no_more_columns_than_its_distinct_values():
    x = np.concatenate([np.repeat([18.0, 19.0, 20.0], 5), AGES[3:]])
    for kind in KINDS:
        margin = _margin(kind, hi=21.0, x=x)
        assert margin._interaction_projection.shape[1] == 3
    # Rows of zero weight are not values the fit sees.
    weight = np.where(x == 19.0, 0.0, 1.0)
    assert _margin("ps", hi=21.0, x=x, weight=weight)._interaction_projection.shape[1] == 2


def test_stated_knots_inside_the_stretch_are_the_margins():
    margin = _margin("ps", knots=[22.0, 26.0, 40.0, 60.0], k=None)
    assert margin.fitted_knots.tolist() == [22.0, 26.0]
    # None of the stated knots lies inside: the margin is one polynomial piece.
    lone = _margin("ps", knots=[40.0, 60.0], k=None)
    assert lone.fitted_knots.size == 0 and lone._interaction_projection.shape[1] == 1


@pytest.mark.parametrize("kind, width", [("cr", 1), ("ps", None), ("bs", None)])
def test_two_ends_can_leave_no_coefficient(kind, width):
    """A message names k, the remedy; the generic dependent-rows error does not."""
    if width is not None:
        margin = _margin(kind, 25.0, 40.0, k=5)
        assert margin._interaction_projection.shape[1] == width
        return
    with pytest.raises(
        ValueError, match="'DrivAge' within 25 to 40 leaves no coefficient.*raise k"
    ):
        _margin(kind, 25.0, 40.0, k=5)


def test_a_step_function_cannot_fade_to_nothing_at_an_end():
    """A set of levels has no fade, so a basis of degree 0 carries one."""
    from superglm.features._stretch import stretch_margin, stretch_rows

    for lo, hi in ((None, 30.0), (70.0, None), (25.0, 40.0)):
        with pytest.raises(ValueError, match="'DrivAge' is a spline of degree 0.*at least 1"):
            _margin("ps", lo, hi, degree=0, m=1)
    x = np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    parent = _parent("ps", x, k=4, degree=0, m=1)
    margin = stretch_margin(parent, x, None, None, 0.4, column="Band", name=NAME, levels=True)
    rows = stretch_rows(margin, x)
    assert rows[:3].any(axis=1).all() and not rows[3:].any()


@pytest.mark.parametrize("knots", [[40.0, 50.0, 60.0, 70.0], [24.0, 50.0, 60.0, 70.0]])
def test_too_few_stated_knots_for_the_penalty_order_says_what_to_change(knots):
    """A penalty of order 3 on a spline of degree 1 needs two knots."""
    inside = sum(knot < 30.0 for knot in knots)
    with pytest.raises(
        ValueError,
        match=f"m=3 on a spline of degree 1 needs at least 2 of the knots stated for 'DrivAge' "
        f"inside the stretch, which holds {inside}; state more there, lower m, or give k",
    ):
        _margin("ps", k=None, knots=knots, degree=1, m=3)
    assert _margin("ps", k=None, knots=[22.0, 26.0, 50.0], degree=1, m=3).fitted_knots.size == 2
    assert _margin("ps", k=6, degree=1, m=3).fitted_knots.size >= 2


def test_a_parent_that_cannot_give_a_stretch_margin_is_refused():
    from superglm.features._spline_ranges import PolynomialRange

    cases = [
        ("ns", {}, "NaturalSpline"),
        ("cr_cardinal", {}, "CardinalCRSpline"),
        ("ps", {"m": (1, 2)}, r"m=\(1, 2\)"),
        ("bs", {"polynomial_ranges": [PolynomialRange(60.0, 90.0, degree=1)]}, "polynomial ranges"),
    ]
    for kind, options, named in cases:
        with pytest.raises(NotImplementedError, match=f"a stretch needs.*{named}"):
            _margin(kind, **options)


# ── Which ends are kept ───────────────────────────────────────────────────────


def _kept(lo, hi, x=AGES, weight=None):
    from superglm.features._stretch import kept_stretch

    return kept_stretch(x, weight, lo, hi, column="DrivAge", name=NAME)


def test_an_end_on_the_boundary_of_the_data_is_kept():
    assert _kept(None, 90.0) == (None, 90.0)
    assert _kept(18.0, None) == (18.0, None)
    assert _kept(18.0, 90.0) == (18.0, 90.0)


def test_an_end_no_row_lies_beyond_is_dropped_with_a_warning():
    with pytest.warns(UserWarning, match=r"within\(10, 30\) starts below.*fitted as below\(30\)"):
        assert _kept(10.0, 30.0) == (None, 30.0)
    with pytest.warns(UserWarning, match=r"within\(70, 95\) ends above.*fitted as above\(70\)"):
        assert _kept(70.0, 95.0) == (70.0, None)


def test_a_stretch_that_holds_no_row_or_every_row_is_refused():
    with pytest.raises(ValueError, match="no row of 'DrivAge' lies below 10.*18 to 90"):
        _kept(None, 10.0)
    with pytest.raises(ValueError, match="no row of 'DrivAge' lies within 30.2 to 30.8"):
        _kept(30.2, 30.8)
    with pytest.raises(ValueError, match="every row of 'DrivAge' lies below 95.*whole term"):
        _kept(None, 95.0)
    with pytest.raises(ValueError, match=r"every row of 'DrivAge' lies within 10 to 95"):
        _kept(10.0, 95.0)


def test_rows_of_zero_weight_do_not_decide_which_ends_are_kept():
    weight = np.where(AGES == 90.0, 0.0, 1.0)
    with pytest.raises(ValueError, match="every row of 'DrivAge' lies below 90"):
        _kept(None, 90.0, weight=weight)
    weight = np.where(AGES < 30.0, 0.0, 2.0)
    with pytest.raises(ValueError, match="no row of 'DrivAge' lies below 30.*30 to 90"):
        _kept(None, 30.0, weight=weight)


def test_a_wider_stated_boundary_does_not_stand_in_for_rows():
    """The parent's boundary is 0 to 120; its rows run from 18 to 90."""
    from superglm.features._stretch import stretch_margin

    parent = _parent("cr", AGES, boundary=(0.0, 120.0))
    with pytest.raises(ValueError, match="every row of 'DrivAge' lies below 95"):
        _kept(None, 95.0)
    margin = stretch_margin(parent, AGES, None, None, 30.0, column="DrivAge", name=NAME)
    assert (margin._lo, margin._hi) == (0.0, 30.0)


# ── Binned rows stay on their own side ────────────────────────────────────────


@pytest.mark.parametrize("ends", [(None, 0.43), (0.25, None), (0.25, 0.43)])
@pytest.mark.parametrize("n_bins", [2, 4, 16])
def test_a_binned_row_is_read_on_its_own_side_of_each_end(ends, n_bins):
    """A row on an end, or beside it in a coarse bin, never reads the other side's basis."""
    from superglm.features._stretch import binned_by_side, stretch_rows

    x = np.arange(101.0) / 100.0
    weight = np.where(np.arange(101) % 3 == 0, 5.0, 0.5)
    margin = _margin("ps", *ends, x=x, weight=weight)
    lo, hi, _ = margin._stretch_inside
    support, index = binned_by_side(x, n_bins, weight, margin._knots, margin._stretch_inside)
    inside = (x > lo) & (x < hi)
    assert np.array_equal((support[index] > lo) & (support[index] < hi), inside)
    design = (stretch_rows(margin, support) @ margin._interaction_projection)[index]
    assert not design[~inside].any() and design[inside].any(axis=1).all()
    assert np.all(np.diff(support) > 0)


# ── A spline-by-level interaction on a stretch, in SuperGLM ───────────────────

CASES = [(k, d, m) for k in KINDS for d in (False, True) for m in ("fit", "fit_reml")]
PAIR = "DrivAge:Area"


@pytest.fixture(scope="module")
def book():
    """Poisson, log link. Area B is 1.10 against A at every age, and a further 1.5 below 26
    that fades to nothing at 30; area C is 0.9 at every age."""
    rng = np.random.default_rng(20261209)
    n = 20_000
    young = rng.uniform(size=n) < 0.35
    age = np.where(young, rng.integers(18, 30, size=n), rng.integers(30, 91, size=n)).astype(float)
    area = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    eta = -0.3 + 0.6 * np.exp(-(age - 18.0) / 12.0)
    eta += (area == "B") * (np.log(1.10) + np.log(1.5) * _fade(age)) + (area == "C") * np.log(0.9)
    X = pd.DataFrame({"DrivAge": age, "VehPower": rng.uniform(4.0, 15.0, size=n), "Area": area})
    return X, rng.poisson(np.exp(eta)).astype(float)


def _declared(kind="cr", stretch=("below", 30), *, extra=(), name=None, **age_options):
    age = sg.s("DrivAge", kind=kind, **{"k": 10, **age_options})
    area = sg.cat("Area", base="A")
    on = getattr(age, stretch[0])(*stretch[1:])
    return [age, area, *extra, sg.interaction(on, area, name=name)]


@pytest.fixture(scope="module")
def fitted(book):
    """Each configuration fitted once for every test that reads it."""
    X, y = book
    fits = {}

    def fit(kind="cr", discrete=False, method="fit", stretch=("below", 30)):
        key = (kind, discrete, method, stretch)
        if key not in fits:
            model = sg.SuperGLM(family="poisson", discrete=discrete, terms=_declared(kind, stretch))
            fits[key] = getattr(model, method)(X, y)
        return fits[key]

    return fit


def _own(model, ages, level, name=PAIR):
    """The interaction's own contribution on the link scale, for rows of ``level`` at ``ages``."""
    groups = [g for g in model._groups if g.feature_name == name]
    beta = np.concatenate([model.result.beta[g.sl] for g in groups])
    ages = np.asarray(ages, dtype=float)
    return model._interaction_specs[name].score(ages, np.full(ages.size, level), beta)


def _prediction(model, ages, level):
    ages = np.asarray(ages, dtype=float)
    return model.predict(pd.DataFrame({"DrivAge": ages, "VehPower": 9.0, "Area": level}))


@pytest.mark.parametrize("kind, discrete, method", CASES)
def test_the_interaction_is_exactly_one_outside_the_stretch(fitted, kind, discrete, method):
    """Its own contribution is zero at 30, beyond it and beyond the training range."""
    model = fitted(kind, discrete, method)
    outside = np.array([30.0, 31.0, 45.0, 90.0, 120.0])
    for level in ("B", "C"):
        assert not _own(model, outside, level).any()
    curves = model.reconstruct_feature(PAIR)
    assert (curves["x"][0], curves["x"][-1]) == (18.0, 90.0)
    for level in ("B", "C"):
        assert np.all(curves["per_level"][level]["relativity"][curves["x"] >= 30.0] == 1.0)
    # Under the log link the level's prediction against the base is then its own relativity.
    ratio = _prediction(model, outside[:4], "B") / _prediction(model, outside[:4], "A")
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)
    assert 1.02 < ratio[0] < 1.20


@pytest.mark.parametrize("kind, discrete, method", CASES)
def test_a_loading_inside_the_stretch_is_fitted(fitted, kind, discrete, method):
    """Area B is 1.5 dearer below 26 than from 30 on; a centred or empty block cannot say so."""
    model = fitted(kind, discrete, method)
    inside = np.exp(_own(model, np.arange(18.0, 26.0), "B"))
    assert 1.3 <= inside.mean() <= 1.7
    assert abs(_own(model, [29.999], "B")[0]) < 1e-6 < abs(_own(model, [29.0], "B")[0])


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("stretch", [("within", 6.0, 11.0), ("above", 11.0), ("below", 6.0)])
def test_the_training_design_is_zero_outside_for_any_coefficients(book, stretch, discrete):
    """On a continuous column in few bins, with a row on each end and unequal weights."""
    X, y = book
    X = X.iloc[:4000].copy()
    X.loc[X.index[:2], "VehPower"] = [6.0, 11.0]
    weight = np.where(np.arange(len(X)) % 3 == 0, 4.0, 0.5)
    power, area = sg.s("VehPower", k=10), sg.cat("Area", base="A")
    on = getattr(power, stretch[0])(*stretch[1:])
    model = sg.SuperGLM(
        family="poisson", discrete=discrete, n_bins=8, terms=[power, area, sg.interaction(on, area)]
    ).fit(X, y[:4000], sample_weight=weight)
    beta = np.zeros(len(model.result.beta))
    for group in (g for g in model._groups if g.feature_name == "VehPower:Area"):
        beta[group.sl] = np.linspace(1.0, 2.0, group.size)
    eta = model._dm.matvec(beta)
    x = X["VehPower"].to_numpy()
    lo, hi = {"within": stretch[1:], "above": (stretch[1], np.inf), "below": (-np.inf, stretch[1])}[
        stretch[0]
    ]
    active = (x > lo) & (x < hi) & (X["Area"] != "A").to_numpy()
    assert not eta[~active].any()
    assert np.count_nonzero(eta[active]) > 0.99 * active.sum()


def test_above_and_within(fitted):
    old = fitted(stretch=("above", 70))
    assert not _own(old, [18.0, 40.0, 70.0, 5.0], "B").any()
    assert np.abs(_own(old, np.arange(72.0, 90.0), "B")).max() > 1e-3
    mid = fitted(stretch=("within", 25, 40))
    assert not _own(mid, [18.0, 25.0, 40.0, 80.0], "B").any()
    assert np.abs(_own(mid, np.arange(26.0, 40.0), "B")).max() > 1e-3
    assert "on DrivAge above 70: 1.0 up to 70" in str(old.summary())
    assert "on DrivAge within 25 to 40: 1.0 outside it" in str(mid.summary())


@pytest.mark.parametrize(
    "options, nullity",
    [({"kind": "cr"}, 0), ({"kind": "ps"}, 0), ({"kind": "ps", "m": 4}, 1), ({"degree": 1}, 1)],
)
def test_reml_removes_an_unneeded_level_only_where_the_penalty_reaches_all_of_it(
    book, options, nullity
):
    """Area C has no interaction. Its block's EDF goes to zero where the margin's penalty has
    no unpenalised direction, and stays at that direction where it has one."""
    X, y = book
    kind = options.pop("kind", "ps")
    model = sg.SuperGLM(family="poisson", terms=_declared(kind, **options)).fit_reml(X, y)
    edf = {row.name: row.edf for row in model.summary()._coef_rows}[f"{PAIR}[C]"]
    assert edf < 0.05 if nullity == 0 else edf >= 0.95
    assert not _own(model, [30.0, 60.0, 120.0], "C").any()
    assert np.exp(_own(model, np.arange(18.0, 26.0), "B")).mean() >= 1.3


@pytest.mark.parametrize("kind", KINDS)
def test_an_unsmoothed_fit_is_exactly_one_outside_the_stretch(book, kind):
    X, y = book
    model = sg.SuperGLM(family="poisson", spline_penalty=0.0, terms=_declared(kind)).fit(X, y)
    assert not _own(model, [30.0, 60.0, 120.0], "B").any()
    assert np.exp(_own(model, np.arange(18.0, 26.0), "B")).mean() >= 1.3


@pytest.mark.parametrize("smoothing", [{}, {"spline_penalty": 0.0}], ids=["smoothed", "unsmoothed"])
def test_a_stretch_of_three_values_fits_three_columns_a_level(book, smoothing):
    X, y = book
    terms = _declared(stretch=("below", 21))
    model = sg.SuperGLM(family="poisson", terms=terms, **smoothing).fit(X, y)
    assert [g.size for g in model._groups if g.feature_name == PAIR] == [3, 3]
    assert not _own(model, [21.0, 40.0], "B").any() and _own(model, [18.0, 19.0, 20.0], "B").all()


# ── What the reports say ──────────────────────────────────────────────────────


def test_every_report_says_where_the_interaction_applies(fitted):
    model = fitted()
    text = "on DrivAge below 30: 1.0 from 30 upward"
    summary = model.summary()
    assert text in str(summary) and text in summary._repr_html_()
    assert summary.to_dict()["stretches"] == {PAIR: text}
    assert model.term_inference(PAIR).stretch == text
    rows = {row.name: row.stretch for row in summary._coef_rows}
    assert rows[f"{PAIR}[B]"] == rows[f"{PAIR}[C]"] == text
    assert rows["Area[B]"] is None and rows["Intercept"] is None


def test_the_reports_use_the_interactions_name_and_the_ends_the_fit_kept(book):
    X, y = book
    terms = _declared(stretch=("within", 10, 30), name="young by area")
    with pytest.warns(UserWarning, match=r"'young by area': within\(10, 30\) starts below"):
        model = sg.SuperGLM(family="poisson", terms=terms).fit(X, y)
    text = "on DrivAge below 30: 1.0 from 30 upward"
    assert model.summary().to_dict()["stretches"] == {"young by area": text}
    assert model.term_inference("young by area").stretch == text
    assert not _own(model, [30.0, 60.0], "B", name="young by area").any()


# ── Saved models, clones and refits ───────────────────────────────────────────


def test_a_saved_model_keeps_the_stretch(book, fitted):
    X, _ = book
    model = fitted("cr", True, "fit_reml")
    loaded = pickle.loads(pickle.dumps(model))
    new = pd.DataFrame({"DrivAge": [20.5, 29.9, 30.0, 64.5], "VehPower": 7.0, "Area": "B"})
    assert np.array_equal(loaded.predict(new), model.predict(new))
    assert np.array_equal(loaded.predict(X), model.predict(X))
    assert not _own(loaded, [30.0, 64.5], "B").any() and _own(loaded, [20.5], "B").any()
    assert loaded.summary().to_dict()["stretches"] == model.summary().to_dict()["stretches"]


def test_a_model_saved_before_stretches_predicts_and_reports_as_it_did(book):
    """A whole-term interaction whose saved state holds none of the stretch's fields."""
    X, y = book
    age, area = sg.s("DrivAge", k=10), sg.cat("Area", base="A")
    model = sg.SuperGLM(family="poisson", terms=[age, area, sg.interaction(age, area)]).fit(X, y)
    expected = model.predict(X)
    spec = model._interaction_specs[PAIR]
    for holder in (spec, spec._spline_spec):
        for field in (
            "_stretch",
            "_levels_inside_only",
            "_base_outside_only",
            "_stretch_rows",
            "_stretch_inside",
            "_straight_margin",
        ):
            holder.__dict__.pop(field, None)
    loaded = pickle.loads(pickle.dumps(model))
    assert np.array_equal(loaded.predict(X), expected)
    summary = loaded.summary()
    assert "stretches" not in summary.to_dict() and "1.0 from" not in str(summary)
    assert all(row.stretch is None for row in summary._coef_rows)
    assert loaded.term_inference(PAIR).stretch is None


def test_a_refit_without_an_unrelated_term_keeps_the_stretch(book):
    """drop1 drops VehPower; its reduced fit is the model declared without it, stretch kept."""
    X, y = book
    model = sg.SuperGLM(family="poisson", terms=_declared(extra=[sg.s("VehPower", k=6)])).fit(X, y)
    reduced = sg.SuperGLM(family="poisson", terms=_declared()).fit(X, y)
    table = model.drop1(X, y).set_index("feature")
    assert table.loc["VehPower", "deviance_reduced"] == pytest.approx(
        reduced.result.deviance, rel=1e-9
    )


def test_a_cloned_estimator_fits_the_stretch(book):
    from superglm.sklearn import SuperGLMRegressor

    X, y = book
    estimator = sklearn.base.clone(SuperGLMRegressor(family="poisson", terms=_declared()))
    estimator.fit(X, y)
    model = estimator.model_ if hasattr(estimator, "model_") else estimator._model
    assert not _own(model, [30.0, 60.0], "B").any() and _own(model, [20.0], "B").any()


def test_an_unfitted_clone_and_each_fold_fit_the_stretch(book, fitted):
    """A fold places the stretch on its own rows: one fold has no row from 60 up, so
    within(10, 60) keeps neither end there and is refused, where below(30) still fits."""
    from sklearn.model_selection import KFold, PredefinedSplit

    X, y = book
    model = fitted()
    assert np.array_equal(model.clone_unfitted().fit(X, y).result.beta, model.result.beta)
    folds = sg.cross_validate(
        model, X, y, cv=KFold(2, shuffle=True, random_state=0), return_estimators=True
    )
    for fold in folds.estimators:
        assert not _own(fold, [30.0, 60.0], "B").any() and _own(fold, [20.0], "B").any()
    wide = sg.SuperGLM(family="poisson", terms=_declared(stretch=("within", 10, 60)))
    young_only = PredefinedSplit(np.where(X["DrivAge"] < 60, -1, 0))
    with pytest.raises(ValueError, match="every row of 'DrivAge' lies within 10 to 60"):
        sg.cross_validate(wide, X, y, cv=young_only, error_score="raise")


def test_an_unpenalised_refit_and_a_path_keep_the_stretch(book):
    """The path's last point has the interaction active; the refit keeps both parents."""
    X, y = book
    model = sg.SuperGLM(family="poisson", penalty=sg.GroupLasso(lambda1=0.01), terms=_declared())
    model.fit_path(X, y, lambda_seq=[0.05, 0.002])
    refit = model.refit_unpenalised(X, y)
    for fit in (model, refit):
        assert not _own(fit, [30.0, 45.0, 120.0], "B").any()
        assert np.exp(_own(fit, np.arange(18.0, 26.0), "B")).mean() > 1.2
    assert (
        refit._interaction_specs[PAIR].stretch_text()
        == model.summary().to_dict()["stretches"][PAIR]
    )


def test_a_repair_of_a_parent_leaves_the_interaction_on_its_stretch(book):
    """The parent's curve is repaired after the fit; the interaction's own curve is not moved."""
    X, y = book
    rule = sg.Constraint.postfit.decreasing
    model = sg.SuperGLM(family="poisson", terms=_declared("ps", constraint=rule)).fit(X, y)
    ages = np.arange(18.0, 91.0)
    before, rising = _own(model, ages, "B"), np.diff(_prediction(model, ages, "A")).max()
    model.apply_shape_postfit(X)
    assert rising > 1e-3 and np.diff(_prediction(model, ages, "A")).max() <= 1e-12
    np.testing.assert_allclose(_own(model, ages, "B"), before, rtol=0, atol=1e-12)
    assert not before[ages >= 30.0].any() and before[ages < 29.0].all()
    assert not _own(model, [120.0], "B").any()


# ── Prediction outside the fitted range ───────────────────────────────────────


@pytest.mark.parametrize("policy", ["clip", "extend", "error"])
def test_each_extrapolation_policy_acts_at_the_free_end_only(book, policy):
    """Beyond the stretch end the interaction is 1.0 whatever the policy; the parent's own
    refusal of a value outside its range still stands."""
    X, y = book
    model = sg.SuperGLM(family="poisson", terms=_declared(extrapolation=policy)).fit(X, y)
    assert not _own(model, [30.0, 60.0, 90.0, 110.0], "B").any()
    if policy == "error":
        with pytest.raises(ValueError, match="outside training range"):
            _prediction(model, [110.0], "B")
        with pytest.raises(ValueError, match="outside training range"):
            _own(model, [10.0], "B")
        return
    assert _prediction(model, [110.0], "B")[0] / _prediction(model, [110.0], "A")[
        0
    ] == pytest.approx(
        _prediction(model, [45.0], "B")[0] / _prediction(model, [45.0], "A")[0], rel=1e-12
    )
    held = _own(model, [10.0], "B")[0] == _own(model, [18.0], "B")[0]
    assert held == (policy == "clip") and _own(model, [10.0], "B")[0] != 0.0


# ── Stretches of one pair of columns ──────────────────────────────────────────

BANDS = [f"B{i}" for i in range(1, 7)]


def _band_terms(*stretches, order=BANDS):
    band = sg.term("Band", sg.OrderedCategorical(order=order, basis=Spline(k=5)))
    area = sg.cat("Area", base="A")
    pairs = [
        sg.interaction(getattr(band, word)(*ends), area, name=f"{word}{i}")
        for i, (word, *ends) in enumerate(stretches)
    ]
    return [band, area, *pairs]


def test_two_spellings_of_one_stretch_are_one_declaration():
    from superglm.terms import normalize_terms

    terms = _band_terms(("below", 20), ("below", "20"), order=[10, 20, 0, 30])
    with pytest.raises(ValueError, match="'below0' and 'below1' are on the same stretch.*one"):
        normalize_terms(terms)


def test_stretches_that_hold_every_level_once_are_refused():
    """Each holds the constant on its levels, so together they repeat the partner's own effect."""
    from superglm.terms import normalize_terms

    for stretches, named in [
        ((("below", "B3"), ("above", "B4")), "'below0', 'above1'"),
        (
            (("below", "B2"), ("within", "B3", "B4"), ("above", "B5")),
            "'below0', 'within1', 'above2'",
        ),
        ((("within", "B2", "B5"), ("above", "B4"), ("below", "B3")), "'below2', 'above1'"),
    ]:
        with pytest.raises(ValueError, match=f"{named} are.*hold every one.*'Area' on its own"):
            normalize_terms(_band_terms(*stretches))
    band, power = _band_terms()[0], sg.s("VehPower", k=6)
    sets = [band.below("B3"), band.above("B4")]
    pairs = [sg.interaction(on, power, name=f"p{i}") for i, on in enumerate(sets)]
    with pytest.raises(ValueError, match="'p0', 'p1' are.*hold every one.*'VehPower' on its own"):
        normalize_terms([band, power, *pairs])


def test_stretches_that_need_not_repeat_the_partner_are_left_to_the_fit():
    """Sets that share a level, that leave one out, or beside a partner on a stretch of its own."""
    from superglm.terms import normalize_terms

    for stretches in [
        (("below", "B3"), ("above", "B5")),
        (("below", "B4"), ("above", "B3")),
        (("below", "B3"), ("above", "B3")),
    ]:
        assert len(normalize_terms(_band_terms(*stretches)).interaction_specs) == 2
    band, power = _band_terms()[0], sg.s("VehPower", k=6)
    sets = [band.below("B3"), band.above("B4")]
    pairs = [sg.interaction(on, power.above(11), name=f"p{i}") for i, on in enumerate(sets)]
    assert len(normalize_terms([band, power, *pairs]).interaction_specs) == 2
    # A tensor that states its own knots crosses the sets with another curve than the partner's.
    pairs = [
        sg.interaction(sg.TensorInteraction("Band", "VehPower", n_knots=(3, 7), stretch=on), name=n)
        for n, on in (("low", ((None, "B3"), None)), ("high", (("B4", None), None)))
    ]
    assert len(normalize_terms([band, power, *pairs]).interaction_specs) == 2


def test_stretches_that_come_out_the_same_on_the_rows_are_refused(book):
    """within(10, 30) loses its lower end, which no row lies beyond, and is then below(30)."""
    X, y = book
    age, area = sg.s("DrivAge", k=10), sg.cat("Area", base="A")
    pairs = [
        sg.interaction(age.below(30), area, name="young"),
        sg.interaction(age.within(10, 30), area, name="also young"),
    ]
    model = sg.SuperGLM(family="poisson", terms=[age, area, *pairs])
    with (
        pytest.warns(UserWarning, match="fitted as below"),
        pytest.raises(ValueError, match="'young' and 'also young' are both on DrivAge below 30"),
    ):
        model.fit(X, y)


def test_two_stretches_of_one_pair_fit_side_by_side(book):
    X, y = book
    age, area = sg.s("DrivAge", k=10), sg.cat("Area", base="A")
    pairs = [
        sg.interaction(age.below(30), area, name="young"),
        sg.interaction(age.above(70), area, name="old"),
    ]
    model = sg.SuperGLM(family="poisson", terms=[age, area, *pairs]).fit(X, y)
    assert not _own(model, [30.0, 50.0, 80.0], "B", name="young").any()
    assert not _own(model, [20.0, 50.0, 70.0], "B", name="old").any()
    assert (
        _own(model, [20.0], "B", name="young").any() and _own(model, [80.0], "B", name="old").any()
    )
    assert model.summary().to_dict()["stretches"] == {
        "young": "on DrivAge below 30: 1.0 from 30 upward",
        "old": "on DrivAge above 70: 1.0 up to 70",
    }


def test_a_level_with_no_row_on_one_side_of_the_end(book):
    """C has no row inside the stretch and D none outside: the fit finishes, C's interaction
    is 1.0 everywhere, and the summary says the data do not place D's own relativity."""
    X, y = book
    X = X.copy()
    young = X["DrivAge"] < 30
    X.loc[(X["Area"] == "C") & young, "Area"] = "A"
    X.loc[(X["Area"] == "A") & young & (np.arange(len(X)) % 4 == 0), "Area"] = "D"
    for method in ("fit", "fit_reml"):
        model = getattr(sg.SuperGLM(family="poisson", terms=_declared()), method)(X, y)
        assert np.isfinite(model.predict(X)).all()
        assert np.abs(_own(model, np.arange(18.0, 91.0), "C")).max() <= 1e-8
        assert not _own(model, [30.0, 60.0], "D").any()
        text = model.summary().to_dict()["stretches"][PAIR]
        assert text == (
            "on DrivAge below 30: 1.0 from 30 upward. Area 'D' has no row outside the stretch, "
            "so the data do not determine its relativity there"
        )
        assert "Area 'D' has no row outside the stretch" in " ".join(str(model.summary()).split())


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_base_with_no_row_inside_the_stretch_is_named(book, method, discrete):
    """A is the base. With none of its rows below 30, what every other level has in common
    there is the age curve's as much as the interaction's."""
    X, y = book
    told = (X["DrivAge"] >= 30).to_numpy() | (X["Area"] != "A").to_numpy()
    model = sg.SuperGLM(family="poisson", discrete=discrete, terms=_declared())
    model = getattr(model, method)(X[told], y[told])
    text = (
        "on DrivAge below 30: 1.0 from 30 upward. Area 'A', the base, has no row inside the "
        "stretch, so the data do not separate this interaction from the DrivAge curve there"
    )
    loaded = pickle.loads(pickle.dumps(model))
    for fit in (model, loaded):
        assert fit.summary().to_dict()["stretches"] == {PAIR: text}
        assert not _own(fit, [30.0, 60.0, 90.0], "B").any()
    assert model.term_inference(PAIR).stretch == text
    assert "Area 'A', the base, has no row inside" in " ".join(str(model.summary()).split())


@pytest.mark.parametrize(
    "area, young, said",
    [("A", True, "'A', the base, has no row inside"), ("C", False, "'C' has no row outside")],
    ids=["base", "level"],
)
def test_rows_of_zero_weight_do_not_stand_for_a_level(book, area, young, said):
    X, y = book
    empty = np.flatnonzero((X["Area"] == area) & ((X["DrivAge"] < 30) == young))
    weight = np.full(len(X), 2.0)
    weight[empty] = 0.0
    texts = []
    for first in (0.0, 2.0):
        weight[empty[0]] = first
        model = sg.SuperGLM(family="poisson", terms=_declared()).fit(X, y, sample_weight=weight)
        texts.append(model.summary().to_dict()["stretches"][PAIR])
    assert [said in text for text in texts] == [True, False]


# ── Built directly on its parents ─────────────────────────────────────────────


def test_a_specification_built_directly_places_its_stretch(book):
    """It places the stretch on the rows it is given, each time it is built."""
    from superglm.features.interaction import SplineCategorical

    X, y = book
    age, area = Spline(kind="ps", k=10), sg.Categorical(base="A")
    ages, areas = X["DrivAge"].to_numpy(), X["Area"].to_numpy()
    age.build(ages)
    area.build(areas)
    spec = SplineCategorical("DrivAge", "Area", stretch=((10, 30), None))
    with pytest.warns(UserWarning, match="fitted as below"):
        groups = spec.build(ages, areas, {"DrivAge": age, "Area": area})
    assert spec.stretch_text() == "on DrivAge below 30: 1.0 from 30 upward"
    rows = spec.transform(np.array([20.0, 30.0, 60.0]), np.array(["B", "B", "B"]))
    assert rows[0].any() and not rows[1:].any() and groups[0].n_cols == 7
    # Built again on rows that reach below 10, it keeps both ends.
    wider = np.concatenate([ages, [5.0, 6.0]])
    age.build(wider)
    spec.build(wider, np.concatenate([areas, ["B", "A"]]), {"DrivAge": age, "Area": area})
    assert spec.stretch_text() == "on DrivAge within 10 to 30: 1.0 outside it"
    assert not spec.transform(np.array([8.0, 10.0]), np.array(["B", "B"])).any()


def test_the_specification_form_fits_as_the_two_term_form(book, fitted):
    X, y = book
    spec = sg.SplineCategorical("DrivAge", "Area", stretch=((None, 30), None))
    terms = [sg.s("DrivAge", k=10), sg.cat("Area", base="A"), sg.interaction(spec)]
    model = sg.SuperGLM(family="poisson", terms=terms).fit(X, y)
    assert np.array_equal(model.result.beta, fitted().result.beta)
    assert np.array_equal(model.predict(X), fitted().predict(X))


# ── A level whose responses all sit at zero over a range ──────────────────────


def _taper(x, held, end):
    """1 at ``held``, 0 at ``end`` and beyond, with no slope at either."""
    s = np.clip((np.asarray(x, dtype=float) - held) / (end - held), 0.0, 1.0)
    return (1.0 - s) ** 2 * (1.0 + 2.0 * s)


def _without_claims(book, empty, *, kind="cr", stretch=("below", 30), method="fit", **options):
    """A fit where B has no claim at the ages ``empty``, and its separation warnings."""
    from superglm.diagnostics.separation import SeparationWarning

    X, y = book
    y = np.where((X["Area"] == "B") & X["DrivAge"].between(*empty), 0.0, y)
    model = sg.SuperGLM(family="poisson", terms=_declared(kind, stretch), **options)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(model, method)(X, y)
    return model, [str(w.message) for w in caught if issubclass(w.category, SeparationWarning)]


def _training_own(model, book, level, name=PAIR):
    """The interaction's own contribution on each training row of ``level``, from the fit's design."""
    X, _ = book
    beta = np.zeros(len(model.result.beta))
    for group in (g for g in model._groups if g.feature_name == name):
        beta[group.sl] = model.result.beta[group.sl]
    rows = (X["Area"] == level).to_numpy()
    return X["DrivAge"].to_numpy()[rows], model._dm.matvec(beta)[rows]


HELD = [(k, d, m) for k in KINDS for d in (False, True) for m in ("fit", "fit_reml")]


@pytest.mark.parametrize("kind, discrete, method", HELD)
def test_no_claim_up_to_a_faded_end_is_held_and_tapered(book, kind, discrete, method):
    """B has no claim on 26 to 29 under below(30), and claims from 30 on. Its curve keeps its
    value at 25, the last age with a claim, tapered to exactly 1.0 at 30 with no step."""
    model, (message,) = _without_claims(book, (26, 29), kind=kind, discrete=discrete, method=method)
    line = next(row for row in message.splitlines() if "level 'B'" in row)
    assert line.endswith(
        "DrivAge 26 to 29 (665 rows, total weight 665, every response 0): held at its value "
        "at DrivAge 25 and tapered to 1.0 at DrivAge 30, its rows left out of the fit"
    )
    assert "tapered to 1.0 at the end" in message.splitlines()[-1]
    at_claim = _own(model, [25.0], "B")[0]
    ages = np.linspace(25.0, 30.0, 501)
    held = _own(model, ages, "B")
    # One basis row scaled by the taper: a few roundings of a sum of a few O(1) terms.
    np.testing.assert_allclose(held, _taper(ages, 25.0, 30.0) * at_claim, rtol=0, atol=1e-12)
    # The claims at 25 bound the held value; free, the curve reads below 0.01 on 27 and 28.
    # From there it moves one way to 1.0.
    assert np.exp(at_claim) > 0.2 and abs(at_claim) > 0.05
    assert np.all(np.diff(np.abs(held)) <= 1e-12)
    # No step at 30: a millimetre inside, the taper has left a ten-millionth of the value.
    assert abs(_own(model, [29.999], "B")[0]) < 1e-6 * abs(at_claim)
    assert not _own(model, [30.0, 45.0, 90.0, 120.0], "B").any()
    # The fit read the same curve on its own rows, and C, with claims throughout, is not held.
    age, fitted_rows = _training_own(model, book, "B")
    np.testing.assert_allclose(fitted_rows, _own(model, age, "B"), rtol=0, atol=1e-10)
    assert model._interaction_specs[PAIR]._level_clip == {"B": (-np.inf, 25.0)}


def test_no_claim_up_to_a_faded_start_is_held_and_tapered(book):
    """within(25, 40) and no claim of B on 26 to 28: held at 29, tapered to 1.0 at 25."""
    model, (message,) = _without_claims(book, (26, 28), stretch=("within", 25, 40))
    assert "held at its value at DrivAge 29 and tapered to 1.0 at DrivAge 25" in message
    at_claim = _own(model, [29.0], "B")[0]
    ages = np.linspace(24.0, 29.0, 101)
    np.testing.assert_allclose(
        _own(model, ages, "B"), _taper(ages, 29.0, 25.0) * at_claim, rtol=0, atol=1e-12
    )
    assert np.exp(at_claim) > 0.2 and not _own(model, [18.0, 25.0, 40.0, 60.0], "B").any()


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_no_claim_from_an_open_end_is_held_flat(book, discrete):
    """B has no claim on 18 to 21, where below(30) reaches the edge of the data: its curve
    keeps its value at 22 there, as a whole-term interaction's does."""
    model, (message,) = _without_claims(book, (18, 21), discrete=discrete)
    line = next(row for row in message.splitlines() if "level 'B'" in row)
    assert line.endswith(
        "DrivAge 18 to 21 (684 rows, total weight 684, every response 0): "
        "held at its value at DrivAge 22, its rows left out of the fit"
    )
    assert "tapered" not in message
    at_claim = _own(model, [22.0], "B")[0]
    # One basis row four times: equal but for the rounding of each row's own product.
    flat = _own(model, [10.0, 18.0, 19.5, 21.0], "B")
    np.testing.assert_allclose(flat, at_claim, rtol=0, atol=1e-12)
    assert np.exp(at_claim) > 0.2
    assert not _own(model, [30.0, 60.0], "B").any() and _own(model, [29.0], "B")[0] != at_claim
    age, fitted_rows = _training_own(model, book, "B")
    np.testing.assert_allclose(fitted_rows, _own(model, age, "B"), rtol=0, atol=1e-10)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "stretch, empty, held",
    [
        (("below", 30.0), (25.0, 30.0), (-np.inf, 25.0)),
        (("above", 20.0), (20.0, 26.0), (26.0, np.inf)),
    ],
    ids=["end", "start"],
)
def test_a_binned_level_is_held_at_its_own_last_claim(stretch, empty, held):
    """Pins that a binned count level holds at its last positive response value and matches ``predict()`` on training rows (binary levels are not held)."""
    from superglm.diagnostics.separation import SeparationWarning
    from superglm.features._spline_runtime import bin_knots
    from superglm.features._stretch import binned_by_side

    x = np.repeat(np.arange(18.0, 40.025, 0.05).round(2), 2)
    in_b = np.tile([False, True], x.size // 2)
    y = np.where(in_b, 2.0 + np.round((x - 18.0) / 2.0), 2.0)
    y[in_b & (x > empty[0]) & (x < empty[1])] = 0.0
    X = pd.DataFrame({"DrivAge": x, "Area": np.where(in_b, "B", "A")})
    terms = _declared("ps", stretch)
    model = sg.SuperGLM(family="poisson", terms=terms, discrete=True, n_bins=16)
    with pytest.warns(SeparationWarning, match="held at its value at DrivAge 2[56] and tapered"):
        model.fit(X, y)
    spec = model._interaction_specs[PAIR]
    assert spec._level_clip == {"B": held}
    margin = spec._spline_spec
    ages, index = binned_by_side(x, 16, None, bin_knots(margin, x, None), margin._stretch_inside)
    age, fitted_rows = _training_own(model, (X, y), "B")
    read_at = ages[index][in_b]
    assert np.any(read_at != age)
    np.testing.assert_allclose(fitted_rows, _own(model, read_at, "B"), rtol=0, atol=1e-12)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_no_claim_outside_the_stretch_holds_and_reports_nothing(book, fitted, discrete):
    """B has no claim from 60 up under below(30): no row there reads the interaction."""
    model, messages = _without_claims(book, (60, 90), discrete=discrete)
    spec = model._interaction_specs[PAIR]
    assert messages == [] and spec._separated_curves == () and spec._level_clip == {}
    assert spec.stretch_text() == "on DrivAge below 30: 1.0 from 30 upward"


def test_a_thin_range_keeps_the_curve_where_the_claims_put_it(book):
    """B keeps one row in 25 on 26 to 29, none with a claim. Free, its curve falls below 0.1
    there; held, it stays within the 1.5 its claims show up to 25 and the 1.0 at 30."""
    X, y = book
    empty = ((X["Area"] == "B") & X["DrivAge"].between(26, 29)).to_numpy()
    keep = ~empty | (np.arange(len(X)) % 25 == 0)
    thin = X[keep].reset_index(drop=True), np.where(empty, 0.0, y)[keep]
    free, _ = _without_claims(thin, (26, 29), separation="ignore")
    held, (message,) = _without_claims(thin, (26, 29))
    assert (
        "(31 rows, total weight 31, every response 0): held at its value at DrivAge 25" in message
    )
    assert np.exp(_own(free, [27.0, 28.0], "B")).max() < 0.1
    curve = np.exp(_own(held, np.arange(25.0, 30.0), "B"))
    assert 1.3 < curve[0] < 1.7 and np.all(np.diff(curve) < 0) and curve[-1] > 1.0


def test_every_report_draws_the_held_curve(book):
    """The summary names the level and the range; the curve tables, their design rows, the
    runtime blocks and a saved model read the curve predict() reads."""
    model, _ = _without_claims(book, (26, 29), method="fit_reml")
    said = (
        "on DrivAge below 30: 1.0 from 30 upward. Area 'B' has every response 0 on DrivAge 26 "
        "to 29, where its curve is held at its value at DrivAge 25 and tapered to 1.0 at DrivAge 30"
    )
    summary = model.summary()
    assert summary.to_dict()["stretches"] == {PAIR: said}
    assert said in " ".join(str(summary).replace("║", " ").split())
    spec = model._interaction_specs[PAIR]
    beta = np.concatenate(
        [model.result.beta[g.sl] for g in model._groups if g.feature_name == PAIR]
    )
    ages = np.linspace(17.0, 32.0, 61)
    own = _own(model, ages, "B")
    np.testing.assert_allclose(
        own[(ages >= 25) & (ages <= 30)],
        _taper(ages[(ages >= 25) & (ages <= 30)], 25.0, 30.0) * _own(model, [25.0], "B")[0],
        rtol=0,
        atol=1e-12,
    )
    j = spec._non_base.index("B")
    np.testing.assert_allclose(spec.level_log_deviations(ages, beta)[:, j], own, rtol=0, atol=1e-12)
    rows = dict(spec.level_design_rows(ages))["B"]
    width = rows.shape[1]
    np.testing.assert_allclose(rows @ beta[j * width : (j + 1) * width], own, rtol=0, atol=1e-12)
    blocks = spec.transform(ages, np.full(ages.size, "B"))
    np.testing.assert_allclose(blocks @ beta, own, rtol=0, atol=1e-12)
    drawn = model.reconstruct_feature(PAIR)
    np.testing.assert_allclose(
        drawn["per_level"]["B"]["log_relativity"], _own(model, drawn["x"], "B"), rtol=0, atol=1e-12
    )
    frame = pd.DataFrame({"DrivAge": ages, "VehPower": 9.0, "Area": "B"})
    assert np.array_equal(pickle.loads(pickle.dumps(model)).predict(frame), model.predict(frame))


def test_the_summary_line_names_three_ranges_and_counts_the_rest(fitted):
    from superglm.diagnostics.separation import SeparatedCurve, SeparatedRange

    spec = copy.copy(fitted()._interaction_specs[PAIR])
    held = SeparatedRange(26.0, 29.0, 5, 5.0, "zero", held_at=25.0, tapered_to=30.0)
    spec._separated_curves = tuple(
        SeparatedCurve(PAIR, "DrivAge", level, (held,)) for level in "BCDEF"
    )
    text = spec.stretch_text()
    assert text.count("held at its value at DrivAge 25") == 3
    assert "Area 'D'" in text and "Area 'E'" not in text
    assert text.endswith(". The fit's separation warning names 2 more")


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_range_between_claims_is_named_and_left_to_the_penalty(book, discrete):
    """B has no claim on 27 to 52 under below(60), and claims on both sides of it inside the
    stretch: the range is named and no curve is held."""
    from superglm.diagnostics.separation import SeparationError

    X, y = book
    y = np.where((X["Area"] == "B") & X["DrivAge"].between(27, 52), 0.0, y)
    terms = _declared("ps", ("below", 60), k=12)
    declared = dict(family="poisson", discrete=discrete, terms=terms)
    with pytest.warns(UserWarning, match="level 'B': ") as caught:
        model = sg.SuperGLM(**declared).fit(X, y)
    spec = model._interaction_specs[PAIR]
    assert spec._level_clip == {}
    (curve,) = spec._separated_curves
    (found,) = curve.ranges
    # The scan may leave a point at either edge of the empty range to its neighbours.
    assert curve.level == "B" and 27 <= found.low <= 29 and 50 <= found.high <= 52
    assert found.held_at is None and found.tapered_to is None and not found.interpolated
    assert "left to the smoothing penalty" in str(caught[0].message)
    assert not _own(model, [60.0, 75.0, 90.0], "B").any() and _own(model, [20.0], "B").any()
    assert all(group.size == 9 for group in model._groups if group.feature_name == PAIR)
    with pytest.raises(SeparationError, match="level 'B'"):
        sg.SuperGLM(**declared, separation="error").fit(X, y)


def test_a_claim_at_the_last_value_before_the_end_leaves_the_level_free(book):
    """One claim at 29 after none on 26 to 28: the claims reach the stretch end, so nothing is
    held beside it, and the range between claims is named and left to the penalty."""
    X, y = book
    b = (X["Area"] == "B").to_numpy()
    age = X["DrivAge"].to_numpy()
    y = np.where(b & (age >= 26) & (age <= 28), 0.0, y)
    y[np.flatnonzero(b & (age == 29))[0]] = 1.0
    with pytest.warns(UserWarning, match="level 'B': .*left to the smoothing penalty"):
        model = sg.SuperGLM(family="poisson", terms=_declared()).fit(X, y)
    assert model._interaction_specs[PAIR]._level_clip == {}


def test_one_value_the_claims_see_every_direction_of_is_not_separated(book):
    """No claim of B at 29 alone: the claims up to 28 see every direction a natural spline has
    on the stretch (the smallest by 1e-4 of the largest), so nothing separates."""
    model, messages = _without_claims(book, (29, 29))
    assert messages == [] and model._interaction_specs[PAIR]._level_clip == {}


def test_separation_policies_on_a_stretch(book):
    """``error`` refuses the held level and ``ignore`` leaves its curve free, as on a whole term."""
    from superglm.diagnostics.separation import SeparationError

    with pytest.raises(SeparationError, match="level 'B'.*tapered to 1.0 at DrivAge 30"):
        _without_claims(book, (26, 29), separation="error")
    free, messages = _without_claims(book, (26, 29), separation="ignore")
    assert messages == [] and free._interaction_specs[PAIR]._level_clip == {}
    assert np.exp(_own(free, [27.0, 28.0], "B")).max() < 0.01


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_the_base_levels_separated_range_is_reported_as_on_the_whole_term(book, discrete):
    X, y = book
    y = np.where((X["Area"] == "A") & (X["DrivAge"] >= 75), 0.0, y)
    age, area = sg.s("DrivAge", k=10), sg.cat("Area", base="A")
    found, said = [], []
    for pair in (sg.interaction(age.below(30), area), sg.interaction(age, area)):
        model = sg.SuperGLM(family="poisson", discrete=discrete, terms=[age, area, pair])
        with pytest.warns(UserWarning, match="level 'A' .the factor's base"):
            model.fit(X, y)
        ((named,),) = [curve.ranges for curve in model._interaction_specs[PAIR]._separated_curves]
        found.append((named.low, named.high, named.n_rows, named.boundary))
        said.append(model._interaction_specs[PAIR].stretch_text())
    assert found[0] == found[1] and found[0][0] == 75.0
    # Driven base-level ranges are disclosed by predict() and summary().
    with pytest.warns(sg.SeparationWarning, match="level 'A': 1 at DrivAge 75 to 90"):
        model.predict(pd.DataFrame({"DrivAge": [60.0, 85.0], "Area": "A"}))
    assert "driven to" in str(model.summary())
    # The base's range is the main effect's, so the stretch's own line does not carry it.
    assert said == ["on DrivAge below 30: 1.0 from 30 upward", None]


# ── A tensor on a stretch ─────────────────────────────────────────────────────

SURFACE = "DrivAge:VehPower"
YOUNG, STRONG = ("below", 30), ("above", 11)
AGE_LINE = "on DrivAge below 30: 1.0 from 30 upward"
POWER_LINE = "on VehPower above 11: 1.0 up to 11"


@pytest.fixture(scope="module")
def surface_book(book):
    """Poisson, log link. Below 26 a power from 14 up is a further 1.5; the loading fades to
    nothing at age 30 and at power 11. Outside that rectangle power is 3% a unit at every age."""
    X, _ = book
    rng = np.random.default_rng(20261210)
    age, power = X["DrivAge"].to_numpy(), X["VehPower"].to_numpy()
    eta = -0.3 + 0.6 * np.exp(-(age - 18.0) / 12.0) + 0.03 * (power - 9.5)
    eta += np.log(1.5) * _fade(age) * _fade(power, 14.0, 11.0)
    return X, rng.poisson(np.exp(eta)).astype(float)


def _surface_terms(kind="cr", on_age=YOUNG, on_power=None, *, name=None, **age_options):
    age = sg.s("DrivAge", kind=kind, **{"k": 7, **age_options})
    power = sg.s("VehPower", kind=kind, k=7)
    sides = [
        term if on is None else getattr(term, on[0])(*on[1:])
        for term, on in ((age, on_age), (power, on_power))
    ]
    return [age, power, sg.interaction(*sides, name=name)]


@pytest.fixture(scope="module")
def surfaces(surface_book):
    """Each tensor configuration fitted once for every test that reads it."""
    X, y = surface_book
    fits = {}

    def fit(kind="cr", discrete=False, method="fit", on_age=YOUNG, on_power=None):
        key = (kind, discrete, method, on_age, on_power)
        if key not in fits:
            terms = _surface_terms(kind, on_age, on_power)
            model = sg.SuperGLM(family="poisson", discrete=discrete, terms=terms)
            fits[key] = getattr(model, method)(X, y)
        return fits[key]

    return fit


def _surface(model, ages, powers, name=SURFACE):
    """The tensor's own contribution on the link scale at each pair of ``ages`` and ``powers``."""
    group = next(g for g in model._groups if g.feature_name == name)
    ages, powers = np.broadcast_arrays(np.asarray(ages, float), np.asarray(powers, float))
    spec = model._interaction_specs[name]
    return spec.score(ages.ravel(), powers.ravel(), model.result.beta[group.sl])


SURFACES = [(k, d, m) for k in ("cr", "ps") for d in (False, True) for m in ("fit", "fit_reml")]


@pytest.mark.parametrize("kind, discrete, method", SURFACES)
def test_a_tensor_is_exactly_one_outside_the_stretch(surfaces, kind, discrete, method):
    """Zero on the link scale from 30 up at every power, in a quote of a few rows, in a frame
    whose values repeat, and in the fit's own design rows; the surface is drawn to 90."""
    model = surfaces(kind, discrete, method)
    assert not _surface(model, [[30.0], [31.0], [45.0], [90.0], [120.0]], [5.0, 12.0, 14.5]).any()
    ages = np.tile([20.0, 30.0, 64.0], 12)
    powers = np.repeat([5.0, 12.0, 14.5], 12)
    repeated = _surface(model, ages, powers)
    assert not repeated[ages >= 30.0].any() and repeated[ages < 30.0].all()
    spec = model._interaction_specs[SURFACE]
    rows = spec.transform(ages, powers)
    assert not rows[ages >= 30.0].any() and rows[ages < 30.0].any(axis=1).all()
    drawn = model.reconstruct_feature(SURFACE)
    assert (drawn["x1"][0], drawn["x1"][-1]) == (18.0, 90.0)
    assert np.all(drawn["relativity"][:, drawn["x1"] >= 30.0] == 1.0)
    assert np.ptp(drawn["relativity"][:, drawn["x1"] < 29.0]) > 0.05


@pytest.mark.parametrize("kind, discrete, method", SURFACES)
def test_a_tensor_loading_inside_the_stretch_is_fitted(
    surfaces, surface_book, kind, discrete, method
):
    """Over the young rows a power of 14.5 is about 1.5 times a power of 6 beyond what it is
    from 30 on. A margin centred on those rows averages to nothing over them."""
    model = surfaces(kind, discrete, method)
    young = surface_book[0]["DrivAge"].to_numpy()
    young = young[young < 30.0]
    extra = np.mean(_surface(model, young, 14.5) - _surface(model, young, 6.0))
    assert np.log(1.25) <= extra <= np.log(1.65)
    assert abs(_surface(model, 29.999, 14.5)[0]) < 1e-6 < abs(_surface(model, 29.0, 14.5)[0])


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_tensor_on_a_stretch_of_its_second_term(surfaces, discrete):
    """The age margin stays centred, so the loading reads as young against old above 11."""
    model = surfaces(discrete=discrete, on_age=None, on_power=STRONG)
    assert not _surface(model, [[20.0], [45.0], [90.0]], [4.0, 8.0, 11.0, 2.0]).any()
    assert _surface(model, 20.0, 14.5)[0] - _surface(model, 60.0, 14.5)[0] >= np.log(1.25)
    drawn = model.reconstruct_feature(SURFACE)
    assert drawn["x2"][0] < 4.01 and drawn["x2"][-1] > 14.99
    assert np.all(drawn["relativity"][drawn["x2"] <= 11.0] == 1.0)
    assert model.summary().to_dict()["stretches"] == {SURFACE: POWER_LINE}


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_tensor_on_stretches_of_both_terms(surfaces, discrete, method):
    """Neither margin is centred: the interaction is the loading inside the rectangle itself."""
    model = surfaces(discrete=discrete, method=method, on_power=STRONG)
    outside = _surface(
        model, [35.0, 20.0, 35.0, 30.0, 20.0, 120.0], [14.0, 8.0, 8.0, 14.0, 11.0, 2.0]
    )
    assert not outside.any()
    inside = np.exp(_surface(model, np.arange(18.0, 26.0), 14.5))
    assert 1.3 <= inside.mean() <= 1.7
    drawn = model.reconstruct_feature(SURFACE)
    assert (drawn["x1"][0], drawn["x1"][-1]) == (18.0, 90.0)
    neutral = (drawn["x2"][:, None] <= 11.0) | (drawn["x1"][None, :] >= 30.0)
    assert np.all(drawn["relativity"][neutral] == 1.0) and neutral.mean() > 0.5
    effect = model.plot_data(SURFACE)["effect"]
    flat = (effect["DrivAge"] >= 30.0) | (effect["VehPower"] <= 11.0)
    assert effect["DrivAge"].max() == 90.0 and (effect.loc[flat, "relativity"] == 1.0).all()
    text = f"{AGE_LINE}; {POWER_LINE}"
    summary = model.summary()
    assert text in " ".join(str(summary).split())
    assert summary.to_dict()["stretches"] == {SURFACE: text}
    assert model.term_inference(SURFACE).stretch == text


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize(
    "on_age, on_power",
    [(("within", 25, 40), None), (None, ("within", 6.0, 11.0)), (("above", 60), ("below", 6.0))],
)
def test_a_tensors_training_design_is_zero_outside_for_any_coefficients(
    surface_book, on_age, on_power, discrete
):
    """In few bins, with a row on each end and unequal weights."""
    X, y = surface_book
    X = X.iloc[:4000].copy()
    X.loc[X.index[:4], "VehPower"] = [6.0, 11.0, 6.0, 11.0]
    X.loc[X.index[:4], "DrivAge"] = [25.0, 40.0, 60.0, 70.0]
    weight = np.where(np.arange(len(X)) % 3 == 0, 4.0, 0.5)
    terms = _surface_terms("ps", on_age, on_power)
    model = sg.SuperGLM(family="poisson", discrete=discrete, n_bins=8, terms=terms)
    model.fit(X, y[:4000], sample_weight=weight)
    group = next(g for g in model._groups if g.feature_name == SURFACE)
    beta = np.zeros(len(model.result.beta))
    beta[group.sl] = np.linspace(1.0, 2.0, group.size)
    eta = model._dm.matvec(beta)
    active = np.ones(len(X), dtype=bool)
    for column, on in (("DrivAge", on_age), ("VehPower", on_power)):
        if on is not None:
            lo, hi = {"within": on[1:], "above": (on[1], np.inf), "below": (-np.inf, on[1])}[on[0]]
            active &= ((X[column] > lo) & (X[column] < hi)).to_numpy()
    assert not eta[~active].any()
    assert np.count_nonzero(eta[active]) > 0.99 * active.sum()


def test_a_tensors_reports_use_its_name_and_the_ends_the_fit_kept(surface_book):
    X, y = surface_book
    terms = _surface_terms(on_age=("within", 10, 30), on_power=STRONG, name="young and strong")
    with pytest.warns(UserWarning, match=r"'young and strong': within\(10, 30\) starts below"):
        model = sg.SuperGLM(family="poisson", terms=terms).fit(X, y)
    text = f"{AGE_LINE}; {POWER_LINE}"
    assert model.summary().to_dict()["stretches"] == {"young and strong": text}
    assert model.term_inference("young and strong").stretch == text
    assert not _surface(model, [30.0, 20.0], [14.0, 11.0], name="young and strong").any()
    assert _surface(model, 20.0, 14.0, name="young and strong")[0] > 0.1
    (block,) = model.rating_table_payload(X, y, impact_bins=()).interactions
    assert block.name == "young and strong" and "11.0" in block.table.columns


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_rectangle_no_row_lies_in_is_fitted_and_named(surface_book, discrete, method):
    """Each stretch holds rows and the two together hold none: the fit finishes, the
    interaction it cannot place stays at 1.0, and the summary line says so."""
    X, y = surface_book
    keep = ~((X["DrivAge"] < 30) & (X["VehPower"] > 11)).to_numpy()
    X, y = X[keep], y[keep]
    terms = _surface_terms(on_power=STRONG)
    model = getattr(sg.SuperGLM(family="poisson", discrete=discrete, terms=terms), method)(X, y)
    assert np.isfinite(model.predict(X)).all()
    assert np.abs(_surface(model, [[20.0], [29.0], [45.0]], [8.0, 12.0, 14.5])).max() <= 1e-8
    text = model.summary().to_dict()["stretches"][SURFACE]
    assert text == (
        f"{AGE_LINE}; {POWER_LINE}. No row lies on both stretches at once, so the data do not "
        "determine this interaction"
    )
    # The summary wraps the line inside its frame.
    assert "row lies on both stretches at once" in " ".join(str(model.summary()).split())


def test_rows_of_zero_weight_do_not_fill_a_rectangle(surface_book):
    X, y = surface_book
    weight = np.where((X["DrivAge"] < 30) & (X["VehPower"] > 11), 0.0, 1.0)
    model = sg.SuperGLM(family="poisson", terms=_surface_terms(on_power=STRONG))
    model.fit(X, y, sample_weight=weight)
    assert "No row lies on both stretches" in model.summary().to_dict()["stretches"][SURFACE]


def test_a_binned_tensor_keeps_its_narrow_rows_on_a_stretch(surface_book):
    """A support point outside a stretch has a row of zeros, which widens no other row's band:
    each margin is still read four columns at a time, as a cubic margin with no stretch is."""
    from superglm.features.interaction import TensorInteraction

    X, _ = surface_book
    ages, powers = X["DrivAge"].to_numpy(), X["VehPower"].to_numpy()
    parents = {"DrivAge": Spline(kind="ps", k=10), "VehPower": Spline(kind="ps", k=10)}
    parents["DrivAge"].build(ages)
    parents["VehPower"].build(powers)
    spec = TensorInteraction("DrivAge", "VehPower", stretch=((None, 30), (11, None)))
    channels = spec.build_discrete(ages, powers, parents, (64, 64)).raw_channels
    assert (channels.values1.shape[1], channels.values2.shape[1]) == (4, 4)


def test_a_saved_tensor_keeps_its_stretch(surfaces, surface_book):
    X, _ = surface_book
    model = surfaces("cr", True, "fit_reml", on_power=STRONG)
    loaded = pickle.loads(pickle.dumps(model))
    new = pd.DataFrame({"DrivAge": [20.5, 29.9, 30.0, 64.5], "VehPower": [14.0, 11.5, 14.0, 14.0]})
    new["Area"] = "A"
    assert np.array_equal(loaded.predict(new), model.predict(new))
    assert np.array_equal(loaded.predict(X), model.predict(X))
    own = _surface(loaded, new["DrivAge"], new["VehPower"])
    assert own[:2].all() and not own[2:].any()
    assert loaded.summary().to_dict()["stretches"] == model.summary().to_dict()["stretches"]


def test_an_unfitted_clone_and_each_fold_fit_a_tensors_stretches(surfaces, surface_book):
    from sklearn.model_selection import KFold

    X, y = surface_book
    model = surfaces(on_power=STRONG)
    refit = model.clone_unfitted().fit(X, y)
    np.testing.assert_allclose(refit.result.beta, model.result.beta, rtol=1e-8, atol=1e-10)
    cv = KFold(2, shuffle=True, random_state=0)
    for fold in sg.cross_validate(model, X, y, cv=cv, return_estimators=True).estimators:
        assert not _surface(fold, [30.0, 20.0], [14.0, 11.0]).any()
        assert _surface(fold, 20.0, 14.0)[0] > 0.1


@pytest.mark.parametrize(
    "smoothing, age_options",
    [({"spline_penalty": 0.0}, {}), ({}, {"m": 4}), ({}, {"degree": 1})],
    ids=["unsmoothed", "fourth-order penalty", "degree 1"],
)
def test_a_tensor_whose_margin_keeps_an_unpenalised_direction(surface_book, smoothing, age_options):
    """A margin on a stretch has an unpenalised direction under a fourth-order penalty or at
    degree 1, and no penalty at all in an unsmoothed fit: still exactly 1.0 outside."""
    X, y = surface_book
    model = sg.SuperGLM(family="poisson", terms=_surface_terms("ps", **age_options), **smoothing)
    model = model.fit(X, y) if smoothing else model.fit_reml(X, y)
    assert not _surface(model, [[30.0], [60.0], [120.0]], [5.0, 14.5]).any()
    young = X["DrivAge"].to_numpy()
    young = young[young < 30.0]
    assert np.mean(_surface(model, young, 14.5) - _surface(model, young, 6.0)) >= np.log(1.2)


@pytest.mark.parametrize("policy", ["clip", "extend", "error"])
def test_a_tensors_margin_follows_its_policy_at_the_free_end_only(surface_book, policy):
    X, y = surface_book
    terms = _surface_terms("ps", extrapolation=policy)
    model = sg.SuperGLM(family="poisson", terms=terms).fit(X, y)
    assert not _surface(model, [30.0, 60.0, 110.0], 14.0).any()
    if policy == "error":
        with pytest.raises(ValueError, match="outside training range"):
            _surface(model, 10.0, 14.0)
        return
    held = _surface(model, 10.0, 14.0)[0] == _surface(model, 18.0, 14.0)[0]
    assert held == (policy == "clip") and _surface(model, 10.0, 14.0)[0] != 0.0


def test_a_tensor_built_directly_places_its_stretches(surface_book):
    """On the rows it is given, each time it is built, with its own knot counts."""
    from superglm.features.interaction import TensorInteraction

    X, _ = surface_book
    ages, powers = X["DrivAge"].to_numpy(), X["VehPower"].to_numpy()
    parents = {"DrivAge": Spline(kind="ps", k=10), "VehPower": Spline(kind="ps", k=10)}
    parents["DrivAge"].build(ages)
    parents["VehPower"].build(powers)
    spec = TensorInteraction("DrivAge", "VehPower", n_knots=(4, 5), stretch=((10, 30), (11, None)))
    for build in (spec.build, lambda *a: spec.build_discrete(*a, (16, 16))):
        with pytest.warns(UserWarning, match="fitted as below"):
            build(ages, powers, parents)
        assert spec.stretch_text() == f"{AGE_LINE}; {POWER_LINE}"
        # Four knots on the ages below 30 and five on the powers above 11, less each fade.
        assert (spec._p1, spec._p2) == (5, 6)
        rows = spec.transform(np.array([20.0, 30.0, 20.0, 60.0]), np.array([14.0, 14.0, 11.0, 8.0]))
        assert rows[0].any() and not rows[1:].any()
    wider = np.concatenate([ages, [5.0, 6.0]])
    parents["DrivAge"].build(wider)
    spec.build(wider, np.concatenate([powers, [9.0, 12.0]]), parents)
    assert spec.stretch_text().startswith("on DrivAge within 10 to 30: 1.0 outside it; ")
    assert not spec.transform(np.array([8.0, 10.0]), np.array([14.0, 14.0])).any()


# ── A stretch of an ordered term ──────────────────────────────────────────────

BAND_PAIR, BAND_SURFACE = "Band:Area", "Band:VehPower"
LOW_BANDS = "on Band below 'B3': 1.0 for every other level"


@pytest.fixture(scope="module")
def band_book():
    """Poisson, log link, bands B1 to B6. Area B is 1.10 against A in every band and a further
    1.5, 1.4 and 1.3 in B1, B2 and B3. In those three bands a power of 14.5 is also a further
    1.5 against a power of 6."""
    rng = np.random.default_rng(20261211)
    n = 12_000
    score = rng.integers(1, 7, size=n)
    area = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    power = rng.uniform(4.0, 15.0, size=n)
    low = score <= 3
    eta = -0.2 + 0.1 * score + (area == "B") * np.log(1.10) + (area == "C") * np.log(0.9)
    eta += (area == "B") * low * np.log(1.6 - 0.1 * score)
    eta += low * np.log(1.5) * (power - 9.5) / 8.5
    X = pd.DataFrame({"Band": [f"B{i}" for i in score], "Area": area, "VehPower": power})
    return X, rng.poisson(np.exp(eta)).astype(float)


def _band(k=5, **options):
    return sg.term("Band", sg.OrderedCategorical(order=BANDS, basis=Spline(k=k, **options)))


def _band_by_area(*stretch, **options):
    band, area = _band(**options), sg.cat("Area", base="A")
    return [band, area, sg.interaction(getattr(band, stretch[0])(*stretch[1:]), area)]


def _band_by_power(stretch=("below", "B3"), on_power=None):
    band, power = _band(), sg.s("VehPower", k=6)
    strong = power if on_power is None else getattr(power, on_power[0])(*on_power[1:])
    return [band, power, sg.interaction(getattr(band, stretch[0])(*stretch[1:]), strong)]


def _scores(model, bands):
    """Where each of ``bands`` lies on the axis the ordered term's curve is drawn on."""
    return model._specs["Band"]._map_to_numeric(np.asarray(bands, dtype=object))


def _band_own(model, bands, other, name=BAND_PAIR):
    """The interaction's own contribution on the link scale in each of ``bands``, for rows whose
    other column is ``other``: a level of the factor or a value of the numeric term."""
    groups = [g for g in model._groups if g.feature_name == name]
    beta = np.concatenate([model.result.beta[g.sl] for g in groups])
    spec = model._interaction_specs[name]
    return spec.score(_scores(model, bands), np.full(len(bands), other), beta)


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_stretch_of_an_ordered_term_is_a_set_of_its_levels(band_book, method):
    """The named level is inside: B3 carries its loading, and B4 to B6 are exactly 1.0."""
    X, y = band_book
    model = sg.SuperGLM(family="poisson", terms=_band_by_area("below", "B3"))
    model = getattr(model, method)(X, y)
    for level in ("B", "C"):
        assert not _band_own(model, ["B4", "B5", "B6"], level).any()
    inside = np.exp(_band_own(model, ["B1", "B2", "B3"], "B"))
    np.testing.assert_allclose(inside, [1.5, 1.4, 1.3], rtol=0.2)
    assert inside.min() >= 1.15
    # Three levels carry three columns a level, the constant among them.
    assert [g.size for g in model._groups if g.feature_name == BAND_PAIR] == [3, 3]
    curves = model.reconstruct_feature(BAND_PAIR)
    outside = curves["x"] > _scores(model, ["B3"])[0]
    assert outside.any() and np.all(curves["per_level"]["B"]["relativity"][outside] == 1.0)
    # Under the log link, B against A is then B's own relativity in every band outside the set.
    frame = pd.DataFrame({"Band": ["B4", "B5", "B6"], "VehPower": 9.0})
    ratio = model.predict(frame.assign(Area="B")) / model.predict(frame.assign(Area="A"))
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)
    summary = model.summary()
    assert LOW_BANDS in str(summary) and summary.to_dict()["stretches"] == {BAND_PAIR: LOW_BANDS}
    assert model.term_inference(BAND_PAIR).stretch == LOW_BANDS


def test_above_and_within_hold_their_named_levels(band_book):
    X, y = band_book
    high = sg.SuperGLM(family="poisson", terms=_band_by_area("above", "B4")).fit(X, y)
    assert not _band_own(high, ["B1", "B2", "B3"], "B").any()
    assert _band_own(high, ["B4", "B5", "B6"], "B").all()
    middle = sg.SuperGLM(family="poisson", terms=_band_by_area("within", "B2", "B3")).fit(X, y)
    assert not _band_own(middle, ["B1", "B4", "B5", "B6"], "B").any()
    assert np.exp(_band_own(middle, ["B2", "B3"], "B")).min() >= 1.15
    said = middle.summary().to_dict()["stretches"][BAND_PAIR]
    assert said == "on Band within 'B2' to 'B3': 1.0 for every other level"


@pytest.mark.parametrize("smoothing", [{}, {"spline_penalty": 0.0}], ids=["smoothed", "unsmoothed"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_set_of_levels_on_each_kind_of_basis(band_book, kind, smoothing):
    """A cubic ps or bs basis has four columns on three levels, more than they can carry."""
    X, y = band_book
    terms = _band_by_area("below", "B3", kind=kind)
    model = sg.SuperGLM(family="poisson", terms=terms, **smoothing).fit(X, y)
    assert not _band_own(model, ["B4", "B5", "B6"], "B").any()
    assert np.exp(_band_own(model, ["B1", "B2", "B3"], "B")).min() >= 1.15
    assert np.isfinite(model.predict(X)).all()


def test_levels_with_numeric_labels_are_reported_as_levels(band_book):
    """Declared order 10, 20, 0, 30: below(20) holds 10 and 20, and is not read as a number."""
    X, y = band_book
    labels = {"B1": 10, "B2": 20, "B3": 0, "B4": 30, "B5": 40, "B6": 50}
    X = X.assign(Band=X["Band"].map(labels))
    band = sg.term("Band", sg.OrderedCategorical(order=list(labels.values()), basis=Spline(k=5)))
    area = sg.cat("Area", base="A")
    terms = [band, area, sg.interaction(band.below(20), area)]
    model = sg.SuperGLM(family="poisson", terms=terms).fit(X, y)
    assert model.summary().to_dict()["stretches"] == {
        BAND_PAIR: "on Band below 20: 1.0 for every other level"
    }
    assert not _band_own(model, [0, 30, 40, 50], "B").any()
    assert _band_own(model, [10, 20], "B").all()


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_tensor_on_a_set_of_levels(band_book, method):
    """In B1 to B3 a power of 14.5 is 1.5 times a power of 6 beyond what it is in B4 to B6."""
    X, y = band_book
    model = getattr(sg.SuperGLM(family="poisson", terms=_band_by_power()), method)(X, y)
    powers = np.array([5.0, 9.0, 14.5])
    for band in ("B4", "B5", "B6"):
        assert not _band_own(model, [band] * 3, powers, BAND_SURFACE).any()
    extra = [
        np.subtract(*_band_own(model, [band] * 2, np.array([14.5, 6.0]), BAND_SURFACE))
        for band in ("B1", "B2", "B3")
    ]
    assert np.log(1.2) <= min(extra) and max(extra) <= np.log(1.9)
    drawn = model.reconstruct_feature(BAND_SURFACE)
    first, third, last = _scores(model, ["B1", "B3", "B6"])
    assert (drawn["x1"][0], drawn["x1"][-1]) == (first, last)
    assert np.all(drawn["relativity"][:, drawn["x1"] > third] == 1.0)
    assert np.ptp(drawn["relativity"][:, drawn["x1"] <= third]) > 0.05
    assert model.summary().to_dict()["stretches"] == {BAND_SURFACE: LOW_BANDS}
    cells = model.rating_table_payload(X, y, impact_bins=()).interactions[0].table.set_index("Band")
    assert list(cells.index) == BANDS and np.all(cells.loc[["B4", "B5", "B6"]] == 1.0)


def test_a_tensor_on_a_set_of_levels_and_a_stretch_of_a_spline(band_book):
    X, y = band_book
    terms = _band_by_power(on_power=("above", 8.0))
    model = sg.SuperGLM(family="poisson", terms=terms).fit_reml(X, y)
    assert not _band_own(
        model, ["B4", "B1", "B3", "B6"], np.array([14.0, 8.0, 5.0, 5.0]), BAND_SURFACE
    ).any()
    assert _band_own(model, ["B1", "B3"], np.array([14.5, 14.5]), BAND_SURFACE).min() >= np.log(
        1.15
    )
    assert model.summary().to_dict()["stretches"] == {
        BAND_SURFACE: f"{LOW_BANDS}; on VehPower above 8: 1.0 up to 8"
    }


def test_a_saved_model_keeps_a_set_of_levels(band_book):
    X, y = band_book
    model = sg.SuperGLM(family="poisson", terms=_band_by_area("below", "B3")).fit_reml(X, y)
    loaded = pickle.loads(pickle.dumps(model))
    assert np.array_equal(loaded.predict(X), model.predict(X))
    assert not _band_own(loaded, ["B4", "B6"], "B").any() and _band_own(loaded, ["B3"], "B").all()
    assert loaded.summary().to_dict()["stretches"] == {BAND_PAIR: LOW_BANDS}


def test_a_set_of_levels_is_placed_on_the_levels_that_have_rows(band_book):
    """A set that holds one level with rows, every one or none is refused, in the levels' own
    labels."""
    X, y = band_book
    for stretch, refusal in [
        (("below", "B1"), "'Band' below 'B1' holds one level with rows, 'B1'.*at least two"),
        (("below", "B6"), "every row of 'Band' lies below 'B6'.*levels run from 'B1' to 'B6'"),
    ]:
        with pytest.raises(ValueError, match=refusal):
            sg.SuperGLM(family="poisson", terms=_band_by_area(*stretch)).fit(X, y)
    rows = (X["Band"] > "B2").to_numpy()
    with pytest.raises(ValueError, match="no row of 'Band' lies below 'B2'.*from 'B3' to 'B6'"):
        sg.SuperGLM(family="poisson", terms=_band_by_area("below", "B2")).fit(X[rows], y[rows])
    with pytest.raises(ValueError, match="'Band' below 'B3' holds one level with rows, 'B3'"):
        sg.SuperGLM(family="poisson", terms=_band_by_area("below", "B3")).fit(X[rows], y[rows])


def test_a_set_of_levels_that_names_the_first_or_last_gives_no_warning(band_book):
    """within('B1', 'B3') and below('B3') hold the same levels where B1 is the first."""
    X, y = band_book
    for stretch in (("within", "B1", "B3"), ("within", "B4", "B6")):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = sg.SuperGLM(family="poisson", terms=_band_by_area(*stretch)).fit(X, y)
        inside = ["B1", "B2", "B3"] if stretch[1] == "B1" else ["B4", "B5", "B6"]
        outside = [band for band in BANDS if band not in inside]
        assert _band_own(model, inside, "B").all() and not _band_own(model, outside, "B").any()
    assert model.summary().to_dict()["stretches"] == {
        BAND_PAIR: "on Band above 'B4': 1.0 for every other level"
    }


# The rows left out, the set, its levels with no row and the levels that are outside it.
NO_ROWS = {
    "below_the_set": (["B1"], ("within", "B2", "B4"), ["B2", "B3", "B4"], ["B1", "B5", "B6"]),
    "above_the_set": (["B6"], ("within", "B3", "B5"), ["B3", "B4", "B5"], ["B1", "B2", "B6"]),
    "the_named_level": (["B1", "B2"], ("within", "B2", "B4"), ["B2", "B3", "B4"], ["B1", "B5"]),
    "all_outside_below": (["B1", "B2"], ("within", "B3", "B5"), ["B3", "B5"], ["B1", "B2", "B6"]),
    "inside_the_set": (["B2"], ("below", "B3"), ["B1", "B3"], ["B4", "B5", "B6"]),
}


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("case", sorted(NO_ROWS))
@pytest.mark.parametrize("partner", ["Area", "VehPower"], ids=["by_level", "tensor"])
def test_a_set_of_levels_is_the_set_named_where_a_level_has_no_rows(
    band_book, case, partner, discrete
):
    """A declared level outside the set is exactly 1.0 whether or not the fit saw a row there."""
    X, y = band_book
    empty, stretch, inside, outside = NO_ROWS[case]
    rows = (~X["Band"].isin(empty)).to_numpy()
    terms = _band_by_area(*stretch) if partner == "Area" else _band_by_power(stretch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = sg.SuperGLM(family="poisson", discrete=discrete, terms=terms).fit(X[rows], y[rows])
    other, base = ("B", "A") if partner == "Area" else (14.5, 6.0)
    name = f"Band:{partner}"
    for fitted in (model, pickle.loads(pickle.dumps(model))):
        assert not _band_own(fitted, outside, other, name).any()
        assert _band_own(fitted, inside, other, name).all()
        # Under the log link, one value of the partner against another is then its own relativity.
        frame = pd.DataFrame({"Band": outside, "Area": "A", "VehPower": 9.0})
        ratio = fitted.predict(frame.assign(**{partner: other}))
        ratio = ratio / fitted.predict(frame.assign(**{partner: base}))
        np.testing.assert_allclose(ratio, ratio[0], rtol=1e-12)
    said = model.summary().to_dict()["stretches"][name]
    words = {"within": "within {!r} to {!r}", "below": "below {!r}"}[stretch[0]]
    assert said == f"on Band {words.format(*stretch[1:])}: 1.0 for every other level"


@pytest.mark.parametrize(
    "empty, open_ended, named, past, read_at",
    [
        (["B1", "B2"], ("below", "B4"), ("within", "B2", "B4"), 1, 2),
        (["B5", "B6"], ("above", "B3"), ("within", "B3", "B5"), 4, 3),
    ],
    ids=["first", "last"],
)
def test_a_level_of_the_set_past_the_rows_reads_the_last_level_that_has_rows(
    band_book, empty, open_ended, named, past, read_at
):
    """As the ordered term's own curve does there, whichever end of the set is named."""
    X, y = band_book
    rows = (~X["Band"].isin(empty)).to_numpy()
    for stretch in (open_ended, named):
        model = sg.SuperGLM(family="poisson", terms=_band_by_area(*stretch)).fit(X[rows], y[rows])
        own = _band_own(model, BANDS, "B")
        assert own[past] == own[read_at] != 0.0


def test_two_sets_of_levels_that_differ_in_a_level_with_no_rows_are_two(band_book):
    """below('B3') holds B1 and within('B2', 'B3') does not. The rows cannot tell them apart,
    which the fit's rank handling takes, as it takes any dependence in the data. Two spellings
    of one set are still one declaration, with or without rows."""
    X, y = band_book
    rows = (X["Band"] > "B1").to_numpy()
    terms = _band_terms(("below", "B3"), ("within", "B2", "B3"))
    model = sg.SuperGLM(family="poisson", terms=terms).fit(X[rows], y[rows])
    assert np.isfinite(model.predict(X[rows])).all()
    assert _band_own(model, ["B1"], "B", "below0").any()
    assert not _band_own(model, ["B1"], "B", "within1").any()
    terms = _band_terms(("below", "B3"), ("within", "B1", "B3"))
    for kept in (rows, np.ones(len(X), dtype=bool)):
        with pytest.raises(ValueError, match="'below0' and 'within1' are both on Band below 'B3'"):
            sg.SuperGLM(family="poisson", terms=terms).fit(X[kept], y[kept])


@pytest.mark.parametrize(
    "stretch, inside, outside",
    [
        (("within", "B2", "B4"), ["B2", "B3", "B4"], ["B1", "B5", "B6"]),
        (("above", "B2"), BANDS[1:], ["B1"]),
    ],
    ids=["rows_outside", "no_row_outside"],
)
def test_a_fold_with_no_row_at_a_level_keeps_the_set_of_levels(band_book, stretch, inside, outside):
    """Every row of B1 is held out, so the fold's model never sees one and still predicts it,
    also where B1 is the one level the set leaves out."""
    from sklearn.model_selection import PredefinedSplit

    X, y = band_book
    cv = PredefinedSplit(np.where((X["Band"] == "B1") | (np.arange(len(X)) % 3 == 0), 0, -1))
    model = sg.SuperGLM(family="poisson", terms=_band_by_area(*stretch))
    (fold,) = sg.cross_validate(
        model, X, y, cv=cv, return_estimators=True, error_score="raise"
    ).estimators
    assert not _band_own(fold, outside, "B").any()
    assert _band_own(fold, inside, "B").all()


def test_a_basis_that_selects_cannot_carry_a_set_of_levels(band_book):
    X, y = band_book
    model = sg.SuperGLM(family="poisson", terms=_band_by_area("below", "B3", select=True))
    with pytest.raises(NotImplementedError, match="'Band' has select=True.*drop select=True"):
        model.fit(X, y)


@pytest.mark.parametrize("smoothing", [{}, {"spline_penalty": 0.0}], ids=["smoothed", "unsmoothed"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("left", ["row", "claim"])
def test_a_set_of_two_levels_where_one_says_nothing_of_an_area(band_book, left, method, smoothing):
    """B has no row, or no claim, in B2. Two levels carry a straight line with no penalty, and
    B's is fitted on its rows in B1 alone: the fit finds its rank, and gives B its own claims."""
    X, y = band_book
    X, y, empty = X.iloc[:3000], y[:3000].copy(), (X["Area"] == "B") & (X["Band"] == "B2")
    empty = empty.to_numpy()[:3000]
    if left == "row":
        X, y = X[~empty], y[~empty]
    else:
        y[empty] = 0.0
    model = sg.SuperGLM(family="poisson", terms=_band_by_area("below", "B2"), **smoothing)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the claim-free band is reported, as on any set
        getattr(model, method)(X, y)
    assert not _band_own(model, BANDS[2:], "B").any()
    assert not any(BAND_PAIR in name for name in model._reml_lambdas or {})
    if left == "claim":
        np.testing.assert_allclose(*_band_own(model, ["B1", "B2"], "B"), rtol=1e-9)
    low = ((X["Area"] == "B") & (X["Band"] == "B1")).to_numpy()
    np.testing.assert_allclose(model.predict(X[low]).sum(), y[low].sum(), rtol=1e-4)


def test_two_sets_of_levels_fit_side_by_side(band_book):
    X, y = band_book
    band, area = _band(), sg.cat("Area", base="A")
    pairs = [
        sg.interaction(band.below("B2"), area, name="low"),
        sg.interaction(band.above("B5"), area, name="high"),
    ]
    model = sg.SuperGLM(family="poisson", terms=[band, area, *pairs]).fit(X, y)
    assert not _band_own(model, ["B3", "B4", "B5", "B6"], "B", "low").any()
    assert not _band_own(model, ["B1", "B2", "B3", "B4"], "B", "high").any()
    assert np.exp(_band_own(model, ["B1", "B2"], "B", "low")).min() >= 1.15


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_sets_of_levels_that_overlap_are_fitted(band_book, method, discrete):
    """Both hold B3 and B4, where the fit's rank handling shares one loading between them."""
    X, y = band_book
    band, area = _band(), sg.cat("Area", base="A")
    pairs = [
        sg.interaction(band.below("B4"), area, name="low"),
        sg.interaction(band.above("B3"), area, name="high"),
    ]
    model = sg.SuperGLM(family="poisson", discrete=discrete, terms=[band, area, *pairs])
    model = getattr(model, method)(X, y)
    assert not _band_own(model, ["B5", "B6"], "B", "low").any()
    assert not _band_own(model, ["B1", "B2"], "B", "high").any()
    frame = pd.DataFrame({"Band": BANDS, "VehPower": 9.0})
    ratio = model.predict(frame.assign(Area="B")) / model.predict(frame.assign(Area="A"))
    np.testing.assert_allclose(ratio, 1.1 * np.array([1.5, 1.4, 1.3, 1.0, 1.0, 1.0]), rtol=0.15)


def test_a_set_of_levels_built_directly_is_refused_on_the_resolved_spline(band_book):
    """Built on the term's inner spline, where the labels are gone, it refuses the label."""
    from superglm.features.interaction import SplineCategorical

    X, _ = band_book
    band, area = sg.OrderedCategorical(order=BANDS, basis=Spline(k=5)), sg.Categorical(base="A")
    band.build(X["Band"].to_numpy())
    area.build(X["Area"].to_numpy())
    scores = band._map_to_numeric(X["Band"].to_numpy())
    spec = SplineCategorical("Band", "Area", stretch=((None, "B3"), None))
    with pytest.raises(ValueError, match="ends at 'B3', a band label.*give a number"):
        spec.build(scores, X["Area"].to_numpy(), {"Band": band._basis_spline, "Area": area})


def test_no_claim_at_the_last_levels_of_a_set_is_held_flat(band_book):
    """B has no claim in B3: its curve there is held at its value in B2, with no taper, and
    the interaction is still exactly 1.0 from B4 on."""
    from superglm.diagnostics.separation import SeparationWarning

    X, y = band_book
    y = np.where((X["Area"] == "B") & (X["Band"] == "B3"), 0.0, y)
    model = sg.SuperGLM(family="poisson", terms=_band_by_area("below", "B3"))
    with pytest.warns(SeparationWarning, match="held at its value at Band") as caught:
        model.fit(X, y)
    assert not any("tapered" in str(w.message) for w in caught)
    own = _band_own(model, ["B1", "B2", "B3", "B4", "B5", "B6"], "B")
    np.testing.assert_allclose(own[2], own[1], rtol=1e-12)
    assert own[1] != 0.0 and not own[3:].any()
    (curve,) = [c for c in model._interaction_specs[BAND_PAIR]._separated_curves if c.level == "B"]
    assert [(r.held_at, r.tapered_to) for r in curve.ranges] == [(_scores(model, ["B2"])[0], None)]
    # The fit read the same rows: B's training rows in B3 carry its value in B2.
    beta = np.zeros(len(model.result.beta))
    for group in (g for g in model._groups if g.feature_name == BAND_PAIR):
        beta[group.sl] = model.result.beta[group.sl]
    eta = model._dm.matvec(beta)
    rows = (X["Area"] == "B").to_numpy()
    np.testing.assert_allclose(eta[rows & (X["Band"] == "B3").to_numpy()], own[1], rtol=1e-9)
    assert not eta[rows & (X["Band"] > "B3").to_numpy()].any()


def _at_one_value(book, column, others, left):
    """Areas A and B, B with no claim, or no row (``left``), at the values ``others``."""
    X, y = book
    out = ((X["Area"] == "B") & X[column].isin(others)).to_numpy()
    keep = (X["Area"] != "C").to_numpy() & ~(out & (left == "row"))
    return X[keep].reset_index(drop=True), np.where(out, 0.0, y)[keep]


def _read(X, column, others):
    """The rows of ``_at_one_value`` a fit reads: B's claim-free ranges are longer than chance."""
    return ~((X["Area"] == "B") & X[column].isin(others)).to_numpy()


def _fit_reml(X, y, terms, **options):
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms, **options)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the claim-free values are reported, as on any stretch
        return model.fit_reml(X, y)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("left", ["row", "claim"])
@pytest.mark.parametrize("on", ["bands", "ages"])
def test_a_level_at_one_value_of_a_stretch_fits_as_one_number(band_book, book, on, left, discrete):
    """B's rows, or its claims, are all at one value, so one number is all of its curve there is to
    fit, and the fit is that of a column holding it. The curve's other unpenalised direction, zero
    at that value, is seen by nothing: counted or not by its rounding, it put 1 on EDF."""
    if on == "bands":
        X, y = _at_one_value(band_book, "Band", ["B2", "B3"], left)
        read = _read(X, "Band", ["B2", "B3"])
        term = _band(kind="ps")
        stretch, held = term.below("B3"), X["Band"].isin(["B1", "B2", "B3"])
    else:
        others = set(range(18, 30)) - {25}
        X, y = _at_one_value(book, "DrivAge", others, left)
        read = _read(X, "DrivAge", others)
        term = sg.s("DrivAge", kind="ps", k=10, degree=1, m=3)
        ages = X["DrivAge"].to_numpy()
        stretch = term.below(30)
        held = ages == 25.0 if left == "row" else _taper(ages, 25.0, 30.0)
    X["loading"] = np.where(X["Area"] == "B", held, 0.0)
    area = sg.cat("Area", base="A")
    curve = _fit_reml(X, y, [term, area, sg.interaction(stretch, area)], discrete=discrete)
    column = sg.term("loading", sg.Numeric())
    number = _fit_reml(X[read], y[read], [term, area, column], discrete=discrete)
    assert curve.reml_diagnostics()["converged"]
    assert curve.result.effective_df == pytest.approx(number.result.effective_df, abs=1e-3)
    np.testing.assert_allclose(curve.predict(X), number.predict(X), rtol=1e-4)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_level_held_at_one_value_of_the_whole_term_is_measured(band_book, discrete):
    """B's curve is centred where it is held, so it is zero, and the fit is that of no curve: B's
    own relativity is what its claims in B3 say, with a standard error."""
    others = [band for band in BANDS if band != "B3"]
    X, y = _at_one_value(band_book, "Band", others, "claim")
    read = _read(X, "Band", others)
    band, area = _band(kind="ps"), sg.cat("Area", base="A")
    held = _fit_reml(X, y, [band, area, sg.interaction(band, area)], discrete=discrete)
    none = _fit_reml(X[read], y[read], [band, area], discrete=discrete)
    assert held.result.effective_df == pytest.approx(none.result.effective_df, abs=1e-3)
    np.testing.assert_allclose(held.predict(X), none.predict(X), rtol=1e-4)
    errors = [
        model.relativities(with_se=True)["Area"]["se_log_relativity"] for model in (held, none)
    ]
    assert np.isfinite(errors[0]).all()
    np.testing.assert_allclose(*errors, rtol=1e-4)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("left", ["row", "claim"])
def test_a_level_at_one_value_has_no_column_its_rows_and_penalty_leave_at_zero(
    band_book, left, discrete
):
    """The whitening makes a level's Gram and penalty sum to the identity. A direction that neither
    sees adds a column of rounding, scaled up by 10,000, where the sum is zero instead."""
    X, y = _at_one_value(band_book, "Band", ["B2", "B3"], left)
    area, band = sg.cat("Area", base="A"), _band(kind="ps")
    terms = [band, area, sg.interaction(band.below("B3"), area)]
    model = sg.SuperGLM(
        family="poisson", selection_penalty=0.0, spline_penalty=1.0, discrete=discrete, terms=terms
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    ((index, group),) = [(i, g) for i, g in enumerate(model._groups) if g.feature_name == BAND_PAIR]
    block = model._dm.group_matrices[index]
    rows = block.toarray()[(X["Area"] == "B").to_numpy()]
    penalty = block.R_inv.T @ block.omega @ block.R_inv
    total = np.linalg.eigvalsh(rows.T @ rows / len(rows) + penalty)
    np.testing.assert_allclose(total, np.ones(group.size), atol=1e-6)


@pytest.mark.parametrize("left", ["row", "claim"])
def test_a_level_keeps_its_one_number_over_the_stretch(band_book, left):
    """B's curve is flat over the set. A prediction in B2 or B3 is named where B has no row there;
    where B has rows but no claim the curve is held, which the fit itself reports."""
    X, y = _at_one_value(band_book, "Band", ["B2", "B3"], left)
    area, band = sg.cat("Area", base="A"), _band(kind="ps")
    model = _fit_reml(X, y, [band, area, sg.interaction(band.below("B3"), area)])
    own = _band_own(model, BANDS, "B")
    assert abs(own[0]) > 0.05 and not own[3:].any()
    np.testing.assert_allclose(own[:3], own[0], rtol=1e-9)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(pd.DataFrame({"Band": BANDS * 2, "Area": ["A"] * 6 + ["B"] * 6}))
    rows = [w.message.rows.tolist() for w in caught if hasattr(w.message, "rows")]
    assert rows == ([[7, 8]] if left == "row" else [])


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_level_at_two_values_keeps_every_direction_its_penalty_sees(discrete):
    """The weakest directions of a third-difference penalty on 100 coefficients are a billionth of
    its strongest, and a heavy weight still holds them: they are not the curve's to leave out."""
    own = np.tile([-0.8, -0.6], 40)
    X = pd.DataFrame({"x": np.r_[np.linspace(-1, 1, 200), own], "g": ["A"] * 200 + ["B"] * 80})
    y = np.r_[np.zeros(200), np.where(own < -0.7, -1.0, 1.0)]
    x, g = sg.s("x", kind="ps", k=100, m=3), sg.cat("g", base="A")
    model = sg.SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=1e8,
        discrete=discrete,
        terms=[x, g, sg.interaction(x, g)],
    ).fit(X, y)
    np.testing.assert_allclose(model.predict(X)[200:], y[200:], atol=1e-6)


def _no_claim_below(first, levels, kind="ps", cap=None, nested=False):
    """Build a dataset where ``levels`` have only zero responses below band ``first``, where their curves begin.

    When ``nested`` is true, level ``"c"`` appears only in B1–B3 alongside a ``country`` factor
    whose level ``"Y"`` coincides with ``area == "c"``.
    """
    rng = np.random.default_rng(0)
    order = [f"B{i}" for i in range(1, 9)]
    band, area = rng.integers(0, 8, 4000), rng.choice(["a", "b", "c"], 4000)
    X = pd.DataFrame({"band": np.array(order)[band], "area": area})
    X["country"] = np.where(area == "c", "Y", "X")
    out = np.isin(area, levels) & (band < order.index(first))
    y = np.where(out, 0.0, rng.poisson(0.5, 4000))
    curve = sg.term("band", sg.OrderedCategorical(order=order, basis=sg.Spline(kind, n_knots=4)))
    factor = sg.cat("area", base="a", constraint=cap)
    terms = [curve, factor, sg.interaction(curve.above(first), factor)]
    if nested:
        terms, kept = [*terms, sg.cat("country", base="X")], (area != "c") | (band < 3)
        X, y, out = X[kept].reset_index(drop=True), y[kept], out[kept]
    return X, y, out, terms


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("model", ["glm", "lss"])
@pytest.mark.parametrize(
    "book",
    [
        {"first": "B2", "levels": ["b", "c"]},
        {"first": "B7", "levels": ["c"], "kind": "cr"},
        {"first": "B2", "levels": ["c"], "nested": True},
    ],
    ids=["two_levels", "two_bands", "nested"],
)
def test_a_level_with_no_claim_outside_its_stretch_counts_once_on_every_route(
    model, discrete, book
):
    """Verify that a level with all-zero responses outside its stretch counts 1 EDF on every route.

    If this failed, exact and binned ``SuperGLM``/``SuperLSS`` fits would disagree on EDF,
    double-count nested factors, fail to flag predictions outside the stretch, or blank healthy
    standard errors inside the stretch.
    """
    X, y, out, terms = _no_claim_below(**book)

    def fit(X, y):
        if model == "glm":
            return _fit_reml(X, y, terms, discrete=discrete)
        family = sg.PoissonLS()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = sg.SuperLSS(family, family.mean(*terms), discrete=discrete)
            # Fit the nested case with fixed lambdas. Level "c" has rows at only two bands of its
            # curve, so no row informs its smoothing and rounding decides where REML stops.
            return fitted.fit(X, y, lambdas=100.0) if "nested" in book else fitted.fit_reml(X, y)

    def edf(fitted):
        return fitted.result.effective_df if model == "glm" else fitted.result_.total_effective_df

    every, others = fit(X, y), fit(X[~out].reset_index(drop=True), y[~out])
    assert edf(every) == pytest.approx(edf(others) + len(book["levels"]), abs=1e-2)
    cells = X.assign(out=out).drop_duplicates(["band", "area"], ignore_index=True)
    with pytest.warns(sg.NonEstimablePredictionWarning) as caught:
        rates = every.predict(cells)
    unseen = cells["out"].to_numpy()
    assert caught[0].message.rows.tolist() == np.flatnonzero(unseen).tolist()
    assert rates[unseen].max() < 1e-3
    np.testing.assert_allclose(rates[~unseen], others.predict(cells[~unseen]), rtol=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        errors, own = (
            np.ravel(fitted.predict_link(cells, se_fit=True)[1]) for fitted in (every, others)
        )
    assert np.isnan(errors).tolist() == unseen.tolist()
    np.testing.assert_allclose(errors[~unseen], own[~unseen], rtol=1e-2)
    if model == "lss":
        assert np.isnan(every.term_test("mean", "band:area[c]").p_value)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_capped_effect_with_no_claim_outside_its_stretch_counts_nothing(discrete):
    """Pin that a level held at a binding relativity cap contributes 0 EDF even with rank loss elsewhere.

    Guards against counting a cap-bounded level as a separated direction when an unrelated
    duplicated factor lowers the terminal rank.
    """
    X, y, _, terms = _no_claim_below("B2", ["c"], cap=sg.Constraint.fit.cap(0.5, 2.0))
    X["plan"] = X["plan_name"] = np.random.default_rng(1).choice(["u", "v"], len(X))
    terms += [sg.cat("plan", base="u"), sg.cat("plan_name", base="u")]
    family = sg.PoissonLS()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sg.SuperLSS(family, family.mean(*terms), discrete=discrete).fit_reml(X, y)
    assert model.result_.term_edf["mean:area"] == pytest.approx(1.0)


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_curve_beside_no_claims_has_no_test_at_fixed_smoothing(discrete):
    """Verify that fixed-smoothing ``SuperGLM.fit()`` withholds the Wald test for a stretch curve with undetermined height.

    Otherwise ``summary()`` would print a spurious test statistic for a level whose outside-stretch
    responses are all zero.
    """
    X, y, _, terms = _no_claim_below("B2", ["c"])
    model = sg.SuperGLM(family="poisson", terms=terms, discrete=discrete)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model.fit(X, y)
    tests = {row.name: row.wald_chi2 for row in model.summary()._coef_rows}
    assert tests["band:area[c]"] is None and tests["band:area[b]"] > 0.0


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_level_with_no_claim_outside_its_stretch_is_named(band_book, discrete):
    """Verify that both exact and binned ``fit_reml()`` emit a single ``SeparationWarning`` naming the level.

    Otherwise the exact route stays silent and the binned route misreports the separated level as
    weakly identified noise.
    """
    X, y = band_book
    X, y = X.iloc[:4000], y[:4000]
    y = np.where((X["Area"] == "B") & ~X["Band"].isin(["B1", "B2", "B3"]), 0.0, y)
    band, area = _band(kind="ps"), sg.cat("Area", base="A")
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        discrete=discrete,
        terms=[band, area, sg.interaction(band.below("B3"), area)],
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y)
    (said,) = [w for w in caught if issubclass(w.category, UserWarning)]
    assert said.category is sg.SeparationWarning and "Area[B]" in str(said.message)
