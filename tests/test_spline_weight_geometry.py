"""Declared sample-weight contracts for learned spline geometry."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from superglm import Piecewise, PSpline, Spline, SuperGLM, Tweedie

_X = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 8.0])
_WEIGHT = np.array([1, 4, 2, 6, 1, 3, 5, 1, 4, 2, 3, 1], dtype=np.float64)


@pytest.mark.parametrize("strategy", ["quantile_rows", "quantile_tempered"])
@pytest.mark.parametrize("kind", ["ps", "cr_cardinal"])
def test_integer_frequency_knots_match_literal_row_replication(strategy, kind):
    """Compact frequency mass reproduces the existing expanded-row algorithms."""
    repeated = np.repeat(np.arange(len(_X)), _WEIGHT.astype(np.intp))

    weighted = Spline(kind=kind, n_knots=4, knot_strategy=strategy)
    replicated = Spline(kind=kind, n_knots=4, knot_strategy=strategy)
    weighted.build(_X, sample_weight=_WEIGHT)
    replicated.build(_X[repeated])

    assert weighted.fitted_boundary == replicated.fitted_boundary
    np.testing.assert_allclose(weighted.fitted_knots, replicated.fitted_knots, rtol=0.0)


@pytest.mark.parametrize("strategy", ["uniform", "quantile"])
def test_positive_frequency_magnitude_does_not_move_control_strategies(strategy):
    """Uniform and unique-value quantiles are replication-invariant controls."""
    repeated = np.repeat(np.arange(len(_X)), _WEIGHT.astype(np.intp))

    weighted = Spline(kind="ps", n_knots=4, knot_strategy=strategy)
    replicated = Spline(kind="ps", n_knots=4, knot_strategy=strategy)
    weighted.build(_X, sample_weight=_WEIGHT)
    replicated.build(_X[repeated])

    assert weighted.fitted_boundary == replicated.fitted_boundary
    np.testing.assert_allclose(weighted.fitted_knots, replicated.fitted_knots, rtol=0.0)


@pytest.mark.parametrize(
    "strategy",
    ["uniform", "quantile", "quantile_rows", "quantile_tempered"],
)
def test_zero_frequency_row_is_absent_from_all_main_spline_geometry(strategy):
    x = np.array([-1.0, -0.5, 0.0, 0.5, 1.0, 100.0])
    weight = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.0])
    active = weight > 0.0

    weighted = Spline(kind="ps", n_knots=2, knot_strategy=strategy)
    omitted = Spline(kind="ps", n_knots=2, knot_strategy=strategy)
    weighted.build(x, sample_weight=weight)
    omitted.build(x[active])

    assert weighted.fitted_boundary == (-1.0, 1.0)
    assert weighted.fitted_boundary == omitted.fitted_boundary
    np.testing.assert_allclose(weighted.fitted_knots, omitted.fitted_knots, rtol=0.0)


def _gaussian_model(strategy: str, *, discrete: bool, semantics: str = "frequency") -> SuperGLM:
    return SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.6,
        discrete=discrete,
        n_bins=5,
        features={"x": PSpline(n_knots=4, knot_strategy=strategy)},
        weight_semantics=semantics,
    )


@pytest.mark.parametrize("strategy", ["quantile_rows", "quantile_tempered"])
@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
@pytest.mark.parametrize("fit_method", ["fit", "fit_reml"])
def test_frequency_geometry_and_fit_match_replication(strategy, discrete, fit_method):
    """The family contract reaches both fit entry points and spline build paths."""
    y = 1.0 + 0.3 * _X + 0.05 * _X**2
    repeated = np.repeat(np.arange(len(_X)), _WEIGHT.astype(np.intp))
    frame = pd.DataFrame({"x": _X})
    repeated_frame = frame.iloc[repeated].reset_index(drop=True)

    weighted = _gaussian_model(strategy, discrete=discrete)
    replicated = _gaussian_model(strategy, discrete=discrete)
    if fit_method == "fit_reml":
        weighted.fit_reml(frame, y, sample_weight=_WEIGHT, max_reml_iter=2)
        replicated.fit_reml(repeated_frame, y[repeated], max_reml_iter=2)
    else:
        weighted.fit(frame, y, sample_weight=_WEIGHT)
        replicated.fit(repeated_frame, y[repeated])

    weighted_knots = weighted.knot_summary()["x"]
    replicated_knots = replicated.knot_summary()["x"]
    assert weighted_knots["boundary"] == replicated_knots["boundary"]
    np.testing.assert_allclose(
        weighted_knots["interior_knots"],
        replicated_knots["interior_knots"],
        rtol=0.0,
    )
    np.testing.assert_allclose(
        weighted.predict(frame),
        replicated.predict(frame),
        rtol=1e-11,
        atol=1e-11,
    )


@pytest.mark.parametrize("discrete", [False, True], ids=["dense", "discrete"])
def test_zero_frequency_uniform_outlier_matches_literal_omission(discrete):
    """Regression: x=100, w=0 must not widen the active [-1, 1] spline."""
    x = np.array([-1.0, 0.0, 1.0, 100.0])
    y = np.array([0.0, 1.0, 0.0, 50.0])
    weight = np.array([1.0, 1.0, 1.0, 0.0])
    active = weight > 0.0
    frame = pd.DataFrame({"x": x})
    active_frame = frame.loc[active].reset_index(drop=True)

    def model() -> SuperGLM:
        return SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            spline_penalty=0.8,
            discrete=discrete,
            n_bins=2,
            features={"x": PSpline(n_knots=2, knot_strategy="uniform")},
            weight_semantics="frequency",
        )

    weighted = model().fit(frame, y, sample_weight=weight)
    omitted = model().fit(active_frame, y[active])

    assert weighted.knot_summary()["x"]["boundary"] == (-1.0, 1.0)
    np.testing.assert_allclose(
        weighted.predict(active_frame),
        omitted.predict(active_frame),
        rtol=1e-12,
        atol=1e-12,
    )


@pytest.mark.parametrize("strategy", ["quantile_rows", "quantile_tempered"])
def test_tweedie_prior_weights_keep_physical_row_knot_geometry(strategy):
    """EDM prior weights change likelihood precision, not row geometry."""
    frame = pd.DataFrame({"x": _X})
    # Not a log-line: the general penalty leaves lines unpenalised, so such a y
    # is fitted exactly, its deviance is round-off and phi is not positive.
    y = np.exp(0.1 + 0.05 * _X + 0.1 * np.sin(_X))

    def model() -> SuperGLM:
        return SuperGLM(
            family=Tweedie(p=1.5),
            selection_penalty=0.0,
            spline_penalty=0.6,
            features={"x": PSpline(n_knots=4, knot_strategy=strategy)},
        )

    weighted = model().fit(frame, y, sample_weight=_WEIGHT)
    physical_rows = model().fit(frame, y, sample_weight=np.ones_like(_WEIGHT))

    weighted_knots = weighted.knot_summary()["x"]
    physical_knots = physical_rows.knot_summary()["x"]
    assert weighted_knots["boundary"] == physical_knots["boundary"]
    np.testing.assert_allclose(
        weighted_knots["interior_knots"],
        physical_knots["interior_knots"],
        rtol=0.0,
    )


def test_prior_weights_do_not_move_piecewise_placement_or_base():
    """Piecewise int-mode placement and base selection are model geometry.

    A prior weight is a precision, not frequency mass, so knot placement and
    ``base='most_exposed'`` follow physical rows -- the same rule the spline
    strategies above follow (explicit-breaks mode has no learned placement to
    move).  The rule now follows the declared contract rather than the family,
    which is what the two arms below check: the same Tweedie model moves its
    knots under ``"frequency"`` and does not under ``"prior"``, so the
    equality is not vacuous and the family is not what decides it.
    """
    rng = np.random.default_rng(7)
    x = np.round(rng.uniform(0.0, 40.0, 400), 0)
    weight = np.where(x > 30.0, 9.0, 0.5)
    y = rng.poisson(2.0, 400).astype(np.float64)
    frame = pd.DataFrame({"x": x})

    def fitted_spec(family, sample_weight, semantics):
        model = SuperGLM(
            family=family,
            features={"x": Piecewise(3, base="most_exposed")},
            weight_semantics=semantics,
        )
        model.fit(frame, y, sample_weight=sample_weight)
        return model._specs["x"]

    prior_weighted = fitted_spec(Tweedie(p=1.5), weight, "prior")
    prior_unweighted = fitted_spec(Tweedie(p=1.5), None, "prior")
    np.testing.assert_array_equal(prior_weighted._knots, prior_unweighted._knots)
    assert prior_weighted._base_index == prior_unweighted._base_index

    frequency_weighted = fitted_spec(Tweedie(p=1.5), weight, "frequency")
    assert not np.array_equal(frequency_weighted._knots, prior_unweighted._knots)


def test_prior_weights_do_not_move_hosted_piecewise_geometry():
    """The physical-rows rule reaches an OrderedCategorical's inner Piecewise.

    Hosted int-mode placement and ``base='most_exposed'`` are the same MODEL
    geometry as the numeric term's, so under the prior contract they must
    match the no-weights result. Observed before that rule existed: prior
    weights heaped on the upper bands pulled the placement to [0, 5, 6, 7]
    with base index 3, against the physical-rows [0, 2, 4, 5, 7] with base
    index 1 -- which is what the frequency arm below still produces, and is
    the control proving the equality is not vacuous. Polynomial
    standardization deliberately keeps following ``sample_weight`` under
    either contract (the inference-geometry rule), so only the Piecewise inner
    is pinned here.
    """
    from superglm import OrderedCategorical

    levels = [f"Mi{i:03d}" for i in range(8)]
    rng = np.random.default_rng(7)
    bands = rng.choice(levels, 400)
    positions = np.array([levels.index(band) for band in bands], dtype=np.float64)
    weight = np.where(positions > 5.0, 9.0, 0.5)
    y = rng.poisson(2.0, 400).astype(np.float64)
    frame = pd.DataFrame({"band": bands})

    def fitted_inner(family, sample_weight, semantics):
        model = SuperGLM(
            family=family,
            features={
                "band": OrderedCategorical(order=levels, basis=Piecewise(3, base="most_exposed"))
            },
            weight_semantics=semantics,
        )
        model.fit(frame, y, sample_weight=sample_weight)
        return model._specs["band"]._spline

    prior_weighted = fitted_inner(Tweedie(p=1.5), weight, "prior")
    prior_unweighted = fitted_inner(Tweedie(p=1.5), None, "prior")
    np.testing.assert_array_equal(prior_weighted._knots, prior_unweighted._knots)
    assert prior_weighted._base_index == prior_unweighted._base_index

    frequency_weighted = fitted_inner(Tweedie(p=1.5), weight, "frequency")
    assert not np.array_equal(frequency_weighted._knots, prior_unweighted._knots)


def test_scalar_ordered_reporting_mass_is_separate_from_inner_prior_geometry():
    """Reporting follows exposure while the learned spline follows physical rows.

    ``L0`` wins by row count, while ``L7`` wins by sample-weight mass. Sending
    one stream to both decisions either reports against the wrong level or
    moves the quantile-row knots away from the unit-physical reference.
    """
    from superglm import OrderedCategorical

    levels = [f"L{index}" for index in range(8)]
    counts = np.array([10, 2, 6, 5, 4, 3, 2, 1], dtype=np.intp)
    labels = np.repeat(levels, counts)
    positions = np.repeat(np.arange(len(levels), dtype=np.float64), counts)
    weight = np.where(labels == "L7", 20.0, 1.0)
    frame = pd.DataFrame({"band": labels})
    response = 0.4 + 0.2 * positions - 0.03 * positions**2

    def fit(sample_weight):
        model = SuperGLM(
            family="gaussian",
            selection_penalty=0.0,
            features={
                "band": OrderedCategorical(
                    order=levels,
                    base="most_exposed",
                    basis=Spline(
                        kind="cr",
                        n_knots=5,
                        knot_strategy="quantile_rows",
                    ),
                )
            },
            weight_semantics="prior",
        )
        model.fit(frame, response, sample_weight=sample_weight)
        return model._specs["band"]

    weighted = fit(weight)
    physical = fit(np.ones_like(weight))

    assert weighted._base_level == "L7"
    assert physical._base_level == "L0"
    np.testing.assert_array_equal(weighted._basis_spline._knots, physical._basis_spline._knots)


def test_direct_ordered_build_uses_sample_weight_for_outer_and_inner_state():
    """The split compiler contract does not change the direct feature API."""
    from superglm import OrderedCategorical

    levels = [f"L{index}" for index in range(8)]
    counts = np.array([10, 2, 6, 5, 4, 3, 2, 1], dtype=np.intp)
    labels = np.repeat(levels, counts)
    positions = np.repeat(np.linspace(0.0, 1.0, len(levels)), counts)
    weight = np.where(labels == "L7", 20.0, 1.0)
    inner = Spline(kind="cr", n_knots=5, knot_strategy="quantile_rows")
    spec = OrderedCategorical(order=levels, base="most_exposed", basis=inner)

    spec.build(labels, sample_weight=weight)
    reference = Spline(kind="cr", n_knots=5, knot_strategy="quantile_rows")
    reference.build(positions, sample_weight=weight)

    assert spec._base_level == "L7"
    np.testing.assert_array_equal(spec._basis_spline._knots, reference._knots)


@pytest.mark.parametrize("select", [False, True], ids=["plain", "select"])
@pytest.mark.parametrize("tied", ["low", "high", "both", "no knot left"])
def test_a_natural_cubic_curve_keeps_its_knots_inside_a_boundary_many_rows_share(tied, select):
    """Natural cubic splines keep interior knots strictly inside boundaries shared by many rows.

    When many rows share the minimum or maximum value, ``knot_strategy="quantile_rows"`` places
    a quantile on the boundary already clamped by ``kind="cr"``, which would repeat the end
    knot and make the basis singular. Fitted interior knots stay strictly inside the boundary
    and reproduce the same predictions when passed back explicitly.
    """
    rng = np.random.default_rng(5)
    x = rng.normal(13.0, 0.8, 900)
    ends = {"low": (200, 0), "high": (0, 200), "both": (200, 200), "no knot left": (360, 360)}[tied]
    x[: ends[0]] = 0.0
    x[len(x) - ends[1] :] = 20.0
    frame = pd.DataFrame({"x": x})
    y = rng.poisson(np.exp(0.3 * np.sin(x)))

    def fit(**knots):
        curve = Spline(kind="cr", select=select, **knots)
        return SuperGLM(family="poisson", selection_penalty=0.0, features={"x": curve}).fit_reml(
            frame, y
        )

    model = fit(k=4 if tied == "no knot left" else 8, knot_strategy="quantile_rows")
    spec = model._specs["x"]
    low, high = spec.fitted_boundary
    assert (low, high) == (x.min(), x.max())
    assert np.all((spec.fitted_knots > low) & (spec.fitted_knots < high))
    assert model.reml_diagnostics()["converged"]
    again = fit(knots=spec.fitted_knots, boundary=spec.fitted_boundary)
    grid = pd.DataFrame({"x": np.linspace(low, high, 50)})
    np.testing.assert_allclose(again.predict(grid), model.predict(grid), rtol=1e-9)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("select", [False, True], ids=["plain", "select"])
def test_a_natural_cubic_curve_refuses_stated_knots_outside_its_boundary(select):
    """Pins that an explicit natural-cubic knot outside the data boundary raises ValueError.

    Unlike automatic quantile knots coinciding with a boundary, a user-supplied knot outside
    the data range is refused rather than silently dropped, with or without ``select=True``.
    """
    x = np.random.default_rng(5).uniform(0.0, 20.0, 300)
    frame, y = pd.DataFrame({"x": x}), np.ones(300)
    curve = Spline(kind="cr", knots=[5.0, 10.0, 25.0], select=select)
    model = SuperGLM(family="poisson", selection_penalty=0.0, features={"x": curve})
    with pytest.raises(ValueError, match="25"):
        model.fit(frame, y)
