"""Rows past a level's last response, left out of the fit where chance does not explain them.

A spline-by-level interaction holds a level's curve where the level has no response. The
rows there used to stay in the fit, and pulled the curve down at the values just before
them, the held value included: 0.054 where the level's rate was 0.83 (issue #876).
"""

import lzma
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import special

import superglm as sg
from superglm import SeparationWarning, SuperGLM, families
from superglm.export.summary import build_summary_export_payload

KEYS = ("DrivAge", "Area")
PAIR = "DrivAge:Area"


def rate(age, area):
    """The book's true response rate."""
    factor = np.select([area == "B", area == "C"], [1.10, 0.9], 1.0)
    return factor * np.exp(-0.3 + 0.6 * np.exp(-(np.asarray(age) - 18) / 12.0))


def book(n=4000, empty=(60, 90), seed=20261209, **columns):
    """A frame, its true rates and the rows of B at the ages ``empty``, which get no response."""
    rng = np.random.default_rng(seed)
    young = rng.uniform(size=n) < 0.35
    age = np.where(young, rng.integers(18, 30, size=n), rng.integers(30, 91, size=n)).astype(float)
    area = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
    X = pd.DataFrame({"DrivAge": age, "Area": area})
    out = ((X["Area"] == "B") & X["DrivAge"].between(*empty)).to_numpy()
    return X.assign(**columns), rate(age, area), out


def poisson_book(**options):
    X, mean, out = book(**options)
    y = np.random.default_rng(3).poisson(mean).astype(float)
    return X, np.where(out, 0.0, y), out


def declared(spline=None, family="poisson", extra=None, **options):
    return SuperGLM(
        family=family,
        selection_penalty=0.0,
        features={
            "DrivAge": spline or sg.Spline(n_knots=10),
            "Area": sg.Categorical(base="A"),
            **(extra or {}),
        },
        interactions=[KEYS],
        **options,
    )


def fitted(model, X, y, method="fit_reml", **data):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        warnings.simplefilter("error", RuntimeWarning)
        return getattr(model, method)(X, y, **data)


def without_the_rows(model, X, y, out, method="fit_reml", extra=None, constraint=None, **data):
    """The same model on the frame without the rows ``out``: ``model``'s knots, no hold to find."""
    spline = model._specs["DrivAge"]
    inner = spline._knots[spline.degree + 1 : -spline.degree - 1]
    other = declared(
        sg.Spline(knots=inner, boundary=(spline._lo, spline._hi), constraint=constraint),
        model.family,
        extra,
        separation="ignore",
        discrete=model._discrete,
        n_bins=model._n_bins,
        weight_semantics=model._weight_semantics,
    )
    kept = {name: None if value is None else value[~out] for name, value in data.items()}
    return getattr(other, method)(X[~out].reset_index(drop=True), y[~out], **kept)


def left_out(model):
    return int(np.count_nonzero(model._fit_weights == 0.0))


def level_rates(model, ages, level="B"):
    return model.predict(pd.DataFrame({"DrivAge": np.asarray(ages, float), "Area": level}))


@pytest.mark.parametrize("empty, near", [((60, 90), (58, 59)), ((18, 39), (40, 41))])
@pytest.mark.parametrize(
    "method, discrete", [("fit", True), ("fit_reml", True), ("fit_reml", False)]
)
def test_a_level_keeps_its_rate_up_to_where_its_responses_stop(empty, near, method, discrete):
    """B's predictions at its last (or first) ages with a response, and past them, are B's rate."""
    X, y, out = poisson_book(n=20_000, empty=empty)
    model = fitted(declared(discrete=discrete), X, y, method)
    assert left_out(model) == out.sum()
    np.testing.assert_allclose(level_rates(model, near), rate(near, "B"), rtol=0.15)
    np.testing.assert_allclose(level_rates(model, near, "A"), rate(near, "A"), rtol=0.1)
    # Held, B keeps its ratio to A at the last age with a response.
    held = [near[-1] if empty[0] > 18 else near[0], *empty]
    ratio = level_rates(model, held) / level_rates(model, held, "A")
    np.testing.assert_allclose(ratio, ratio[0], rtol=1e-9)


def test_a_level_with_every_response_1_past_a_value_keeps_its_rate_well_before_it():
    """On binary data, rows in a one-outcome tail must remain in the fit so the level's curve follows them instead of flattening to the preceding rate."""
    X, mean, out = book(n=20_000)
    y = np.where(out, 1.0, np.random.default_rng(3).uniform(size=len(X)) < 0.4)
    model = fitted(declared(family="binomial", discrete=True), X, y)
    np.testing.assert_allclose(level_rates(model, [20, 30, 40]), 0.4, rtol=0.15)
    assert left_out(model) == 0 and level_rates(model, [65, 90]).min() > 0.95


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_range_up_to_a_stretch_end_is_left_out_inside_the_stretch_alone(discrete):
    """B has no response at 60 to 69 of ``below(70)``, and responses from 70 on."""
    X, y, out = poisson_book(n=20_000, empty=(60, 69))
    age, area = sg.s("DrivAge", n_knots=10), sg.cat("Area", base="A")
    terms = [age, area, sg.interaction(age.below(70), area)]
    model = fitted(SuperGLM(family="poisson", terms=terms, discrete=discrete), X, y)
    assert left_out(model) == out.sum()
    ages = [30.0, 50.0, 58.0, 59.0, 62.0, 80.0]
    ratio = level_rates(model, ages) / level_rates(model, ages, "A")
    np.testing.assert_allclose(ratio, 1.1, rtol=0.1)


def family_book(name):
    X, mean, out = book(n=3000)
    rng = np.random.default_rng(7)
    weights, offset = rng.choice([0.25, 1.0, 2.0], len(X)), np.log(rng.uniform(0.3, 1.0, len(X)))
    mean = mean * np.exp(offset)
    if name == "poisson":
        return X, rng.poisson(mean).astype(float), out, dict(sample_weight=weights, offset=offset)
    if name == "nb2":
        y = rng.negative_binomial(2.0, 2.0 / (2.0 + mean)).astype(float)
        return X, y, out, dict(offset=offset)
    k = rng.poisson(mean)
    y = np.array([rng.gamma(2.0, 1.0, j).sum() for j in k])
    return X, y, out, dict(sample_weight=weights, offset=offset)


FAMILIES = {
    "poisson": "poisson",
    "nb2": families.nb2(theta="auto"),
    "tweedie": families.tweedie(p=1.5),
}


@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
@pytest.mark.parametrize("name", FAMILIES)
def test_the_fit_is_the_one_on_the_frame_without_the_rows(name, discrete):
    """Left out after the build, the rows move no knot, so a fit without them is the same model."""
    X, y, out, data = family_book(name)
    y = np.where(out, 0.0, y)
    model = declared(family=FAMILIES[name], discrete=discrete, n_bins=5000)
    model = fitted(model, X, y, **data)
    other = without_the_rows(model, X, y, out, **data)
    kept = {"offset": data["offset"][~out]} if "offset" in data else {}
    np.testing.assert_allclose(
        model.predict(X[~out], **kept), other.predict(X[~out], **kept), rtol=1e-6
    )
    found, expected = model.summary().to_dict(), other.summary().to_dict()
    for block, field in [
        ("information_criteria", "aic"),
        ("deviance", "deviance"),
        ("fit", "phi"),
        ("fit", "effective_df"),
    ]:
        assert found[block][field] == pytest.approx(expected[block][field], rel=1e-6), field


@pytest.mark.parametrize("retain_fit_state", [True, False])
def test_a_power_search_reads_the_other_rows(retain_fit_state):
    """Both the fit at each power and the likelihood that ranks the powers."""
    X, y, out, data = family_book("tweedie")
    y, data = np.where(out, 0.0, y), {"offset": data["offset"]}
    model = declared(family=families.tweedie(p=1.5), retain_fit_state=retain_fit_state)
    other = without_the_rows(
        fitted(declared(family=families.tweedie(p=1.5)), X, y, **data), X, y, out, **data
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        found = model.estimate_p(X, y, **data, fit_mode="reml")
        kept = X[~out].reset_index(drop=True)
        expected = other.estimate_p(kept, y[~out], offset=data["offset"][~out], fit_mode="reml")
    assert found.p_hat == pytest.approx(expected.p_hat, abs=1e-3)
    assert found.phi_hat == pytest.approx(expected.phi_hat, rel=1e-3)


def thin_level(n_empty):
    """B has 100 rows at 20 to 59, a response on 20 of them, and ``n_empty`` rows past them."""
    age_b = np.linspace(20, 59, 100).round()
    y_b = np.zeros(100)
    y_b[np.linspace(0, 99, 20).round().astype(int)] = 1.0
    X, _, _ = book(n=2000)
    X = X[X["Area"] != "B"]
    past = np.linspace(60, 90, n_empty).round()
    frame = pd.DataFrame({"DrivAge": np.r_[age_b, past], "Area": "B"})
    y = np.random.default_rng(1).poisson(0.5, len(X)).astype(float)
    return pd.concat([X, frame], ignore_index=True), np.r_[y, y_b, np.zeros(n_empty)]


@pytest.mark.parametrize("exposure", ["rows", "weight", "offset"])
def test_a_range_is_left_out_where_chance_leaves_it_empty_less_than_once_in_1000(exposure):
    """The level's 20 responses all miss a share ``s`` of its exposure with probability
    ``(1 - s)^20``: 1 in 1,000 at a share of 29.2%. A range chance explains corrects the rate of
    the rows before it, which were cut where the last response fell."""
    for n_empty in (41, 43) if exposure == "rows" else (82, 86):
        X, y = thin_level(n_empty)
        half = np.where(np.arange(len(X)) >= len(X) - n_empty, 0.5, 1.0)
        data = {"rows": {}, "weight": {"sample_weight": half}, "offset": {"offset": np.log(half)}}
        model = fitted(declared(), X, y, "fit", **data[exposure])
        assert model._interaction_specs[PAIR]._level_clip["B"][1] == 59.0
        assert left_out(model) == (n_empty if n_empty in (43, 86) else 0)


def test_the_chance_of_an_empty_range_counts_each_row_by_its_frequency_weight():
    """Held-range exclusion counts responding rows by frequency weight, matching expanded copies."""
    X, y = thin_level(25)
    copies = np.repeat(np.arange(len(y)), 3)

    def read(X, y, **data):
        model = fitted(declared(weight_semantics="frequency", tol=1e-10), X, y, "fit", **data)
        return left_out(model), level_rates(model, [37.0, 59.0, 80.0])

    out, rates = read(X, y, sample_weight=np.full(len(y), 3.0))
    written = read(X.iloc[copies].reset_index(drop=True), y[copies])
    assert (out, written[0]) == (25, 75)
    np.testing.assert_allclose(rates, written[1], rtol=1e-9)


@pytest.mark.pins_behaviour
def test_a_gap_between_responses_stays_in():
    """Pins that a range with responses on both sides loses no row."""
    X, y, _ = poisson_book(empty=(35, 80))
    model = fitted(declared(), X, y)
    ranges = model._interaction_specs[PAIR]._separated_curves[0].ranges
    assert any(r.interpolated for r in ranges)
    assert left_out(model) == 0


def test_a_level_whose_every_row_is_left_out_keeps_its_place():
    """A level of another factor, seen on B's empty rows alone, has no estimate: 1.0, no error."""
    X, y, out = poisson_book()
    other = np.where(out & (np.arange(len(X)) % 2 == 0), "only there", "base")
    X = X.assign(Other=other)
    model = fitted(declared(extra={"Other": sg.Categorical(base="base")}), X, y)
    assert left_out(model) == out.sum()
    table = model.relativities(with_se=True)["Other"].set_index("level")
    assert table.loc["only there", "relativity"] == 1.0
    (row,) = [r for r in model.summary()._coef_rows if r.name == "Other[only there]"]
    assert (row.se is None or np.isnan(row.se)) and not row.separated


def test_the_warning_and_the_summary_say_which_rows():
    X, y, out = poisson_book()
    with pytest.warns(SeparationWarning) as caught:
        model = declared().fit(X, y)
    (message,) = [str(w.message) for w in caught]
    held = "held at its value at DrivAge 59, its rows left out of the fit"
    line = next(row for row in message.splitlines() if "level 'B'" in row)
    assert line.endswith(held)
    note = (
        f"DrivAge:Area[B]: DrivAge 60 to 90 ({out.sum()} rows, total weight {out.sum()}, "
        f"every response 0): {held}."
    )
    assert note in " ".join(str(model.summary()).split())
    assert note in build_summary_export_payload(model).notes


@pytest.mark.pins_behaviour
def test_a_model_saved_by_0_45_left_no_row_out():
    """Pins that a model saved before rows were left out loads and says none was."""
    path = Path(__file__).parent / "fixtures" / "saved_v0_45_0" / "held_level.pkl.xz"
    with lzma.open(path, "rb") as handle:
        model = pickle.load(handle)["model"]
    assert "left out" not in str(model.summary())


@pytest.mark.pins_behaviour
def test_dropping_a_term_is_compared_on_the_fitted_rows():
    """Pins that drop1() compares reduced fits on the model's fitted rows (excluding statistic and p_value for curves, which come from summary() evaluated over the supplied rows)."""
    X, y, out = poisson_book()
    model = fitted(declared(), X, y)
    other = without_the_rows(model, X, y, out)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        found, expected = (
            fit.term_drop_diagnostics(*rows).set_index("feature").sort_index()
            for fit, rows in ((model, (X, y)), (other, (X[~out], y[~out])))
        )
    assert found["delta_aic"].notna().all()
    tested = ["statistic", "p_value"]
    pd.testing.assert_frame_equal(
        found.drop(columns=tested), expected.drop(columns=tested), rtol=1e-6
    )


def test_a_fit_that_released_its_rows_is_fitted_again_to_drop_a_term():
    """Pin that ``drop1()`` refits a released separation fit rather than treating it as weighted.

    Without refitting the full model, ``drop1()`` lacks the zero-weight mask for separated rows
    and cannot match the retained fit's table.
    """
    X, y, _ = poisson_book()
    lean, full = (fitted(declared(retain_fit_state=keep), X, y) for keep in (False, True))
    pd.testing.assert_frame_equal(lean.drop1(X, y), full.drop1(X, y), rtol=1e-3)


@pytest.mark.pins_behaviour
def test_a_repair_after_the_fit_takes_the_weights_it_was_given():
    """Pins that a repair reads the fit's own weights as the same, whichever rows it left out."""
    X, y, _ = poisson_book()
    weight = np.ones(len(X))
    age = sg.Spline(n_knots=10, constraint=sg.Constraint.postfit.decreasing)
    repaired = []
    for given in (None, weight):
        model = fitted(declared(age), X, y, sample_weight=weight)
        repaired.append(model.apply_shape_postfit(X, sample_weight=given).predict(X))
    np.testing.assert_allclose(*repaired)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("family", ["poisson", "tweedie"])
def test_a_fit_that_left_rows_out_is_read_again_on_every_row(family):
    """Pins that the editor and the screen read the weights given: a Tweedie's cannot be 0."""
    from superglm.editor import edit

    X, y, out, _ = family_book(family)
    X, y = X.assign(Veh=np.linspace(0, 10, len(X))), np.where(out, 0.0, y)
    extra = {"Veh": sg.Spline(n_knots=5)}
    model = fitted(declared(family=FAMILIES[family], extra=extra), X, y)
    session = edit(model)
    session.select_indices("Area", [1])
    session.shift("Area", 0.01)
    edited = session.to_model()
    np.testing.assert_allclose(edited.predict(X[out]), model.predict(X[out]) * np.exp(0.01))
    assert len(model.screen_interactions(X, y, candidates=[("DrivAge", "Veh")])) == 1


@pytest.mark.pins_behaviour
def test_metrics_on_the_training_rows_are_the_fits():
    """Pins that the summary and the metrics of a fit agree, and that other rows are all read."""
    X, y, _ = poisson_book()
    model = fitted(declared(), X, y)
    metrics, rows = model.metrics(X, y), {row.name: row for row in model.summary()._coef_rows}
    errors = [rows[f"Area[{level}]"].se for level in ("B", "C")]
    np.testing.assert_allclose(metrics.coefficient_se_raw["Area"], errors, rtol=1e-8)
    assert metrics.deviance == pytest.approx(model.result.deviance, rel=1e-8)
    # The same responses on other rows are not the training rows, so every one counts.
    other = X.assign(DrivAge=X["DrivAge"].to_numpy()[::-1])
    mean = model.predict(other)
    everywhere = 2.0 * np.sum(special.xlogy(y, y / mean) - (y - mean))
    assert model.metrics(other, y).deviance == pytest.approx(everywhere, rel=1e-8)


@pytest.mark.parametrize("name", ["poisson", "tweedie"])
def test_the_checks_read_the_fitted_rows(name):
    """A row the fit left out has no residual."""
    X, y, out, data = family_book(name)
    y, data = np.where(out, 0.0, y), {"offset": data["offset"]}
    model = fitted(declared(family=FAMILIES[name]), X, y, **data)
    rows = sg.glm_residual_rows(model, X, y, **data)
    np.testing.assert_array_equal(rows.index, np.flatnonzero(~out))
    draws = sg.glm_null_replicates(model, X, rows, n_draws=2)
    assert draws.quantile.shape == (2, np.sum(~out))


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "discrete"])
def test_a_cap_holds_on_the_printed_curve(discrete):
    """Pins that a cap and the curve it is on are measured from the average of the same rows."""
    X, y, _ = poisson_book()
    age = sg.Spline(n_knots=8, constraint=sg.Constraint.fit.cap(0.9, 1.1))
    model = fitted(declared(age, discrete=discrete), X, y)
    printed = model.relativities()["DrivAge"]["relativity"]
    assert printed.min() >= 0.9 - 1e-9 and printed.max() <= 1.1 + 1e-9
