"""What a user reads about a categorical level, or crossed cell, with exposure and no claims.

Such a level is separated: its effect has no finite maximum-likelihood estimate, and every
engine (R ``glm``, mgcv, statsmodels, glum) fits it and stops somewhere on the way to minus
infinity with ``converged`` true.  The fit keeps the level and its price; these tests pin
the disclosure around it, one acceptance row each:

1. one ``SeparationWarning`` after the fit, in plain words, priced by the fit it describes,
   and no second notice of the same level from REML or the runtime backstop;
2. coefficient labels name levels and cells, not column positions;
3. ``summary()``, ``term_inference()``, ``relativities()`` and the workbook summary keep the
   estimate, flag it and leave its Wald standard error, z, p and interval blank;
4. ``centering="mean"`` centres on the levels that are not separated;
6. the rating-table block carries a note naming the level;
7. ``predict`` warns once per call, for levels and cells;
8. a level a fit-time cap bounds is not separated;
9. ``Categorical(grouping=dict)`` is refused by name, and the warning's grouping call works.

Each test fails at master 05004eb95.  Assertions read labels, flags, blanks and the warning's
count and fields; the one number checked against an independent reference is the response
the level's rows would expect at the base rate, which ``predict`` gives at the base level.
"""

from __future__ import annotations

import re
import warnings
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binomtest

from superglm import (
    Categorical,
    Constraint,
    GroupLasso,
    Numeric,
    OrderedCategorical,
    PoissonLS,
    Polynomial,
    RandomEffect,
    SuperGLM,
    SuperLSS,
    collapse_levels,
)
from superglm import Spline as SplineTerm
from superglm.diagnostics.separation import (
    SeparationError,
    SeparationWarning,
    format_runtime_message,
)
from superglm.model.estimability_ops import NonEstimablePredictionWarning
from superglm.reml.identified import WeakIdentificationWarning, coefficient_labels


def _book(n=8000, seed=0, levels=tuple("ABCDE")):
    """Poisson claims on exposure; the last level (about 40 rows, 2 expected claims) has none."""
    rng = np.random.default_rng(seed)
    lev = rng.choice(list(levels), n, p=[0.4, 0.3, 0.2, 0.095, 0.005])
    x = rng.uniform(0.0, 1.0, n)
    exposure = rng.uniform(0.2, 1.0, n)
    mu = exposure * 0.08 * np.exp(0.5 * x) * np.where(lev == levels[1], 1.3, 1.0)
    y = rng.poisson(mu).astype(float)
    y[lev == levels[-1]] = 0.0
    return pd.DataFrame({"lev": lev, "x": x}), y, exposure


def _model(**options) -> SuperGLM:
    lev = options.pop("lev", Categorical())
    return SuperGLM(
        family="poisson",
        features={"lev": lev, "x": SplineTerm(n_knots=6)},
        **{"selection_penalty": 0.0, **options},
    )


def _fit(model, X, y, exposure, method="fit"):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(model, method)(X, y, offset=np.log(exposure))
    return caught


def _of(caught, category):
    return [str(w.message) for w in caught if issubclass(w.category, category)]


@pytest.fixture(scope="module")
def fitted():
    X, y, exposure = _book()
    models = {}
    for method in ("fit", "fit_reml"):
        model = _model()
        models[method] = (model, _fit(model, X, y, exposure, method))
    return X, y, exposure, models


# ── row 1: one warning after the fit, priced by it ────────────────────────


@pytest.mark.parametrize("method", ["fit", "fit_reml", "discrete"])
def test_a_fit_warns_once_after_it_with_the_level_priced(fitted, method):
    """One ``SeparationWarning``, stating rows, exposure, the base-rate expectation and price.

    The expected response is checked against ``predict`` at the base level on the level's
    own rows, the definition the warning states.  On master the warning was the build's
    ("IRLS will drift"), with no exposure or price, and ``fit_reml`` added a
    ``WeakIdentificationWarning`` for ``lev[3]``.
    """
    X, y, exposure, models = fitted
    if method == "discrete":
        model = _model(discrete=True)
        caught = _fit(model, X, y, exposure, "fit_reml")
    else:
        model, caught = models[method]
    separation = _of(caught, SeparationWarning)
    assert len(separation) == 1
    assert not _of(caught, WeakIdentificationWarning)
    message = separation[0]
    assert model.result.converged

    rows = (X["lev"] == "E").to_numpy()
    at_base = model.predict(X[rows].assign(lev="A"), offset=np.log(exposure[rows]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        fitted = model.predict(X[rows], offset=np.log(exposure[rows]))
    line = next(text for text in message.splitlines() if "'lev' level 'E'" in text)
    assert f"{rows.sum()} rows" in line
    assert f"exposure {exposure[rows].sum():.4g}" in line
    assert "every response 0" in line
    assert f"{at_base.sum():.3g} expected in total at the rate of base level 'A'" in line
    assert f"fitted {fitted.sum():.3g} in total" in line
    assert "where the fit stopped, not an estimate" in message
    assert "IRLS" not in message


def test_a_refusal_states_the_level_before_any_fit():
    """``separation="error"`` refuses at build with the plain text and no fitted numbers."""
    X, y, exposure = _book()
    model = _model(separation="error")
    with pytest.raises(SeparationError) as refused:
        model.fit(X, y, offset=np.log(exposure))
    message = str(refused.value)
    assert "'lev' level 'E'" in message and "every response 0" in message
    assert "in total" not in message
    assert model._result is None


def _caught(fit):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit()
    return [w for w in caught if issubclass(w.category, SeparationWarning)]


def _two_levels(y_b, **options):
    """100 rows at A, a response 1 on every fifth, and 100 at B responding ``y_b``."""
    X = pd.DataFrame({"a": np.repeat(["A", "B"], 100)})
    y = np.r_[(np.arange(100) % 5 == 0).astype(float), np.full(100, float(y_b))]
    model = SuperGLM(
        family="poisson", features={"a": Categorical(base="A")}, selection_penalty=0.0, **options
    )
    return model, X, y


@pytest.mark.pins_behaviour
def test_a_refit_whose_warning_is_raised_keeps_the_previous_fit():
    """Under warnings as errors, the warning is raised before the refit is installed.

    Control: pins master's behaviour, whose build raised the warning before any fit.
    At 20f77dd6f it was raised after the install: B's price moved from 0.2 to 8e-8.
    """
    model, X, y = _two_levels(1.0)
    model.fit(X, y)
    revision, price = model._fit_revision, model.predict(X.tail(1))[0]
    with warnings.catch_warnings():
        warnings.simplefilter("error", SeparationWarning)
        with pytest.raises(SeparationWarning):
            model.fit(X, np.where(X["a"] == "B", 0.0, y))
    assert model._fit_revision == revision
    assert model.predict(X.tail(1))[0] == price


def test_the_warning_names_the_callers_line():
    """Both the published fit's warning and ``drop1``'s, which publishes none, land here.

    At 20f77dd6f both were located at ``contextlib.py``.
    """
    model, X, y = _two_levels(0.0)
    (published,) = _caught(lambda: model.fit(X, y))
    assert published.filename == __file__
    X = X.assign(x=np.linspace(0.0, 1.0, 200))
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="A"), "x": Numeric()},
        selection_penalty=0.0,
    )
    _caught(lambda: model.fit(X, y))
    (compared,) = _caught(lambda: model.drop1(X, y))
    assert compared.filename == __file__ and "'a' level 'B'" in str(compared.message)


def _cells(cells, **options):
    """A Poisson ``a x b`` book, 100 rows per cell; ``cells`` lists (a, b, rows with a 1)."""
    data = [(a, b, float(i < events)) for a, b, events in cells for i in range(100)]
    frame = pd.DataFrame(data, columns=["a", "b", "y"])
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="A"), "b": Categorical(base="P")},
        interactions=[("a", "b")],
        selection_penalty=0.0,
        **options,
    )
    caught = _caught(lambda: model.fit(frame[["a", "b"]], frame["y"].to_numpy()))
    return model, frame[["a", "b"]], caught


def _line(caught, name):
    (warning,) = caught
    return next(text for text in str(warning.message).splitlines() if name in text)


def test_the_base_rate_moves_the_level_in_every_term_it_enters():
    """C beside ``a:b``: 4 expected at A, what ``predict`` gives C's rows set to A.

    Codex's case. At 20f77dd6f the walked main effect alone was taken off, leaving C's
    interaction cells in: the warning read 2.
    """
    model, X, caught = _cells(
        [("A", "P", 1), ("A", "Q", 3), ("B", "P", 2), ("B", "Q", 2), ("C", "P", 0), ("C", "Q", 0)]
    )
    rows = (X["a"] == "C").to_numpy()
    at_base = model.predict(X[rows].assign(a="A")).sum()
    assert at_base == pytest.approx(4.0, rel=1e-9)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        fitted = model.predict(X[rows]).sum()
    line = _line(caught, "'a' level 'C'")
    assert f"{at_base:.3g} expected in total at the rate of base level 'A'" in line
    assert f"fitted {fitted:.3g} in total" in line


def test_the_base_rate_beside_a_walk_past_float64():
    """Binomial/log ``fit_reml`` walks c to -5.5e27: 24.0 expected at a, as ``predict`` says.

    At 20f77dd6f the predictor less the walk cancelled the other terms: 200.
    """
    rng = np.random.default_rng(15)
    c = np.repeat(["a", "b", "c"], 200)
    group = np.tile(np.repeat([f"g{i}" for i in range(10)], 20), 3)
    y = (rng.uniform(size=600) < np.repeat([0.2, 0.3, 0.35], 200)).astype(float)
    y[c == "c"] = 0.0
    X = pd.DataFrame({"c": c, "g": group})
    model = SuperGLM(
        family="binomial",
        link="log",
        features={"c": Categorical(base="a"), "g": RandomEffect()},
        selection_penalty=0.0,
    )
    caught = _caught(lambda: model.fit_reml(X, y))
    at_base = model.predict(X[c == "c"].assign(c="a")).sum()
    assert 20.0 < at_base < 30.0
    line = _line(caught, "'c' level 'c'")
    assert f"{at_base:.3g} expected in total at the rate of base level 'a'" in line


@pytest.mark.parametrize("link", ["probit", "cauchit"])
def test_every_link_states_finite_totals(link):
    """All-1 B against P(A) = 0.5: 50 expected at A, about 100 fitted, no overflow.

    At 20f77dd6f the relativity ``exp`` of the walked slope read 151 (probit), and the
    cauchit fit raised ``FloatingPointError`` under ``np.errstate(over="raise")``.
    """
    X = pd.DataFrame({"a": np.repeat(["A", "B"], 100)})
    y = np.r_[np.tile([0.0, 1.0], 50), np.ones(100)]
    model = SuperGLM(
        family="binomial", link=link, features={"a": Categorical(base="A")}, selection_penalty=0.0
    )
    with np.errstate(over="raise"):
        caught = _caught(lambda: model.fit(X, y))
    line = _line(caught, "'a' level 'B'")
    assert "every response 1; 50 expected in total at the rate of base level 'A'" in line
    assert "fitted 100 in total" in line


def test_no_base_rate_for_an_empty_base_cell():
    """A x P holds no rows, so the fit does not determine its rate: no figure is stated.

    At 20f77dd6f the warning read 160 expected at A x P, and an equivalent fit with the
    same training predictions gives 320.
    """
    X = pd.DataFrame({"a": np.repeat(["A", "B", "B"], 40), "b": np.repeat(["Q", "P", "Q"], 40)})
    y = np.repeat([4.0, 2.0, 0.0], 40)
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="A"), "b": Categorical(base="P")},
        interactions=[("a", "b")],
        selection_penalty=0.0,
    )
    line = _line(_caught(lambda: model.fit(X, y)), "'a:b' cell 'B' x 'Q'")
    assert "expected" not in line and "fitted" in line


_WEIGHTED = "100 rows, weight 1000, {}every response 0; weighted by sample_weight, 200 expected"


@pytest.mark.parametrize("semantics", ["prior", "frequency"])
@pytest.mark.parametrize("offset", [True, False])
def test_totals_are_weighted_whatever_the_weights_say(semantics, offset):
    """Weight 10 on every row, two years each: one convention for every weight kind.

    Expected and fitted totals sum weight times mean and say so; exposure sums each
    row's ``exp(offset)`` once, beside the weight total.  At 46bcd5990 prior weights
    counted each row once (20 expected) and frequency weights multiplied the exposure
    (2000).
    """
    model, X, y = _two_levels(0.0, weight_semantics=semantics)
    options = {"sample_weight": np.full(200, 10.0)}
    if offset:
        options["offset"] = np.full(200, np.log(2.0))
    line = _line(_caught(lambda: model.fit(X, y, **options)), "'a' level 'B'")
    assert _WEIGHTED.format("exposure 200, " if offset else "") in line


_YEARS = np.repeat([0.5, 0.25], 100)
_CLAIMS = np.r_[np.tile([1.0, 0.0, 0.0, 0.0, 0.0], 20), np.zeros(100)]


@pytest.mark.parametrize(
    "options",
    [{"offset": np.log(_YEARS)}, {"sample_weight": _YEARS}],
    ids=["counts_on_an_offset", "rates_weighted_by_exposure"],
)
def test_a_rate_weighted_by_exposure_expects_its_claims(options):
    """20 claims in 50 years at A: B's 25 years expect 10, fitted as counts or as rates.

    The rate fit, claims per year weighted by years, is the common insurance set-up.  At
    46bcd5990 it counted each row once and stated 40, a sum of rates.
    """
    X = pd.DataFrame({"a": np.repeat(["A", "B"], 100)})
    y = _CLAIMS / _YEARS if "sample_weight" in options else _CLAIMS
    model = SuperGLM(family="poisson", features={"a": Categorical(base="A")}, selection_penalty=0.0)
    line = _line(_caught(lambda: model.fit(X, y, **options)), "'a' level 'B'")
    assert "10 expected in total at the rate of base level 'A'" in line


@pytest.mark.parametrize("crossed", [False, True], ids=["plain", "crossed"])
def test_tuple_valued_levels_are_priced_at_the_base(crossed):
    """Composite keys as levels: the claim-free key is priced at the base key's rate.

    At 46bcd5990 setting the rows to the base spread the tuple across them, and ``fit``
    raised ``ValueError``; master fitted the same rows.
    """
    keys = pd.Series([("north", "01")] * 100 + [("south", "02")] * 100, dtype=object)
    X = pd.DataFrame({"c": keys, "b": np.tile(["P", "Q"], 100)})
    y = _CLAIMS.copy()
    model = SuperGLM(
        family="poisson",
        features={"c": Categorical(base="first"), "b": Categorical(base="P")},
        interactions=[("c", "b")] if crossed else [],
        selection_penalty=0.0,
    )
    caught = _caught(lambda: model.fit(X, y))
    moved = X[100:].assign(c=pd.Series([("north", "01")] * 100, index=X.index[100:], dtype=object))
    at_base = model.predict(moved).sum()
    line = next(
        text for text in str(caught[0].message).splitlines() if "'c' level ('south', '02')" in text
    )
    assert f"{at_base:.3g} expected in total at the rate of base level ('north', '01')" in line


def test_two_columns_that_name_the_same_rows_expect_the_same_total():
    """When two separated terms select the same all-zero rows, moving only one term to its base
    would leave the other term's separated coefficient in place and understate the base-rate
    expected total."""
    X = pd.DataFrame({"c": np.repeat(["a", "z"], 100), "b": np.tile(["P", "Q"], 100)})
    X["flag"] = np.where(X["c"] == "z", "special", "rest")
    terms = {"c": Categorical(base="a"), "flag": Categorical(base="rest"), "b": Categorical()}
    model = SuperGLM(family="poisson", features=terms, selection_penalty=0.0)
    caught = _caught(lambda: model.fit(X, _CLAIMS.copy()))
    at_base = model.predict(X[100:].assign(c="a", flag="rest")).sum()
    assert at_base > 1.0
    for label in ("'c' level 'z'", "'flag' level 'special'"):
        assert f"{at_base:.3g} expected in total at the rate of base" in _line(caught, label)


def test_no_base_rate_when_the_base_reaches_an_empty_cell():
    """C holds rows only at C x Q, and A x Q is empty: C's rows at A have no rate to read.

    Every occupied cell's rate is fitted exactly, yet at 46bcd5990 the figure read 40
    with b's base at P and 96 with it at Q: the parameterisation's, not the data's.
    """
    cells = [("A", "P", 20), ("A", "R", 60), ("B", "P", 40), ("B", "Q", 80), ("B", "R", 50)]
    _, _, caught = _cells([*cells, ("C", "Q", 0)])
    line = _line(caught, "'a' level 'C'")
    assert "expected" not in line and "fitted" in line


def test_the_warning_states_a_plain_levels_fitted_factor(fitted):
    """A log-link level no crossed term involves: its factor, as ``term_inference`` reads it.

    A level a crossed term also prices, and a cell, state the total only.  At 46bcd5990
    no line stated a factor.
    """
    _, _, _, models = fitted
    model, caught = models["fit"]
    separated = [w for w in caught if issubclass(w.category, SeparationWarning)]
    factor = model.term_inference("lev").relativity[-1]
    assert _line(separated, "'lev' level 'E'").endswith(f"; fitted factor {factor:.3g}")
    _, _, crossed = _cells(
        [("A", "P", 1), ("A", "Q", 3), ("B", "P", 2), ("B", "Q", 2), ("C", "P", 0), ("C", "Q", 0)]
    )
    assert "factor" not in str(crossed[0].message)


def test_a_total_past_float64_is_stated_and_the_fit_returns():
    """Offsets of 715 put B's exposure past float64: the line says so, and the fit returns.

    At 46bcd5990 the line read ``exposure inf`` and, under ``np.errstate(over="raise")``,
    forming it aborted the fit.
    """
    X = pd.DataFrame({"a": np.repeat(["A", "B"], 100)})
    y = np.r_[np.ones(20), np.zeros(180)]
    options = {
        "offset": np.r_[np.zeros(100), np.full(100, 715.0)],
        "sample_weight": np.r_[np.ones(100), np.full(100, 1e-300)],
    }
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="A")},
        selection_penalty=0.0,
        weight_semantics="frequency",
    )
    with np.errstate(over="raise"):
        caught = _caught(lambda: model.fit(X, y, **options))
    assert "exposure beyond float64" in _line(caught, "'a' level 'B'")


def test_every_separated_level_is_listed():
    """16 claim-free levels, 16 lines: each names a price that is not an estimate.

    At 20f77dd6f the warning named 15 and said "... and 1 more".
    """
    X = pd.DataFrame({"a": np.repeat(["base", *[f"z{i:02d}" for i in range(16)]], 20)})
    y = np.where(X["a"] == "base", np.tile([1.0, 0.0, 0.0, 0.0, 0.0], 68), 0.0)
    model = SuperGLM(
        family="poisson", features={"a": Categorical(base="base")}, selection_penalty=0.0
    )
    (warning,) = _caught(lambda: model.fit(X, y))
    assert len(re.findall(r"^  'a' level 'z\d\d'", str(warning.message), re.M)) == 16
    assert "more in" not in str(warning.message)


def test_a_crossed_cells_remedy_names_the_cap_that_reaches_it():
    """A cap on a parent alone does not bound a crossed cell, so the separation warning must recommend ``Constraint.fit.cap(...).with_interactions`` and no plain cap.

    At 20f77dd6f it said "bound it with Constraint.fit.cap", and capping both parents left the
    cell separated.
    """
    _, _, caught = _cells([("A", "P", 20), ("A", "Q", 20), ("B", "P", 20), ("B", "Q", 0)])
    (warning,) = caught
    caps = re.findall(r"Constraint\.fit\.cap[^ ]*", str(warning.message))
    assert caps == ["Constraint.fit.cap(...).with_interactions."]


def _forced_runtime_finding(monkeypatch, carried_by):
    """Every solve reports a runtime finding whose walk ``carried_by`` carries farthest.

    The backstop's terminal signature depends on the trajectory, so a test forces it.
    """
    import superglm.diagnostics.separation as separation
    from superglm.diagnostics.separation import RuntimeFinding

    monkeypatch.setattr(
        separation,
        "runtime_finding",
        lambda *args, **kwargs: RuntimeFinding(
            format_runtime_message(1e13, 3, list(carried_by), True), tuple(carried_by)
        ),
    )
    X, y, exposure = _book()
    return _of(_fit(_model(), X, y, exposure), SeparationWarning)


def test_the_runtime_backstop_does_not_restate_a_disclosed_level(monkeypatch):
    """A runtime finding carried by ``lev``, whose level E the scan recorded, is that walk.

    It is not warned a second time; master warned it beside the build's warning.
    """
    found = _forced_runtime_finding(monkeypatch, ["lev"])
    assert len(found) == 1 and "signature of separation" not in found[0]


@pytest.mark.pins_behaviour
def test_the_runtime_backstop_still_warns_a_walk_another_term_carries(monkeypatch):
    """Control: a runtime finding carried by the spline is not the level's, and is warned.

    Pins master's behaviour for a finding the scan's record does not explain: the
    separated level's disclosure and the backstop's statement, two warnings.
    """
    found = _forced_runtime_finding(monkeypatch, ["x"])
    assert len(found) == 2 and any("signature of separation" in text for text in found)


@pytest.mark.pins_behaviour
def test_the_runtime_backstop_warns_a_walk_it_shares_with_another_term(monkeypatch):
    """A finding naming ``lev`` and then the spline: the spline's part is not the level's.

    It is warned beside the level's disclosure.  Control: pins master's behaviour, which
    warned every finding.  At 20f77dd6f only the first group named was read, so the
    finding was dropped.
    """
    found = _forced_runtime_finding(monkeypatch, ["lev", "x"])
    assert len(found) == 2 and any("signature of separation" in text for text in found)


def test_fit_path_does_not_restate_a_disclosed_level(monkeypatch):
    """Every path point's backstop names only ``a``, whose level B is recorded: one warning.

    At 46bcd5990 the path's statement restated it beside the level's: two warnings.
    """
    import superglm.diagnostics.separation as separation
    from superglm.diagnostics.separation import RuntimeFinding

    message = format_runtime_message(1e13, 3, ["a"], True)
    monkeypatch.setattr(
        separation, "runtime_finding", lambda *args, **kwargs: RuntimeFinding(message, ("a",))
    )
    _, X, y = _capped_path_model("warn")
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="A"), "x": Numeric()},
        penalty=GroupLasso(lambda1=0.1, features=["x"]),
    )
    (warning,) = _caught(lambda: model.fit_path(X, y, lambda_seq=[0.1, 0.01]))
    assert "'a' level 'B'" in str(warning.message)


def test_ignore_says_nothing_about_a_separated_level():
    """``separation="ignore"`` silences REML's weak-identification line for the level too."""
    X, y, exposure = _book()
    model = _model(separation="ignore")
    caught = _fit(model, X, y, exposure, "fit_reml")
    assert not _of(caught, SeparationWarning)
    assert not [text for text in _of(caught, WeakIdentificationWarning) if "lev" in text]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(X[X["lev"] == "E"].head(3))
    assert not _of(caught, SeparationWarning)


# ── row 2: labels name levels and cells ──────────────────────────────────


def test_weak_identification_names_the_level_not_its_column():
    """Integer levels 0..4 with level 4 separated: REML's record names ``lev[4]``.

    Master labelled the column's position, ``lev[3]``, which names the healthy level 3.
    """
    X, y, exposure = _book(levels=(0, 1, 2, 3, 4))
    model = _model(lev=Categorical(base=0))
    _fit(model, X, y, exposure, "fit_reml")
    assert model._reml_profile["reml_weakly_identified_labels"] == ("lev[4]",)


def test_every_coefficient_label_names_its_level():
    """Integer levels 0..3: the unresolved-rows warning and ``diagnostics()`` name levels.

    At 20f77dd6f both labelled column positions, naming the healthy level 1 among
    ``A[2], B[2], B[1], A[1]``.
    """
    heavy = [(u, v) for u in (0, 1) for v in (0, 1)] + [(u, v) for u in (2, 3) for v in (2, 3)]
    rows = [(u, v, r, 1e8, 1.3) for u, v in heavy for r in (0.0, 1.0)]
    rows += [(u, v, r, 1e-8, -20.0) for u, v in [(1, 2), (1, 3)] for r in (0.0, 1.0)]
    frame = pd.DataFrame(rows, columns=["A", "B", "y", "w", "off"])
    model = SuperGLM(
        family="binomial",
        link="log",
        selection_penalty=0.0,
        direct_solve="gram",
        features={"A": Categorical(base=0), "B": Categorical(base=0)},
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit(
            frame[["A", "B"]],
            frame["y"].to_numpy(),
            sample_weight=frame["w"].to_numpy(),
            offset=frame["off"].to_numpy(),
        )
    named = {"A[2]", "A[3]", "B[2]", "B[3]"}
    (record,) = model.diagnostics()["_model"]["unresolved_rows"]
    assert set(record["coefficients"]) == named
    (message,) = [m for m in _of(caught, WeakIdentificationWarning) if "rows" in m.lower()]
    assert all(label in message for label in named) and "A[1]" not in message


def _crossed():
    rng = np.random.default_rng(1)
    n = 6000
    a = rng.choice(list("ABC"), n, p=[0.5, 0.3, 0.2])
    b = rng.choice(list("PQ"), n, p=[0.8, 0.2])
    exposure = rng.uniform(0.2, 1.0, n)
    y = rng.poisson(exposure * 0.1).astype(float)
    y[(a == "C") & (b == "Q")] = 0.0
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="A"), "b": Categorical(base="P")},
        interactions=[("a", "b")],
        selection_penalty=0.0,
    )
    X = pd.DataFrame({"a": a, "b": b})
    caught = _fit(model, X, y, exposure)
    return model, X, caught


def test_a_crossed_cell_is_labelled_by_its_levels():
    model, _, caught = _crossed()
    group = next(g for g in model._groups if g.feature_name == "a:b")
    specs = {**model._specs, **model._interaction_specs}
    column = model._interaction_specs["a:b"]._pairs.index(("C", "Q"))
    assert coefficient_labels(model._groups, [group.start + column], specs) == ("a:b[C×Q]",)
    (message,) = _of(caught, SeparationWarning)
    assert "'a:b' cell 'C' x 'Q'" in message and "base cell 'A' x 'P'" in message


@pytest.mark.parametrize("method", ["fit", "fit_reml", "fit_ncv"])
def test_a_special_level_is_named_as_the_book_names_it(method):
    """A boundary-only ``OrderedCategorical`` special level must be named at fit and ``predict()``, with blank errors in every reader while other levels keep theirs."""
    X, y, exposure = _book(levels=("1", "2", "3", "4", "unknown"))
    lev = OrderedCategorical(order=list("1234"), specials=["unknown"], basis=SplineTerm(k=4))
    (notice,) = _of(_fit(model := _model(lev=lev), X, y, exposure, method), SeparationWarning)
    without = X["lev"].eq("unknown")
    assert f"'lev' level 'unknown': {without.sum()} rows, " in notice
    with pytest.warns(SeparationWarning, match="'lev' levels unknown") as told:
        model.predict(X[without], offset=np.log(exposure[without]))
    assert len(told) == 1
    with pytest.warns(NonEstimablePredictionWarning, match="'lev' 'unknown'"):
        assert np.isnan(model.predict_link(X[without][:1], se_fit=True)[1]).all()
    for options in ({}, {"covariance": model.sandwich_covariance()}):
        for centering in ("native", "mean"):
            frame = model.relativities(with_se=True, centering=centering, **options)["lev"]
            assert frame["se_log_relativity"].isna().tolist() == [False] * 4 + [True]
        row = next(r for r in model.summary(**options)._coef_rows if r.name == "lev[unknown]")
        assert row.separated and row.se is None
    assert np.mean(frame["log_relativity"][:4]) == pytest.approx(0.0, abs=1e-12)


# ── row 3: flagged, Wald statistics blank ─────────────────────────────────


def test_the_summary_blanks_the_wald_test_an_exact_test_contradicts():
    """0 claims in 25 years against 20 in 100: the exact two-rate test gives p = 0.0215.

    Conditional on the 20 claims, the level's share is binomial with p = 25 / 125, so
    ``binomtest(0, 20, 0.2)`` is the exact test (R's ``poisson.test``).  Master's Wald test
    read p = 0.968 beside a standard error in the tens.  The row keeps its estimate, is
    flagged ``SEP`` and shows no standard error, z, p or interval.
    """
    assert binomtest(0, 20, 0.2).pvalue == pytest.approx(0.0215, abs=5e-5)
    lev = np.repeat(["A", "E"], [100, 25])
    y = np.zeros(125)
    y[:20] = 1.0
    model = SuperGLM(family="poisson", features={"lev": Categorical(base="A")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        model.fit(pd.DataFrame({"lev": lev}), y)
    row = next(r for r in model.summary()._coef_rows if r.name == "lev[E]")
    assert (row.se, row.z, row.p, row.ci_low, row.ci_high) == (None,) * 5
    assert row.coef < -5 and row.separated
    line = next(text for text in str(model.summary()).splitlines() if "lev[E]" in text)
    assert "SEP" in line and "0.968" not in line


def test_every_reader_flags_the_level_and_keeps_its_estimate(fitted):
    from superglm.export.summary import build_summary_export_payload

    _, _, _, models = fitted
    model, _ = models["fit_reml"]
    rows = {r.name: r for r in model.summary()._coef_rows}
    assert rows["lev[E]"].p is None and rows["lev[E]"].separated
    assert all(not rows[f"lev[{k}]"].separated and rows[f"lev[{k}]"].se > 0 for k in "BCD")

    ti = model.term_inference("lev")
    assert list(ti.separated) == [False] * 4 + [True]
    assert np.isnan(ti.se_log_relativity[-1]) and np.isnan(ti.ci_upper[-1])
    assert np.all(np.isfinite(ti.ci_upper[:-1])) and ti.relativity[-1] < 1e-3

    table = model.relativities(with_se=True)["lev"]
    assert table["separated"].tolist() == [False] * 4 + [True]
    assert np.isnan(table["se_log_relativity"].iloc[-1])

    payload = build_summary_export_payload(model)
    warning = {row.term: row.warning for row in payload.terms}
    assert warning["lev[E]"] == "Separated" and warning["lev[B]"] == ""
    assert next(t for t in payload.terms if t.term == "lev[E]").std_error is None


def test_a_separated_base_flags_every_contrast_of_its_term():
    X, y, exposure = _book()
    model = _model(lev=Categorical(base="E"))
    _fit(model, X, y, exposure)
    rows = [r for r in model.summary()._coef_rows if r.group == "lev"]
    assert rows and all(r.se is None and r.separated for r in rows)
    assert bool(np.all(model.term_inference("lev").separated))


def test_a_crossed_cell_row_is_flagged():
    model, _, _ = _crossed()
    rows = {r.name: r for r in model.summary()._coef_rows if r.group == "a:b"}
    assert rows["a:b[C:Q]"].p is None and rows["a:b[C:Q]"].separated
    assert not rows["a:b[B:Q]"].separated and rows["a:b[B:Q]"].p is not None


def _grid(cells):
    """``_cells`` without the warnings: (a, b, rows with a 1), 100 rows per cell."""
    model, X, _ = _cells(cells)
    return model, X, {row.name: row for row in model.summary()._coef_rows}


_SPARSE = [("A", "P", 20), ("A", "Q", 20), ("A", "R", 20)]


@pytest.mark.parametrize(
    ("cells", "blank", "kept"),
    [
        # B x P empty, B x R separated: a[B] and B:Q carry its walk (pruned B:R)
        (_SPARSE + [("B", "Q", 30), ("B", "R", 0)], {"a[B]", "a:b[B:Q]"}, {"b[Q]", "b[R]"}),
        # the base cell separated, B x P empty: B:Q is determined by the other four
        (
            [("A", "P", 0), *_SPARSE[1:], ("B", "Q", 30), ("B", "R", 40)],
            {"Intercept", "b[Q]", "b[R]"},
            {"a[B]", "a:b[B:Q]"},
        ),
        # full grid, the base-column cell B x P separated: the main effect a[B] moves
        (
            _SPARSE + [("B", "P", 0), ("B", "Q", 30), ("B", "R", 40)],
            {"a[B]", "a:b[B:Q]", "a:b[B:R]"},
            {"Intercept", "b[Q]", "b[R]"},
        ),
    ],
    ids=["sparse_cell", "sparse_base_cell", "base_column_cell"],
)
def test_a_crossed_cell_blanks_every_coefficient_it_moves(cells, blank, kept):
    """One rule for every grid: a coefficient the healthy rows leave undetermined is blank.

    At 20f77dd6f the four-corner rule left the sparse grid's B:Q unflagged (SE 156.8),
    blanked the healthy B:Q beside a separated base cell, and left a[B] unflagged beside
    a separated base-column cell (SE 142.9).
    """
    _, _, rows = _grid(cells)
    assert {name for name, row in rows.items() if row.separated} == blank
    assert all(rows[name].se is None and rows[name].p is None for name in blank)
    assert all(rows[name].se is not None and rows[name].se > 0 for name in kept)


@pytest.mark.pins_behaviour
def test_a_healthy_cell_beside_a_separated_base_cell_keeps_its_wald_test():
    """B:Q against its reference: log((30/40) / (20/20)), SE sqrt(1/30 + 1/40 + 1/20 + 1/20).

    Control: pins master's standard error for the healthy cell, which 20f77dd6f blanked.
    """
    _, _, rows = _grid([("A", "P", 0), *_SPARSE[1:], ("B", "Q", 30), ("B", "R", 40)])
    row = rows["a:b[B:Q]"]
    assert row.coef == pytest.approx(np.log(0.75), abs=1e-6)
    assert row.se == pytest.approx(np.sqrt(1 / 30 + 1 / 40 + 1 / 20 + 1 / 20), rel=1e-6)


def test_a_separated_base_cell_blanks_the_intercept():
    """A x P separated in a 2 x 2 grid: every coefficient moves, the intercept too.

    At 20f77dd6f the intercept read p = 0.993.
    """
    _, _, rows = _grid([("A", "P", 0), ("A", "Q", 40), ("B", "P", 20), ("B", "Q", 30)])
    assert all(row.separated and row.se is None for row in rows.values())


def test_the_interaction_readers_flag_a_separated_cell():
    """``term_inference`` and ``relativities(with_se=True)`` flag B:Q as the summary does.

    At 20f77dd6f both returned its factor, 1.7e-6, unflagged.
    """
    model, _, _ = _grid([("A", "P", 20), ("A", "Q", 20), ("B", "P", 20), ("B", "Q", 0)])
    assert model.term_inference("a:b").separated.tolist() == [True]
    assert model.relativities(with_se=True)["a:b"]["separated"].tolist() == [True]


@pytest.mark.pins_behaviour
def test_a_reader_factors_each_block_once(monkeypatch):
    """B x P separated in a 2 x 2 grid: each reader call builds the cross's block once.

    The block is read from the cells' structure; a plain level's block is read from its labels.
    At 46bcd5990 ``relativities()`` factored the same block five times, a centred
    ``term_inference`` four times, and the plain level's block once per reader.
    Control: pins that the factorisation count does not regress after caching the block.
    """
    import superglm.model.separated_levels as separated_levels

    calls = []
    build = separated_levels._cross_null
    monkeypatch.setattr(
        separated_levels, "_cross_null", lambda *args: calls.append(1) or build(*args)
    )
    model, _, _ = _grid([("A", "P", 20), ("A", "Q", 20), ("B", "P", 0), ("B", "Q", 30)])
    for read in (
        lambda: model.relativities(with_se=False),
        lambda: model.relativities(with_se=True, centering="mean"),
        lambda: model.term_inference("a", centering="mean"),
    ):
        calls.clear()
        read()
        assert len(calls) == 1
    plain, X, y = _two_levels(0.0)
    _caught(lambda: plain.fit(X, y))
    calls.clear()
    plain.relativities(with_se=True, centering="mean")
    plain.summary()
    assert not calls


def _dense_null_projector(model, frame, name="a:b"):
    """The reference: the healthy rows' design, densely, and its null space by SVD.

    Healthy rows sit in no recorded cell or level and no pinned level.  Over the block's
    coordinates ``[intercept, parents, cross]``; returns them and the projector onto the
    null space of the distinct healthy rows.
    """
    spec = model._interaction_specs[name]
    first, second = spec.parent_names
    groups = {g.feature_name: g for g in model._groups}
    intercept = max(g.end for g in model._groups)
    spans = (range(groups[term].start, groups[term].end) for term in (first, second, name))
    columns = [intercept, *(j for span in spans for j in span)]
    local = {column: i for i, column in enumerate(columns)}
    out = {
        parent: {
            *model._specs[parent]._separated_levels_at_fit,
            *model._specs[parent]._pinned_levels,
        }
        for parent in (first, second)
    }
    held = set(map(tuple, spec._separated_cells_at_fit))
    rows = set()
    for a, b in set(zip(frame[first].astype(str), frame[second].astype(str), strict=True)):
        if a in out[first] or b in out[second] or (a, b) in held:
            continue
        hit = [intercept]
        for parent, level in ((first, a), (second, b)):
            non_base = list(model._specs[parent]._non_base)
            if level in non_base:
                hit.append(groups[parent].start + non_base.index(level))
        if (a, b) in spec._pairs:
            hit.append(groups[name].start + spec._pairs.index((a, b)))
        rows.add(tuple(local[c] for c in hit))
    design = np.zeros((len(rows), len(columns)))
    for i, hit in enumerate(rows):
        design[i, list(hit)] = 1.0
    _, values, right = np.linalg.svd(design, full_matrices=True)
    rank = int(np.sum(values > max(design.shape) * np.finfo(float).eps * values[0]))
    null = right[rank:].T
    return np.asarray(columns), null @ null.T


def _random_cross(seed, n1=6, n2=9, n=9000, zero=0.15, empty=0.1):
    """A Poisson ``a x b`` book with a random share of claim-free and of empty cells."""
    rng = np.random.default_rng(seed)
    cells = [(i, j) for i in range(n1) for j in range(n2) if rng.random() >= empty or i == j == 0]
    pick = rng.integers(0, len(cells), n)
    a = np.array([f"r{cells[k][0]}" for k in pick])
    b = np.array([f"c{cells[k][1]}" for k in pick])
    y = rng.poisson(0.3, n).astype(float)
    claim_free = {cell for cell in cells if rng.random() < zero}
    y[[cells[k] in claim_free for k in pick]] = 0.0
    frame = pd.DataFrame({"a": a, "b": b})
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="r0"), "b": Categorical(base="c0")},
        interactions=[("a", "b")],
        selection_penalty=0.0,
    )
    _caught(lambda: model.fit(frame, y))
    return model, frame


_AGREEMENT_GRIDS = {
    "sparse_cell": _SPARSE + [("B", "Q", 30), ("B", "R", 0)],
    "sparse_base_cell": [("A", "P", 0), *_SPARSE[1:], ("B", "Q", 30), ("B", "R", 40)],
    "base_column_cell": _SPARSE + [("B", "P", 0), ("B", "Q", 30), ("B", "R", 40)],
    "base_cell_2x2": [("A", "P", 0), ("A", "Q", 40), ("B", "P", 20), ("B", "Q", 30)],
    "interior_2x2": [("A", "P", 20), ("A", "Q", 20), ("B", "P", 20), ("B", "Q", 0)],
    "centring_3x2": [
        ("A", "P", 10),
        ("A", "Q", 20),
        ("B", "P", 15),
        ("B", "Q", 25),
        ("C", "P", 0),
        ("C", "Q", 5),
    ],
}


@pytest.mark.pins_behaviour
@pytest.mark.parametrize(
    "case", [*_AGREEMENT_GRIDS, "crossed", *(f"random_{seed}" for seed in range(6))]
)
def test_the_cells_structure_gives_the_dense_null_space(case):
    """The structural block spans the null space the healthy rows' dense SVD gives.

    On the reviewers' crossed grids and random crosses with claim-free and empty cells
    (pruned columns, separated base-row and base-column cells), the projector onto the
    block's directions equals the one from the SVD of the healthy design to ``1e-10``.
    Control: 4d3c72657 took that SVD itself.
    """
    from superglm.model.separated_levels import separation_flags

    if case in _AGREEMENT_GRIDS:
        model, frame, _ = _cells(_AGREEMENT_GRIDS[case])
    elif case == "crossed":
        model, frame, _ = _crossed()
    else:
        model, frame = _random_cross(int(case.split("_")[1]))
    assert model._interaction_specs["a:b"]._separated_cells_at_fit
    columns, reference = _dense_null_projector(model, frame)
    flags = separation_flags(model._groups, model._specs, model._interaction_specs)
    (block,) = [block for block in flags.of("a:b") if "a:b" in block.terms]
    full = np.zeros((flags.width, flags.width))
    full[block.free, block.free] = 1.0
    full[np.ix_(block.columns, block.columns)] += block.null @ block.null.T
    np.testing.assert_allclose(full[np.ix_(columns, columns)], reference, rtol=0, atol=1e-10)


@pytest.mark.pins_behaviour
def test_a_separated_cell_costs_its_readers_no_dense_grid():
    """Pins that ``relativities()`` on a 20 x 20 cross with separated cells allocates no more than
    256 KiB extra for the separation record, avoiding a dense 400 x 400 SVD."""
    import tracemalloc

    rng = np.random.default_rng(4)
    n = 20 * 20 * 20
    a, b = rng.integers(0, 20, n), rng.integers(0, 20, n)
    y = rng.poisson(1.0, n).astype(float)
    y[((a == 0) & (b == 7)) | ((a == 5) & (b == 0)) | ((a == 9) & (b == 11))] = 0.0
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="0"), "b": Categorical(base="0")},
        interactions=[("a", "b")],
        selection_penalty=0.0,
    )
    _caught(lambda: model.fit(pd.DataFrame({"a": a.astype(str), "b": b.astype(str)}), y))
    spec = model._interaction_specs["a:b"]
    held = spec._separated_cells_at_fit
    assert len(held) == 3

    def peak() -> int:
        model.relativities(with_se=False)  # imports and lazy state, outside the count
        tracemalloc.start()
        model.relativities(with_se=False)
        top = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return top

    recorded = peak()
    spec._separated_cells_at_fit = ()
    unrecorded = peak()
    spec._separated_cells_at_fit = held
    assert recorded <= unrecorded + 256 * 1024


@pytest.mark.pins_behaviour
def test_a_healthy_factor_beside_a_separated_one_costs_its_readers_nothing_more():
    """A healthy 400-level factor reads the same memory whether or not ``small`` is recorded.

    Its readers skip it: no record reaches its columns.  Control: pins master's memory,
    whose readers read no record.  At 46bcd5990 every categorical term's reader built a
    levels x coefficients contrast matrix, 1.3 MB here (Codex: 22 MiB at 1,200 levels).
    """
    import tracemalloc

    rng = np.random.default_rng(3)
    n = 8000
    small = np.where(np.arange(n) % 40 == 0, "B", "A")
    X = pd.DataFrame({"big": rng.integers(0, 400, n).astype(str), "small": small})
    y = rng.poisson(2.0, n).astype(float)  # every level of big has claims
    y[small == "B"] = 0.0
    model = SuperGLM(
        family="poisson",
        features={"big": Categorical(), "small": Categorical(base="A")},
        selection_penalty=0.0,
    )
    _caught(lambda: model.fit(X, y))
    spec = model._specs["small"]
    held = spec._separated_levels_at_fit
    assert held == ("B",) and not model._specs["big"]._separated_levels_at_fit

    def peak() -> int:
        model.relativities(with_se=False)  # imports and lazy state, outside the count
        model.term_inference("big", with_se=False)
        tracemalloc.start()
        model.relativities(with_se=False)
        model.term_inference("big", with_se=False)
        top = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        return top

    recorded = peak()
    spec._separated_levels_at_fit = ()
    unrecorded = peak()
    spec._separated_levels_at_fit = held
    assert recorded <= unrecorded + 64 * 1024


def test_mean_centering_leaves_out_a_level_a_separated_cell_moves():
    """C x P separated, C x Q with claims: a[C] carries the cell's walk, so it leaves the centre.

    A and B are centred on their own mean, each with half a[B]'s standard error.  At
    20f77dd6f a[C] was unflagged and the centre ran through its walk: A 24.3, B 25.0.
    """
    model, _, rows = _grid(
        [
            ("A", "P", 10),
            ("A", "Q", 20),
            ("B", "P", 15),
            ("B", "Q", 25),
            ("C", "P", 0),
            ("C", "Q", 5),
        ]
    )
    assert rows["a[C]"].separated and not rows["a[B]"].separated
    native = model.term_inference("a").log_relativity
    centred = model.term_inference("a", centering="mean")
    expected = native[:2] - native[:2].mean()
    np.testing.assert_allclose(centred.log_relativity[:2], expected, rtol=0, atol=1e-12)
    assert centred.separated.tolist() == [False, False, True]
    se = centred.se_log_relativity
    np.testing.assert_allclose(se[:2], 0.5 * rows["a[B]"].se, rtol=1e-9)
    assert np.isnan(se[2])


def test_a_separated_base_blanks_the_intercept():
    """Base E separated: the intercept is E's log rate, walked with it.

    At 20f77dd6f the intercept read SE 4e4 and p = 0.9995 above the blank rows.
    """
    X, y, exposure = _book()
    model = _model(lev=Categorical(base="E"))
    _fit(model, X, y, exposure)
    intercept = model.summary()._coef_rows[0]
    assert intercept.name == "Intercept" and intercept.separated and intercept.se is None


def test_a_thin_separated_level_shows_no_low_credibility_note():
    """Nine claim-free rows: the row reads SEP, and no LC note speaks of its blank interval.

    At 20f77dd6f the console printed the LC note and footnote beside the blank row, and
    the editor showed the low-credibility marker rather than the flag.
    """
    from superglm.editor.summaries import _compact_summary_row

    X, y, exposure = _book(n=2000, seed=1)
    model = _model()
    _fit(model, X, y, exposure)
    summary = model.summary()
    row = next(r for r in summary._coef_rows if r.name == "lev[E]")
    assert row.separated and not row.quasi_separated
    assert "LC: low credibility" not in str(summary) and "Low-credibility" not in str(summary)
    compact = _compact_summary_row(row)
    assert (compact["advisory_code"], compact["advisory_kind"]) == ("SEP", "separated")


def test_the_grouped_display_carries_the_flag():
    """Collapsing a grouping keeps one flag per displayed group.

    At 20f77dd6f ``to_dataframe()`` raised: four levels against five flags.
    """
    from superglm.plotting.group_display import project_grouped_term_for_display

    X, y, exposure = _book()
    y = np.where(X["lev"] == "D", 0.0, y)
    spec = Categorical(grouping=collapse_levels(X["lev"], groups={"D+E": ["D", "E"]}))
    model = _model(lev=spec)
    _fit(model, X, y, exposure)
    shown = project_grouped_term_for_display(model, model.term_inference("lev"), mode="collapsed")
    assert shown.term.to_dataframe()["separated"].tolist() == [False, False, False, True]


def test_the_editor_draws_every_healthy_level_interval(fitted):
    """Only the separated level's whisker is left out; A..D keep theirs.

    At 20f77dd6f the editor drew no interval for any level of the term.
    """
    from superglm.editor.payloads import session_payload
    from superglm.editor.session import EditorSession

    _, _, _, models = fitted
    model, _ = models["fit"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        payload = session_payload(EditorSession.from_model(model))["lev"]
    lower, upper = payload["ci_lower_y"], payload["ci_upper_y"]
    assert lower[-1] is None and upper[-1] is None
    assert all(lo is not None and lo <= hi for lo, hi in zip(lower[:-1], upper[:-1], strict=True))


def _binomial_reml(cells_zero, mode, crossed=False, seed=15):
    """Binomial/log REML beside a random effect, the rows of ``cells_zero`` all 0."""
    rng = np.random.default_rng(seed)
    n = 3000
    a = rng.choice(["A", "B", "C"], n, p=[0.4, 0.3, 0.3])
    b = rng.choice(["P", "Q"], n, p=[0.6, 0.4])
    y = (rng.uniform(size=n) < 0.15 + 0.05 * (a == "B") + 0.05 * (b == "Q")).astype(float)
    y[cells_zero(a, b)] = 0.0
    X = pd.DataFrame({"a": a, "b": b, "g": [f"g{i % 25}" for i in range(n)]})
    features = {"a": Categorical(base="A"), "b": Categorical(base="P"), "g": RandomEffect()}
    model = SuperGLM(
        family="binomial",
        link="log",
        features=features,
        interactions=[("a", "b")] if crossed else [],
        selection_penalty=0.0,
        separation=mode,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_reml(X, y)
    return _of(caught, WeakIdentificationWarning), _of(caught, SeparationWarning)


@pytest.mark.parametrize("mode", ["warn", "ignore"])
def test_reml_adds_nothing_for_a_separated_base(mode):
    """The base level A has no event: its notice is the separation warning's, or none.

    At 20f77dd6f ``ignore`` still gave REML's weak-identification line for ``a[A]``.
    """
    weak, separated = _binomial_reml(lambda a, b: a == "A", mode)
    assert not weak and len(separated) == (mode == "warn")


@pytest.mark.parametrize("mode", ["warn", "ignore"])
def test_reml_adds_nothing_for_a_separated_base_row_cell(mode):
    """A x Q, in the base row: its walk is the parent b's, and no second notice names it.

    At 20f77dd6f both modes gave a weak-identification line beside it.
    """
    weak, separated = _binomial_reml(lambda a, b: (a == "A") & (b == "Q"), mode, crossed=True)
    assert not weak and len(separated) == (mode == "warn")


# ── row 4: mean centering leaves the separated level out of the centre ────


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_mean_centering_centres_on_the_levels_that_are_not_separated(fitted, method):
    """Master's mean ran through E's walked effect: A..D read about 840-1260, SE about 4e6."""
    _, _, _, models = fitted
    model, _ = models[method]
    native = model.term_inference("lev").log_relativity
    centred = model.term_inference("lev", centering="mean")
    expected = native - native[:4].mean()
    np.testing.assert_allclose(centred.log_relativity, expected, rtol=0, atol=1e-12)
    assert np.all((centred.relativity[:4] > 0.5) & (centred.relativity[:4] < 2.0))
    assert np.all(centred.se_log_relativity[:4] < 0.2)
    assert np.isnan(centred.se_log_relativity[-1]) and centred.separated[-1]
    table = model.relativities(with_se=True, centering="mean")["lev"]
    np.testing.assert_allclose(table["log_relativity"], expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        table["se_log_relativity"].iloc[:4], centred.se_log_relativity[:4], rtol=1e-12
    )


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_a_mean_centred_ordered_term_leaves_out_a_special_level_that_is_separated(method):
    """Mean-centred levels match ``relativities()``, and the curve matches their values and SEs."""
    X, y, exposure = _book(levels=("1", "2", "3", "4", "unknown"))
    lev = OrderedCategorical(order=list("1234"), specials=["unknown"], basis=SplineTerm(k=4))
    _fit(model := _model(lev=lev), X, y, exposure, method)
    centred = model.term_inference("lev", centering="mean")
    assert centred.log_relativity[:4].mean() == pytest.approx(0.0, abs=1e-12)
    table = model.relativities(with_se=True, centering="mean")["lev"]
    np.testing.assert_allclose(centred.log_relativity, table["log_relativity"], atol=1e-12)
    curve = centred.smooth_curve
    drawn = [
        np.interp(curve.level_x, curve.x, v)
        for v in (curve.log_relativity, curve.se_log_relativity)
    ]
    np.testing.assert_allclose(drawn[0], centred.log_relativity[:4], atol=1e-3)
    np.testing.assert_allclose(drawn[1], centred.se_log_relativity[:4], rtol=0.01)


@pytest.mark.parametrize(
    ("method", "constraint", "selection_penalty"),
    [
        ("fit", Constraint.fit.increasing, 0.0),
        ("fit_reml", Constraint.fit.increasing, 0.0),
        ("fit", None, 0.001),
    ],
)
def test_a_special_level_separates_whatever_holds_the_curve(method, constraint, selection_penalty):
    """A shape rule or a selection penalty holds the curve only, never the levels beside it."""
    X, y, exposure = _book(levels=("1", "2", "3", "4", "unknown"))
    basis = SplineTerm(kind="ps", k=5, constraint=constraint)
    lev = OrderedCategorical(order=list("1234"), specials=["unknown"], basis=basis)
    model = _model(lev=lev, selection_penalty=selection_penalty)
    assert _of(_fit(model, X, y, exposure, method), SeparationWarning)
    centred = model.term_inference("lev", centering="mean")
    assert centred.separated.tolist() == [False] * 4 + [True]
    assert centred.log_relativity[:4].mean() == pytest.approx(0.0, abs=1e-12)
    assert np.all(centred.se_log_relativity[:4] < 0.5)


def test_a_curve_without_claims_centres_on_the_special_levels_that_have_some():
    """The curve's levels and the intercept run off together, so only A and B have a value."""
    X = pd.DataFrame({"lev": np.tile(list("12345AB"), 60)})
    y = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 4.0], 60)
    lev = OrderedCategorical(order=list("12345"), specials=["A", "B"], basis=SplineTerm(k=4))
    model = SuperGLM(family="poisson", features={"lev": lev}, selection_penalty=0.0)
    with pytest.warns(SeparationWarning):
        model.fit(X, y)
    for relativity in (
        model.term_inference("lev", centering="mean").relativity,
        model.relativities(centering="mean")["lev"]["relativity"],
    ):
        np.testing.assert_allclose(np.asarray(relativity)[-2:], [0.5, 2.0], rtol=1e-6)


def test_blank_rows_that_separate_with_another_term_are_left_out_of_the_centre():
    """The blank rows have claims only beside A, so their own level has no finite value.

    statsmodels fits the two straight lines with those rows as one cell of its own.
    """
    sm = pytest.importorskip("statsmodels.api")
    X = pd.DataFrame(
        {"g": np.tile([*"12345", None, None], 50), "h": np.repeat(list("12345") * 10, 7)}
    )
    X.loc[X.index % 7 == 6, "h"] = "A"
    y = np.tile([1.0, 2.0, 4.0, 8.0, 16.0, 0.0, 4.0], 50)
    order, line = list("12345"), Polynomial(degree=1)
    g = OrderedCategorical(order=order, base="2", missing="level", basis=line)
    line = Polynomial(degree=1)
    h = OrderedCategorical(order=order, specials=["A"], basis=line)
    model = SuperGLM(family="poisson", features={"g": g, "h": h}, selection_penalty=0.0)
    with pytest.warns(SeparationWarning):
        model.fit(X, y)
    centred = model.term_inference("g", centering="mean")
    assert centred.separated.tolist() == [False] * 5 + [True]
    kept = (X["g"].notna() | X["h"].eq("A")).to_numpy()
    places = [pd.to_numeric(X[name], errors="coerce").fillna(3.0) - 3.0 for name in "gh"]
    design = np.column_stack([np.ones(len(X)), *places, X["h"].eq("A")])
    fit = sm.GLM(y[kept], design[kept], family=sm.families.Poisson()).fit()
    steps = np.arange(-2.0, 3.0)
    np.testing.assert_allclose(centred.log_relativity[:5], steps * fit.params[1], atol=1e-6)
    np.testing.assert_allclose(centred.se_log_relativity[:5], abs(steps) * fit.bse[1], atol=1e-6)


@pytest.mark.pins_behaviour
def test_a_cap_holds_the_level_of_blank_rows():
    """Pins a relativity cap on blank rows: all claims are theirs, and they stay at 1.2.

    The five equal curve levels then share the rest: 4 / (5 + 1.2) each.
    """
    X = pd.DataFrame({"x": np.tile([1.0, 2.0, 3.0, 4.0, 5.0, np.nan], 60)})
    y = np.tile([0.0, 0.0, 0.0, 0.0, 0.0, 4.0], 60)
    x = SplineTerm(k=4, constraint=Constraint.fit.cap(0.8, 1.2), missing="level")
    model = SuperGLM(family="poisson", features={"x": x}, selection_penalty=0.0).fit_reml(X, y)
    np.testing.assert_allclose(model.predict(X[:6]), [4 / 6.2] * 5 + [4.8 / 6.2], rtol=1e-4)


# ── row 6: the rating table says which factor is not an estimate ──────────


def test_the_rating_table_block_names_its_separated_level(fitted, tmp_path):
    from openpyxl import load_workbook

    X, y, exposure, models = fitted
    model, _ = models["fit"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        payload = model.rating_table_payload(X, y, offset=np.log(exposure))
        path = tmp_path / "rates.xlsx"
        model.export_rating_tables(path, X, y, offset=np.log(exposure))
    block = next(b for b in payload.main_effects if b.name == "lev")
    assert block.note is not None and block.note.startswith("Not estimates: E.")
    assert "rows of separated level E" in block.note
    factor = block.table.set_index("lev")["Relativity"]["E"]
    assert factor == pytest.approx(model.term_inference("lev").relativity[-1], rel=1e-12)
    cells = [c.value for row in load_workbook(path).worksheets[0].iter_rows() for c in row]
    assert any(isinstance(v, str) and v.startswith("Not estimates: E.") for v in cells)


@pytest.mark.parametrize("numbered", [False, True])
def test_the_rating_table_names_a_separated_special_level_of_an_ordered_term(numbered):
    """A special level owns its coefficient, so native centring does not treat it as fixed at 1."""
    levels = [1, 2, 3, 4, 9] if numbered else ["1", "2", "3", "4", "unknown"]
    X, y, exposure = _book(levels=levels)
    basis, grouping = SplineTerm(k=4), None
    if numbered:  # A grouped term reports its levels as text.
        basis, grouping = Polynomial(degree=1), collapse_levels(X["lev"], groups={"12": ["1", "2"]})
    lev = OrderedCategorical(order=levels[:4], specials=levels[4:], basis=basis, grouping=grouping)
    _fit(model := _model(lev=lev), X, y, exposure, "fit")
    for centering in ("native", "mean"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SeparationWarning)
            payload = model.rating_table_payload(X, y, offset=np.log(exposure), centering=centering)
        block = next(b for b in payload.main_effects if b.name == "lev")
        assert block.note is not None and block.note.startswith(f"Not estimates: {levels[4]}.")
        assert "RandomEffect" in block.note and "collapse_levels" not in block.note


@pytest.mark.pins_behaviour
def test_the_rating_table_leaves_a_base_of_blank_rows_out_of_its_note():
    """Pins that blank rows as the base read 1 under native centring and stay out of "Not
    estimates:", as any other base level."""
    X = pd.DataFrame({"g": np.tile([None, None, "A", "A"], 100), "x": np.tile([0.0, 1.0], 200)})
    y = np.tile([0.0, 2.0, 1.0, 3.0], 100)
    notes = []
    for base in ("(missing)", "C"):
        rows = X if base != "C" else X.fillna({"g": "C"})
        g = Categorical(base=base, missing="level")
        model = SuperGLM(
            family="poisson",
            features={"g": g, "x": Numeric()},
            interactions=[("x", "g")],
            selection_penalty=0.0,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            payload = model.fit(rows, y).rating_table_payload(rows, y, centering="native")
        notes.append(next(b.note for b in payload.main_effects if b.name == "g"))
    assert "Not estimates: A. " in notes[1]
    assert notes[0] == notes[1].replace("level C", "level (missing)")


def test_the_rating_table_marks_the_factors_a_base_column_cell_moves():
    """B x P separated, P the base of b: B's factor and B x Q's move with it, and are marked.

    B x P's own factor is fixed at 1 and is not, and the note names it as the source.
    The flags are ``summary()``'s.  At 46bcd5990 the cell table named B x P alone, and
    B (2e-6) and B x Q (7.6e5) went unmarked.
    """
    cells = [("A", "P", 20), ("A", "Q", 20), ("B", "P", 0), ("B", "Q", 30)]
    model, X, _ = _cells(cells)
    y = np.array([float(i < k) for _, _, k in cells for i in range(100)])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        payload = model.rating_table_payload(X, y)
    notes = {block.name: block.note for block in [*payload.main_effects, *payload.interactions]}
    a, cells = notes["a"] or "", notes["a:b"] or ""
    assert a.startswith("Not estimates: B.") and "cell B x P of 'a:b'" in a
    assert cells.startswith("Not estimates: B x Q.") and "cell B x P is" in cells
    assert notes["b"] is None
    flagged = {row.name for row in model.summary()._coef_rows if row.separated}
    assert flagged == {"a[B]", "a:b[B:Q]"}


# ── row 7: predict warns once, for levels and cells ───────────────────────


def test_predict_warns_once_for_a_separated_level_and_keeps_the_price(fitted):
    X, _, _, models = fitted
    model, _ = models["fit"]
    rows = X[X["lev"] == "E"].head(4)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        price = model.predict(rows)
    (message,) = _of(caught, SeparationWarning)
    assert "'lev' levels E" in message
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        quiet = model.predict(rows.assign(lev="A"))
    rel = model.term_inference("lev").relativity[-1]
    np.testing.assert_allclose(price, quiet * rel, rtol=1e-10)


def test_predict_warns_for_a_separated_cell():
    model, X, _ = _crossed()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(pd.DataFrame({"a": ["C", "B"], "b": ["Q", "Q"]}))
    (message,) = _of(caught, SeparationWarning)
    assert "'a:b' cells C x Q" in message
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(pd.DataFrame({"a": ["B"], "b": ["Q"]}))
    assert not _of(caught, SeparationWarning)


_CROSS = [("A", "P", 20), ("A", "Q", 0), ("B", "P", 20), ("B", "Q", 20)]


@pytest.mark.parametrize("routed", ["A", "new"])
def test_predict_warns_for_a_label_routed_to_a_separated_cell(routed):
    """``unseen="base"`` scores "new" at A, so new x Q is the separated A x Q: one warning.

    Codex's case. At 20f77dd6f the routed row was priced at A x Q without a word.
    """
    data = [(a, b, float(i < k)) for a, b, k in _CROSS for i in range(100)]
    frame = pd.DataFrame(data, columns=["a", "b", "y"])
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="A", unseen="base"), "b": Categorical(base="P")},
        interactions=[("a", "b")],
        selection_penalty=0.0,
    )
    _caught(lambda: model.fit(frame[["a", "b"]], frame["y"].to_numpy()))
    (warning,) = _caught(lambda: model.predict(pd.DataFrame({"a": [routed], "b": ["Q"]})))
    assert "'a:b' cells A x Q" in str(warning.message)


def test_predict_warns_for_a_label_routed_to_a_separated_base():
    """``unseen="base"`` with base E separated: an unseen label is scored at E, and said so.

    At 20f77dd6f the row was priced at E's 2e-5 without a separation warning.
    """
    X, y, exposure = _book()
    model = _model(lev=Categorical(base="E", unseen="base"))
    _fit(model, X, y, exposure)
    (warning,) = _caught(lambda: model.predict(pd.DataFrame({"lev": ["Z"], "x": [0.5]})))
    assert "'lev' levels E" in str(warning.message)


def test_predict_warns_for_a_declared_level_priced_at_a_separated_cell():
    """U is declared and holds no rows, so it is priced at the base A: U x Q is A x Q, warned.

    At 46bcd5990 U x Q was priced at the separated A x Q without a word.
    """
    data = [(a, b, float(i < k)) for a, b, k in _CROSS for i in range(100)]
    frame = pd.DataFrame(data, columns=["a", "b", "y"])
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="A", levels=["A", "B", "U"]), "b": Categorical(base="P")},
        interactions=[("a", "b")],
        selection_penalty=0.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # U is pinned to the base
        model.fit(frame[["a", "b"]], frame["y"].to_numpy())
    rows = pd.DataFrame({"a": ["U", "A"], "b": ["Q", "Q"]})
    (warning,) = _caught(lambda: model.predict(rows.head(1)))
    assert "'a:b' cells A x Q" in str(warning.message)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SeparationWarning)
        price = model.predict(rows)
    assert price[0] == price[1]


# ── row 8: a level a cap bounds is not separated ─────────────────────────


@pytest.mark.parametrize("mode", ["warn", "error"])
def test_a_capped_level_is_not_reported_as_separated(fitted, mode):
    """The cap holds E's relativity at 0.5, a finite optimum: no warning, refusal or flag."""
    X, y, exposure, _ = fitted
    model = _model(lev=Categorical(constraint=Constraint.fit.cap(0.5, 2.0)), separation=mode)
    caught = _fit(model, X, y, exposure)
    assert not _of(caught, SeparationWarning)
    assert model.term_inference("lev").relativity[-1] == pytest.approx(0.5, rel=1e-6)
    assert not any(r.separated for r in model.summary()._coef_rows)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.predict(X[X["lev"] == "E"].head(2))
    assert not _of(caught, SeparationWarning)


def _capped_path_model(mode):
    model = SuperGLM(
        family="poisson",
        features={
            "a": Categorical(base="A", constraint=Constraint.fit.cap(0.5, 2.0)),
            "x": Numeric(),
        },
        penalty=GroupLasso(lambda1=0.1, features=["x"]),
        separation=mode,
    )
    X = pd.DataFrame({"a": np.repeat(["A", "B"], 100), "x": np.tile([0.0, 1.0], 100)})
    y = np.r_[1.0 + X["x"].to_numpy()[:100], np.zeros(100)]
    return model, X, y


def test_fit_path_scans_a_capped_level_it_does_not_cap():
    """``fit_path`` fits without its rules, so a cap bounds nothing there: B is separated.

    At 20f77dd6f the cap exempted B from the scan on the path too: no warning, and
    ``"error"`` returned B's factor at 2e-28.
    """
    model, X, y = _capped_path_model("warn")
    (warning,) = _caught(lambda: model.fit_path(X, y, lambda_seq=[0.1, 0.01]))
    assert "'a' level 'B'" in str(warning.message)
    model, X, y = _capped_path_model("error")
    with warnings.catch_warnings(), pytest.raises(SeparationError, match="'a' level 'B'"):
        warnings.simplefilter("ignore")  # the path's notice that it ignores the cap
        model.fit_path(X, y, lambda_seq=[0.1, 0.01])


def test_reml_says_nothing_of_a_capped_level_beside_a_random_effect(fitted):
    """The cap bounds E, so the random-effect variance warning does not name it either.

    At 20f77dd6f that warning still called E a claim-free level that separates.
    """
    X, y, exposure, _ = fitted
    model = SuperGLM(
        family="poisson",
        features={"lev": Categorical(constraint=Constraint.fit.cap(0.5, 2.0)), "g": RandomEffect()},
        selection_penalty=0.0,
    )
    X = X.assign(g=[f"g{i % 25}" for i in range(len(X))])
    assert not _of(_fit(model, X, y, exposure, "fit_reml"), SeparationWarning)


def test_a_saved_model_drops_a_capped_levels_old_record():
    """A model saved by a build that recorded a capped level: restored, the level is priced.

    The cap held B at 0.5, a finite optimum.  At 20f77dd6f the restored record blanked
    B's standard error and ``predict`` warned of it.
    """
    import pickle

    _, X, y = _two_levels(0.0)
    model = SuperGLM(
        family="poisson",
        features={"a": Categorical(base="A", constraint=Constraint.fit.cap(0.5, 2.0))},
        selection_penalty=0.0,
    )
    model.fit(X, y)
    model._specs["a"]._separated_levels_at_fit = ("B",)  # what master's build recorded
    restored = pickle.loads(pickle.dumps(model))
    inference = restored.term_inference("a")
    assert inference.separated is None and np.isfinite(inference.se_log_relativity[-1])
    assert not _caught(lambda: restored.predict(X.tail(1)))


def test_a_saved_crossed_record_without_occupied_cells_keeps_its_figures():
    """A model saved before the build kept occupied cells: its crossed record flags nothing.

    Its readers keep the figures they had until it is refitted (a known limit).  At
    46bcd5990 such a record read every cell as occupied and flagged a[B] and B:Q beside
    the base-column cell B x P.
    """
    import pickle

    model, _, _ = _grid([*_SPARSE, ("B", "P", 0), ("B", "Q", 30), ("B", "R", 40)])
    model._interaction_specs["a:b"]._occupied_cells_at_fit = None  # what master saved
    restored = pickle.loads(pickle.dumps(model))
    rows = restored.summary()._coef_rows
    assert not any(row.separated for row in rows) and all(row.se is not None for row in rows)
    assert restored.term_inference("a:b").separated is None


def test_a_saved_summary_of_a_separated_level_is_formed_again(fitted):
    """A summary cached before its readers flagged E is dropped when the model is restored.

    At 20f77dd6f the restored model served the stale summary: E's SE 2e7, p 1.0, unflagged.
    """
    import pickle

    _, _, _, models = fitted
    model = pickle.loads(pickle.dumps(models["fit_reml"][0]))
    summary = model.summary()
    stale = next(r for r in summary._coef_rows if r.name == "lev[E]")
    stale.separated, stale.se, stale.p = False, 2.09e7, 1.0  # what an older summary held
    restored = pickle.loads(pickle.dumps(model))
    row = next(r for r in restored.summary()._coef_rows if r.name == "lev[E]")
    assert row.separated and row.se is None and row.p is None


# ── row 9: the grouping remedy is a call that works ─────────────────────


def test_the_grouping_call_names_a_level_the_data_hold():
    """A declared level with no rows sits beside E: the call pairs E with an observed level.

    At 20f77dd6f it named the empty level, and ``collapse_levels`` refused the call.
    """
    X, y, exposure = _book()
    model = _model(lev=Categorical(levels=["A", "B", "C", "D", "D_empty", "E"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # the declared level is pinned
        (message,) = _of(_fit(model, X, y, exposure), SeparationWarning)
    pattern = r"Categorical\(grouping=collapse_levels\(X\[[^\]]*\], groups=\{[^}]*\}\)\)"
    call = re.search(pattern, message).group(0)
    assert "D_empty" not in call
    spec = eval(call, {"Categorical": Categorical, "collapse_levels": collapse_levels, "X": X})
    assert spec._grouping.original_to_group["E"] == spec._grouping.original_to_group["D"]


def test_a_dict_grouping_is_refused_by_name():
    with pytest.raises(TypeError, match="grouping= takes a LevelGrouping.*collapse_levels"):
        Categorical(grouping={"E": "D"})


def test_the_warnings_grouping_call_prices_the_level(fitted):
    X, y, exposure, models = fitted
    _, caught = models["fit"]
    (message,) = _of(caught, SeparationWarning)
    pattern = r"Categorical\(grouping=collapse_levels\(X\[[^\]]*\], groups=\{[^}]*\}\)\)"
    call = re.search(pattern, message).group(0)
    spec = eval(call, {"Categorical": Categorical, "collapse_levels": collapse_levels, "X": X})
    model = _model(lev=spec)
    caught = _fit(model, X, y, exposure)
    assert not _of(caught, SeparationWarning)
    assert spec._grouping.original_to_group["E"] == spec._grouping.original_to_group["D"]


# ── PR C: separation reporting precision (#689, #691, #693) ───────────────


def test_crossed_cell_bounded_by_capped_parents_is_not_separated():
    """#689a: A x P has no claims, but fit-time caps on both parents bound every recession direction.

    In ``fit``, ``warn`` emits no fit or predict warning and keeps every Wald SE finite
    (matching ``ignore``), and ``error`` succeeds. ``fit_path`` lifts caps, so it still
    reports and refuses A x P.
    """
    cells = [("A", "P", 0), ("A", "Q", 1), ("B", "P", 1), ("B", "Q", 1)]
    X = pd.DataFrame([(a, b) for a, b, _ in cells for _ in range(100)], columns=["a", "b"])
    y = np.repeat([v for *_, v in cells], 100).astype(float)
    grid = pd.DataFrame({"a": list("AABB"), "b": list("PQPQ")})

    def make(sep, **extra):
        cap = Constraint.fit.cap(0.5, 2.0)
        return SuperGLM(
            family="poisson",
            selection_penalty=0.0,
            separation=sep,
            features={
                "a": Categorical(base="A", constraint=cap),
                "b": Categorical(base="P", constraint=cap),
            },
            interactions=[("a", "b")],
            **extra,
        )

    m_warn, m_ign = make("warn"), make("ignore")
    w_warn = _caught(lambda: m_warn.fit(X, y))
    w_ign = _caught(lambda: m_ign.fit(X, y))
    assert not w_warn and not w_ign

    with warnings.catch_warnings(record=True) as pred_caught:
        warnings.simplefilter("always")
        pred_warn = m_warn.predict(grid)
    assert not _of(pred_caught, SeparationWarning)
    np.testing.assert_allclose(pred_warn, m_ign.predict(grid), rtol=1e-12)
    np.testing.assert_allclose(pred_warn, [0.4, 0.8, 0.8, 1.0], rtol=1e-6)

    rows_warn = {r.name: r for r in m_warn.summary()._coef_rows}
    rows_ign = {r.name: r for r in m_ign.summary()._coef_rows}
    for name in ("Intercept", "a[B]", "b[Q]", "a:b[B:Q]"):
        assert not rows_warn[name].separated
        assert rows_warn[name].se is not None
        assert rows_warn[name].se == pytest.approx(rows_ign[name].se, rel=1e-12)

    m_err = make("error")
    m_err.fit(X, y)
    assert m_err._result is not None

    # fit_path lifts fit-time caps, so A x P is genuinely unbounded on the path.
    Xp = X.assign(x=np.tile([0.0, 1.0], len(X) // 2))

    def make_path(sep):
        cap = Constraint.fit.cap(0.5, 2.0)
        return SuperGLM(
            family="poisson",
            separation=sep,
            penalty=GroupLasso(lambda1=0.1, features=["x"]),
            features={
                "a": Categorical(base="A", constraint=cap),
                "b": Categorical(base="P", constraint=cap),
                "x": Numeric(),
            },
            interactions=[("a", "b")],
        )

    with warnings.catch_warnings(record=True) as path_warn:
        warnings.simplefilter("always")
        make_path("warn").fit_path(Xp, y, lambda_seq=[0.1, 0.01])
    path_sep = _of(path_warn, SeparationWarning)
    assert len(path_sep) == 1 and "'a:b' cell 'A' x 'P'" in path_sep[0]
    with warnings.catch_warnings(), pytest.raises(SeparationError, match="'a:b' cell 'A' x 'P'"):
        warnings.simplefilter("ignore")
        make_path("error").fit_path(Xp, y, lambda_seq=[0.1, 0.01])


def test_crossed_cell_bounded_by_penalised_parent_is_not_separated():
    """#689b: B x P moves only through parent 'a'; penalising 'a' alone bounds it."""
    rate = {("A", "P"): 0.2, ("A", "Q"): 0.3, ("B", "P"): 0.0, ("B", "Q"): 0.3}
    data = [(a, b, float(i < 100 * r)) for (a, b), r in rate.items() for i in range(100)]
    frame = pd.DataFrame(data, columns=["a", "b", "y"])
    X, y = frame[["a", "b"]], frame["y"].to_numpy()
    grid = pd.DataFrame({"a": list("AABB"), "b": list("PQPQ")})

    def make(sep):
        return SuperGLM(
            family="poisson",
            selection_penalty=0.2,
            penalty_features=["a"],
            separation=sep,
            interactions=[("a", "b")],
            features={"a": Categorical(base="A"), "b": Categorical(base="P")},
        )

    m_warn, m_ign = make("warn"), make("ignore")
    assert not _caught(lambda: m_warn.fit(X, y, max_iter=5000))
    assert not _caught(lambda: m_ign.fit(X, y, max_iter=5000))

    with warnings.catch_warnings(record=True) as pred_caught:
        warnings.simplefilter("always")
        pred_warn = m_warn.predict(grid)
    assert not _of(pred_caught, SeparationWarning)
    np.testing.assert_allclose(pred_warn, m_ign.predict(grid), rtol=1e-12)

    rows_warn = {r.name: r for r in m_warn.summary()._coef_rows}
    rows_ign = {r.name: r for r in m_ign.summary()._coef_rows}
    for name in ("Intercept", "a[B]", "b[Q]", "a:b[B:Q]"):
        assert not rows_warn[name].separated
        assert rows_warn[name].se is not None
        assert rows_warn[name].se == pytest.approx(rows_ign[name].se, rel=1e-12)

    m_err = make("error")
    m_err.fit(X, y, max_iter=5000)
    assert m_err._result is not None


@pytest.mark.pins_behaviour
def test_an_auto_penalty_on_a_parent_does_not_exempt_a_crossed_cell():
    """Pins master's disclosure, which the bounded-cell exemption must not remove.

    An "auto" selection penalty is calibrated after the build and can come out zero
    (here A and B have equal totals), so it bounds nothing: B x P, which moves only
    through the parent 'a', is still disclosed and refused, as on master."""
    cells = [("A", "P", 1.0), ("A", "Q", 3.0), ("B", "P", 0.0), ("B", "Q", 4.0)]
    frame = pd.DataFrame(
        [(a, b, v) for a, b, v in cells for _ in range(100)], columns=["a", "b", "y"]
    )
    X, y = frame[["a", "b"]], frame["y"].to_numpy()

    def make(sep):
        return SuperGLM(
            family="poisson",
            selection_penalty="auto",
            penalty_features=["a"],
            separation=sep,
            interactions=[("a", "b")],
            features={"a": Categorical(base="A"), "b": Categorical(base="P")},
        )

    m_warn = make("warn")
    caught = _caught(lambda: m_warn.fit(X, y, max_iter=5000))
    assert any("'B' x 'P'" in str(w.message) for w in caught)
    with pytest.raises(SeparationError):
        make("error").fit(X, y, max_iter=5000)


def test_crossed_penalised_and_capped_edges():
    """#689c, #689d, alias_prune=False healthy alias, and Binomial opposite-boundary cycle."""
    # Edge A (#689c): sparse grid with penalty on a:b alone still separates via unpenalised parents.
    sparse_cells = [("A", "P", 20), ("B", "Q", 30), ("B", "P", 0)]
    frame = pd.DataFrame(
        [(a, b, float(i < k)) for a, b, k in sparse_cells for i in range(100)],
        columns=["a", "b", "y"],
    )
    X_s, y_s = frame[["a", "b"]], frame["y"].to_numpy()
    m_sparse = SuperGLM(
        family="poisson",
        selection_penalty=0.2,
        penalty_features=["a:b"],
        interactions=[("a", "b")],
        features={"a": Categorical(base="A"), "b": Categorical(base="P")},
    )
    (warn_s,) = _caught(lambda: m_sparse.fit(X_s, y_s, max_iter=200))
    assert "'a:b' cell 'B' x 'P'" in str(warn_s.message)
    rows_s = {r.name: r for r in m_sparse.summary()._coef_rows}
    assert rows_s["a[B]"].separated and rows_s["b[Q]"].separated
    assert not rows_s["a:b[B:Q]"].separated and not rows_s["Intercept"].separated
    with pytest.raises(SeparationError, match="'a:b' cell 'B' x 'P'"):
        SuperGLM(
            family="poisson",
            selection_penalty=0.2,
            penalty_features=["a:b"],
            separation="error",
            interactions=[("a", "b")],
            features={"a": Categorical(base="A"), "b": Categorical(base="P")},
        ).fit(X_s, y_s, max_iter=200)

    # Full 2x2 grid with penalty on a:b alone bounds B:Q completely.
    full_cells = [("A", "P", 20), ("A", "Q", 30), ("B", "P", 40), ("B", "Q", 0)]
    frame_f = pd.DataFrame(
        [(a, b, float(i < k)) for a, b, k in full_cells for i in range(100)],
        columns=["a", "b", "y"],
    )
    m_full = SuperGLM(
        family="poisson",
        selection_penalty=0.2,
        penalty_features=["a:b"],
        separation="error",
        interactions=[("a", "b")],
        features={"a": Categorical(base="A"), "b": Categorical(base="P")},
    )
    assert not _caught(lambda: m_full.fit(frame_f[["a", "b"]], frame_f["y"].to_numpy()))

    # Edge C (#689d): capped parents, 3 zero cells + healthy B:Q -> Intercept & a:b[B:Q] only.
    three_zero = [("A", "P", 0), ("A", "Q", 0), ("B", "P", 0), ("B", "Q", 20)]
    frame_c = pd.DataFrame(
        [(a, b, float(i < k)) for a, b, k in three_zero for i in range(100)],
        columns=["a", "b", "y"],
    )
    cap = Constraint.fit.cap(0.5, 2.0)
    m_cap3 = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        interactions=[("a", "b")],
        features={
            "a": Categorical(base="A", constraint=cap),
            "b": Categorical(base="P", constraint=cap),
        },
    )
    (warn_c,) = _caught(lambda: m_cap3.fit(frame_c[["a", "b"]], frame_c["y"].to_numpy()))
    msg_c = str(warn_c.message)
    for cell in ("'A' x 'P'", "'A' x 'Q'", "'B' x 'P'"):
        assert cell in msg_c
    rows_c = {r.name: r for r in m_cap3.summary()._coef_rows}
    assert {name for name, r in rows_c.items() if r.separated} == {"Intercept", "a:b[B:Q]"}
    assert rows_c["a[B]"].se is not None and rows_c["b[Q]"].se is not None

    # Healthy alias under alias_prune=False (selection_penalty > 0): B:R healthy with empty A:R.
    alias_cells = [("A", "P", 20), ("A", "Q", 20), ("B", "P", 20), ("B", "Q", 0), ("B", "R", 20)]
    frame_a = pd.DataFrame(
        [(a, b, float(i < k)) for a, b, k in alias_cells for i in range(100)],
        columns=["a", "b", "y"],
    )
    m_alias = SuperGLM(
        family="poisson",
        selection_penalty=0.2,
        penalty_features=["a"],
        interactions=[("a", "b")],
        features={"a": Categorical(base="A"), "b": Categorical(base="P")},
    )
    (warn_a,) = _caught(lambda: m_alias.fit(frame_a[["a", "b"]], frame_a["y"].to_numpy()))
    assert "'a:b' cell 'B' x 'Q'" in str(warn_a.message)
    rows_a = {r.name: r for r in m_alias.summary()._coef_rows}
    assert rows_a["a:b[B:Q]"].separated
    assert not rows_a["b[R]"].separated and not rows_a["a:b[B:R]"].separated

    # Binomial opposite-boundary cycle: A:P, A:Q healthy; B:P=0, B:Q=1; penalty on a:b alone.
    binom_cells = [("A", "P", 50), ("A", "Q", 50), ("B", "P", 0), ("B", "Q", 100)]
    frame_b = pd.DataFrame(
        [(a, b, float(i < k)) for a, b, k in binom_cells for i in range(100)],
        columns=["a", "b", "y"],
    )
    m_binom = SuperGLM(
        family="binomial",
        selection_penalty=0.2,
        penalty_features=["a:b"],
        separation="error",
        interactions=[("a", "b")],
        features={"a": Categorical(base="A"), "b": Categorical(base="P")},
    )
    assert not _caught(lambda: m_binom.fit(frame_b[["a", "b"]], frame_b["y"].to_numpy()))


def test_crossed_scc_matches_highs_lp_oracle_and_dense_null():
    """HiGHS LP oracle over randomised small grids and all 8 (pin_a, pin_b, pin_c) combos.

    Verifies exact agreement between ``scan_interaction_term`` (directed SCC) and the
    exact convex-analytic recession LP (``scipy.optimize.linprog``) across mixed zero/one
    boundaries and all 8 pinning tuples, and checks ``_cross_block`` against the dense
    constrained healthy-row null space.
    """
    import inspect

    from scipy.optimize import linprog

    from superglm.diagnostics.separation import scan_interaction_term
    from superglm.features.interaction import CategoricalInteraction
    from superglm.model.separated_levels import _Record, separation_flags
    from superglm.types import GroupSlice

    has_bounded = "bounded" in inspect.signature(scan_interaction_term).parameters

    def lp_oracle(spec1, spec2, cross_spec, cell_kinds, bounded):
        """Recession LP under ``bounded = (pin_a, pin_b, pin_c)``.

        Recession directions add and scale, so one LP with slacks in [0, 1] decides every cell.
        """
        nb1, nb2 = list(spec1._non_base), list(spec2._non_base)
        n1, n2 = len(nb1), len(nb2)
        pairs = list(cross_spec._pairs)
        pair_col = {pair: 1 + n1 + n2 + j for j, pair in enumerate(pairs)}
        width = 1 + n1 + n2 + len(pairs)

        def row_vec(a, b):
            v = np.zeros(width, dtype=float)
            v[0] = 1.0
            if a in nb1:
                v[1 + nb1.index(a)] = 1.0
            if b in nb2:
                v[1 + n1 + nb2.index(b)] = 1.0
            if (a, b) in pair_col:
                v[pair_col[(a, b)]] = 1.0
            return v

        eq_rows, ub_rows, boundary_cells = [], [], []
        for (a, b), kind in cell_kinds.items():
            v = row_vec(a, b)
            if kind == 0:
                eq_rows.append(v)
            else:
                ub_rows.append(-kind * v)
                boundary_cells.append(("zero" if kind == -1 else "one", (a, b)))

        slack = len(boundary_cells)
        free = [(0.0, 0.0) if pin else (None, None) for pin in bounded]
        bounds = [(None, None), *[free[0]] * n1, *[free[1]] * n2, *[free[2]] * len(pairs)]
        res = linprog(
            np.repeat([0.0, -1.0], [width, slack]),
            A_ub=np.hstack([np.vstack(ub_rows), np.eye(slack)]),
            b_ub=np.zeros(slack),
            A_eq=np.hstack([np.vstack(eq_rows), np.zeros((len(eq_rows), slack))])
            if eq_rows
            else None,
            b_eq=np.zeros(len(eq_rows)) if eq_rows else None,
            bounds=bounds + [(0.0, 1.0)] * slack,
            method="highs",
        )
        assert res.success
        reached = res.x[width:]
        assert np.all((reached < 1e-6) | (reached > 1.0 - 1e-6))
        return {cell for cell, moved in zip(boundary_cells, reached, strict=True) if moved > 0.5}

    rng = np.random.default_rng(2026)
    all_combos = [
        (pa, pb, pc) for pa in (False, True) for pb in (False, True) for pc in (False, True)
    ]

    for trial in range(25):
        r_count = 3 if trial < 15 else 4
        c_count = 3
        lev1 = [f"A{i}" for i in range(r_count)]
        lev2 = [f"B{j}" for j in range(c_count)]
        # Build a random grid of occupied cells with mixed healthy, zero, and one responses.
        while True:
            cell_kinds = {}
            for a in lev1:
                for b in lev2:
                    if rng.random() < 0.22:
                        continue
                    u = rng.random()
                    cell_kinds[(a, b)] = 0 if u < 0.50 else (-1 if u < 0.78 else 1)
            seen1 = {a for a, _ in cell_kinds}
            seen2 = {b for _, b in cell_kinds}
            if len(seen1) >= 2 and len(seen2) >= 2 and any(k != 0 for k in cell_kinds.values()):
                break

        rows_a, rows_b, rows_y = [], [], []
        for (a, b), kind in cell_kinds.items():
            if kind == 0:
                rows_a.extend([a, a])
                rows_b.extend([b, b])
                rows_y.extend([0.0, 1.0])
            else:
                rows_a.append(a)
                rows_b.append(b)
                rows_y.append(0.0 if kind == -1 else 1.0)
        x1 = np.array(rows_a, dtype=object)
        x2 = np.array(rows_b, dtype=object)
        y = np.array(rows_y, dtype=float)
        w = np.ones(len(y), dtype=float)

        for bounded in all_combos:
            s1 = Categorical(base="first")
            s2 = Categorical(base="first")
            g1 = s1.build(x1, sample_weight=w)
            g2 = s2.build(x2, sample_weight=w)
            inter = CategoricalInteraction("a", "b")
            alias_prune = not any(bounded)
            gc = inter.build(x1, x2, {"a": s1, "b": s2}, sample_weight=w, alias_prune=alias_prune)

            if has_bounded:
                findings = scan_interaction_term(
                    "a:b",
                    s1,
                    s2,
                    x1,
                    x2,
                    "a",
                    "b",
                    y,
                    w,
                    ("zero", "one"),
                    cross_spec=inter,
                    bounded=bounded,
                )
            else:
                findings = scan_interaction_term(
                    "a:b", s1, s2, x1, x2, "a", "b", y, w, ("zero", "one")
                )
            got = {(f.boundary, cell) for f in findings for cell in f.labels}
            expected = lp_oracle(s1, s2, inter, cell_kinds, bounded)
            assert got == expected, (
                f"trial={trial} bounded={bounded}: got={got} expected={expected}"
            )

            # Also check _cross_block against dense constrained null space on alias-pruned grids.
            if alias_prune and got:
                sep_cells = frozenset(cell for _, cell in got)
                occ = frozenset(cell_kinds)
                groups = [
                    GroupSlice("a", 0, g1.n_cols, 1.0, feature_name="a"),
                    GroupSlice("b", g1.n_cols, g1.n_cols + g2.n_cols, 1.0, feature_name="b"),
                    GroupSlice(
                        "a:b",
                        g1.n_cols + g2.n_cols,
                        g1.n_cols + g2.n_cols + gc.n_cols,
                        1.0,
                        feature_name="a:b",
                    ),
                ]
                inter._separated_cells_at_fit = tuple(sep_cells)
                inter._occupied_cells_at_fit = tuple(occ)
                if has_bounded:
                    inter._bounded_groups_at_fit = bounded
                flags = separation_flags(groups, {"a": s1, "b": s2}, {"a:b": inter})
                assert flags is not None
                (block,) = [b for b in flags.of("a:b") if "a:b" in b.terms]
                # Every coefficient flagged by block must match the dense constrained null space
                # modulo pure design aliases in ker(X_all).
                assert block.free.size or block.columns.size
                # Check that pinned coordinates never appear in any block direction.
                n1, n2 = g1.n_cols, g2.n_cols
                width = n1 + n2 + gc.n_cols + 1
                full = np.zeros((width, width))
                full[block.free, block.free] = 1.0
                if block.columns.size:
                    full[np.ix_(block.columns, block.columns)] += block.null @ block.null.T
                # Verify block directions annihilate every non-separated occupied cell.
                nb1, nb2 = list(s1._non_base), list(s2._non_base)
                pair_col = {pair: n1 + n2 + j for j, pair in enumerate(inter._pairs)}
                intercept = n1 + n2 + gc.n_cols
                for a, b in occ - sep_cells:
                    v = np.zeros(width)
                    v[intercept] = 1.0
                    if a in nb1:
                        v[nb1.index(a)] = 1.0
                    if b in nb2:
                        v[n1 + nb2.index(b)] = 1.0
                    if (a, b) in pair_col:
                        v[pair_col[(a, b)]] = 1.0
                    assert np.linalg.norm(full @ v) < 1e-10
            elif has_bounded and got:
                # On pinned grids with separated cells, verify pinned coordinates are never flagged.
                sep_cells = frozenset(cell for _, cell in got)
                occ = frozenset(cell_kinds)
                groups = [
                    GroupSlice("a", 0, g1.n_cols, 1.0, feature_name="a"),
                    GroupSlice("b", g1.n_cols, g1.n_cols + g2.n_cols, 1.0, feature_name="b"),
                    GroupSlice(
                        "a:b",
                        g1.n_cols + g2.n_cols,
                        g1.n_cols + g2.n_cols + gc.n_cols,
                        1.0,
                        feature_name="a:b",
                    ),
                ]
                inter._separated_cells_at_fit = tuple(sep_cells)
                inter._occupied_cells_at_fit = tuple(occ)
                inter._bounded_groups_at_fit = bounded
                flags = separation_flags(groups, {"a": s1, "b": s2}, {"a:b": inter})
                assert flags is not None
                coef_flags = flags.coefficients()
                pin_a, pin_b, pin_c = bounded
                if pin_a:
                    assert not coef_flags[: g1.n_cols].any()
                if pin_b:
                    assert not coef_flags[g1.n_cols : g1.n_cols + g2.n_cols].any()
                if pin_c:
                    assert not coef_flags[
                        g1.n_cols + g2.n_cols : g1.n_cols + g2.n_cols + gc.n_cols
                    ].any()
                # Verify against _Record with bounded field preserved.
                assert isinstance(flags.record, _Record)


def test_expected_omitted_when_move_to_base_hits_separated_cell():
    """#691: moving a separated level to its base into a separated cell omits ``expected``."""
    # Poisson: A x Q is all-0 (separated); moving C (all rows at Q) to base A lands in A x Q.
    _, _, caught_pois = _cells(
        [("A", "P", 20), ("A", "Q", 0), ("B", "P", 25), ("B", "Q", 30), ("C", "Q", 0)]
    )
    line_c = _line(caught_pois, "'a' level 'C'")
    assert "expected" not in line_c and "fitted" in line_c
    for cell in ("'a:b' cell 'A' x 'Q'", "'a:b' cell 'C' x 'Q'"):
        line_cell = _line(caught_pois, cell)
        assert "20 expected in total at the rate of base cell 'A' x 'P'" in line_cell

    # Binomial: A x Q is all-1 (upper-boundary separated); moving C (all-0 at Q) to A hits A x Q.
    binom_cells = [("A", "P", 43), ("A", "Q", 100), ("B", "P", 50), ("B", "Q", 60), ("C", "Q", 0)]
    frame = pd.DataFrame(
        [(a, b, float(i < events)) for a, b, events in binom_cells for i in range(100)],
        columns=["a", "b", "y"],
    )
    m_binom = SuperGLM(
        family="binomial",
        features={"a": Categorical(base="A"), "b": Categorical(base="P")},
        interactions=[("a", "b")],
        selection_penalty=0.0,
    )
    caught_binom = _caught(lambda: m_binom.fit(frame[["a", "b"]], frame["y"].to_numpy()))
    line_cb = _line(caught_binom, "'a' level 'C'")
    assert "expected" not in line_cb and "fitted" in line_cb
    for cell in ("'a:b' cell 'A' x 'Q'", "'a:b' cell 'C' x 'Q'"):
        line_cell = _line(caught_binom, cell)
        assert "43 expected in total at the rate of base cell 'A' x 'P'" in line_cell


def test_separated_base_cell_warning_advises_choosing_healthy_bases():
    """A crossed term's base cell with no claims gets the same remedy as a separated base level."""
    cells = [("A", "P", 0), ("A", "Q", 30), ("B", "P", 40), ("B", "Q", 50)]
    frame = pd.DataFrame(
        [(a, b, float(i < k)) for a, b, k in cells for i in range(100)], columns=["a", "b", "y"]
    )
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        interactions=[("a", "b")],
        features={"a": Categorical(base="A"), "b": Categorical(base="P")},
    )
    line = _line(_caught(lambda: model.fit(frame[["a", "b"]], frame["y"].to_numpy())), "'A' x 'P'")
    assert "base cell 'A' x 'P'" in line
    assert "Choose healthy bases for its two factors" in line
    assert "cells' standard errors" in line


def test_separated_base_warning_advises_choosing_a_healthy_base():
    """#693: explicit base on a separated level keeps blank SEs and discloses the remedy.

    The post-fit ``SeparationWarning`` line for a separated base level tells the caller to
    choose a healthy base (such as the default ``base="most_exposed"``) to get the other
    levels' standard errors, matching SuperLSS's wording.
    """
    rng = np.random.default_rng(0)
    n = 20000
    lev = rng.choice(list("ABCDE"), n, p=[0.4, 0.3, 0.2, 0.098, 0.002])
    expo = rng.uniform(0.2, 1.0, n)
    y = rng.poisson(expo * 0.08 * np.where(lev == "B", 1.3, 1.0)).astype(float)
    y[lev == "E"] = 0.0
    X = pd.DataFrame({"lev": lev})

    m_bad = SuperGLM(
        family="poisson", selection_penalty=0.0, features={"lev": Categorical(base="E")}
    )
    caught = _caught(lambda: m_bad.fit(X, y, offset=np.log(expo)))
    line = _line(caught, "'lev' level 'E'")
    assert "base level 'E'" in line
    assert 'base="most_exposed"' in line
    assert "Choose a healthy base" in line
    assert "standard errors" in line

    # Blanks are kept as on master when base is separated.
    ti_bad = m_bad.term_inference("lev", centering="mean").to_dataframe()
    assert bool(ti_bad["separated"].all())
    assert bool(ti_bad["se_log_relativity"].isna().all())

    # Following the warning's advice gives finite SEs for A..D.
    m_good = SuperGLM(
        family="poisson", selection_penalty=0.0, features={"lev": Categorical(base="most_exposed")}
    )
    _caught(lambda: m_good.fit(X, y, offset=np.log(expo)))
    ti_good = m_good.term_inference("lev", centering="mean").to_dataframe()
    assert ti_good["separated"].tolist() == [False, False, False, False, True]
    assert bool(np.all(np.isfinite(ti_good["se_log_relativity"].iloc[:4])))
    assert bool(np.isnan(ti_good["se_log_relativity"].iloc[4]))


# ── Multi-factor combinations that separate only jointly ──────────────────

#: Cell maps with whether each pair has positive responses; in ``bridge`` one zero-only cell
#: disconnects the two halves, and in ``loop`` two do (Correia, Guimarães and Zylkin 2019, sec. 2).
_TOGETHER = {
    "bridge": {"AP": True, "BP": False, "BQ": True},
    "loop": {"AP": True, "AR": True, "BP": False, "BR": False, "BQ": True},
}


def _pairs(shape, n=3000):
    rng = np.random.default_rng(1)
    pair = rng.choice(list(_TOGETHER[shape]), n)
    X = pd.DataFrame({"a": [p[0] for p in pair], "b": [p[1] for p in pair]})
    X["x"] = rng.uniform(0.0, 1.0, n)
    y = rng.poisson(0.3, n) * np.array([_TOGETHER[shape][p] for p in pair], dtype=float)
    return X, y


@pytest.mark.parametrize(
    ("shape", "method"),
    [("bridge", "fit"), ("loop", "fit"), ("loop", "fit_ncv"), ("bridge", "fit_reml")],
)
def test_levels_that_separate_only_together_are_named_and_have_no_error(shape, method):
    """When every single level has positive responses but combinations separate jointly, affected and unseen cells would otherwise receive silent predictions with finite errors."""
    X, y = _pairs(shape)
    terms = {"a": Categorical(base="A"), "b": Categorical(base="P"), "x": SplineTerm(n_knots=4)}
    model = SuperGLM(family="poisson", features=terms, selection_penalty=0.0)
    (said,) = _of(_fit(model, X, y, np.ones(len(y)), method), SeparationWarning)
    without = [pair for pair, claims in _TOGETHER[shape].items() if not claims]
    assert all(f"a[{a}] x b[{b}]" in said for a, b in without)
    assert said.count(" x b[") == len(without)

    new = pd.DataFrame({"a": list("AABB"), "b": list("PQPQ"), "x": 0.5})
    with pytest.warns(match="does not determine|do not determine") as caught:
        model.predict(new)
    assert [w.message.rows.tolist() for w in caught] == [[1, 2]]
    _, error = model.predict_link(new, se_fit=True)
    np.testing.assert_array_equal(np.isnan(error), [False, True, True, False])
    table = model.relativities(with_se=True)
    for name, moved in (("a", "B"), ("b", "Q")):  # Contrasts moved by the recession direction.
        assert table[name].level[table[name].separated].tolist() == [moved]
    assert next(r for r in model.summary()._coef_rows if r.name == "a[B]").p is None


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("engine", ["fit", "fit_reml", "SuperLSS"])
def test_a_search_for_sets_that_gives_no_answer_rules_none_out(engine, monkeypatch):
    """When the joint-separation linear programme fails to finish, the fit must warn that no combination is ruled out rather than passing silently.

    NEON: Pins this on data that need the programme.
    """
    # NEON: C by R falls by as much as A by R and C by P together: least squares cannot settle that.
    cells = [("A", "P"), ("A", "R"), ("B", "R"), ("C", "P"), ("C", "Q"), ("C", "R")]
    X = pd.DataFrame(cells * 500, columns=["a", "b"])
    y = np.tile([1.0, 0.0, 1.0, 0.0, 1.0, 0.0], 500)
    monkeypatch.setattr("scipy.optimize.linprog", lambda *_, **__: SimpleNamespace(status=1))
    terms = {"a": Categorical(base="A"), "b": Categorical(base="P")}
    if engine == "SuperLSS":
        fit = SuperLSS(PoissonLS(), mean=terms).fit
    else:
        fit = getattr(SuperGLM(family="poisson", features=terms, selection_penalty=0.0), engine)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit(X, y)
    (said,) = _of(caught, SeparationWarning)
    assert "none is ruled out" in said and " x b[" not in said


@pytest.mark.parametrize("engine", ["fit", "fit_reml", "SuperLSS"])
@pytest.mark.parametrize("form", ["number", "averaged blanks"])
def test_a_factor_in_another_form_is_read_beside_the_levels_it_separates_with(form, engine):
    """A 0/1 numeric indicator or a factor with averaged blanks would otherwise hide joint separation, leaving extreme unseen-cell predictions and finite errors."""
    X, y = _pairs("bridge")
    X, new = X[["a", "b"]], pd.DataFrame({"a": list("AABB"), "b": list("PQPQ")})
    if form == "number":
        X["a"], new["a"] = (1.0 * (rows["a"] == "B") for rows in (X, new))
        a, names = Numeric(), ["a[1] x b[P]"]
    else:  # Zero-only averaged blanks separate alongside the pair they share.
        X.loc[X.index[(y == 0.0) & (X["b"] == "P")][:40], "a"] = None
        a, names = Categorical(base="A", missing="average"), ["a[B] x b[P]", "a[(missing)]"]
    terms = {"a": a, "b": Categorical(base="P")}
    if engine == "SuperLSS":
        model, method = SuperLSS(PoissonLS(), mean=terms), "fit"
    else:
        model, method = SuperGLM(family="poisson", features=terms, selection_penalty=0.0), engine
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        getattr(model, method)(X, y)
    said = "".join(_of(caught, SeparationWarning))
    assert all(name in said for name in names) and said.count("every response 0") == len(names)
    with pytest.warns(match="do not determine") as caught:
        model.predict(new)
    assert [w.message.rows.tolist() for w in caught] == [[1, 2]]
    error = np.ravel(model.predict_link(new, se_fit=True)[1])
    np.testing.assert_array_equal(np.isnan(error), [False, True, True, False])


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
@pytest.mark.parametrize("ones", [False, True], ids=["zeros", "ones"])
def test_a_yes_no_cell_left_by_the_levels_found_is_named(ones, method):
    """After single-level scans remove one binary boundary, the remaining opposite-boundary cell would otherwise get a silent prediction and finite standard error."""
    cells = pd.DataFrame({"a": list("ABB"), "b": list("PPQ")})
    X, y = cells.loc[np.repeat(range(3), 100)], np.repeat([0.0, 1.0, 0.0], 100)
    terms = {"a": Categorical(base="A"), "b": Categorical(base="P")}
    model = SuperGLM(family="binomial", features=terms, selection_penalty=0.0)
    (said,) = _of(_fit(model, X, 1.0 - y if ones else y, np.ones(300), method), SeparationWarning)
    assert f"a[B]: 100 rows, every response {int(not ones)}" in said
    _, error = model.predict_link(cells, se_fit=True)
    assert np.isnan(error).all()
    with pytest.warns(NonEstimablePredictionWarning):
        model.predict(cells.iloc[[1]])
