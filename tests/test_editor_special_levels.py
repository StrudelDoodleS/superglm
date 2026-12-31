"""Special levels of an ordered term in the editor: Make special, Back on the curve, free levels."""

from __future__ import annotations

import dataclasses
import json
import math
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from superglm import (
    Categorical,
    Constraint,
    GroupLasso,
    Numeric,
    OrderedCategorical,
    Piecewise,
    Polynomial,
    Spline,
    SuperGLM,
    collapse_levels,
)
from superglm.distributions import Binomial, NegativeBinomial, Tweedie, clip_mu
from superglm.editor import EditorSession
from superglm.editor import free_levels as free_levels_module
from superglm.editor.errors import EditorTypeError, EditorValueError
from superglm.editor.free_levels import free_level_comparison
from superglm.editor.payloads import session_payload
from superglm.features.rebuild import (
    clone_with_replaced_features,
    freed_levels,
    full_level_order,
    rebuilt_ordered_spec,
)
from superglm.links import LogitLink, ProbitLink
from superglm.solvers.working_rows import coefficient_working_rows, fisher_working_weights
from tests.test_editor import _post_json, _post_refit_at_once

pytestmark = pytest.mark.usefixtures("compact_editor_sessions")

BANDS = [f"Mi{6 * (i + 1):03d}" for i in range(12)]
BUMP = "Mi036"


def _book(seed: int = 20261009, n: int = 12000, bump: float = 0.5):
    """A Poisson book whose band effect rises steadily, with a bump at Mi036 the smooth spreads."""
    rng = np.random.default_rng(seed)
    band = rng.choice(BANDS, n)
    area = rng.choice(["A", "B", "C"], n)
    exposure = rng.uniform(0.2, 1.0, n)
    index = np.array([BANDS.index(b) for b in band])
    eta = -1.5 + 0.05 * index + bump * (band == BUMP) + 0.2 * (area == "B")
    y = rng.poisson(exposure * np.exp(eta)) / exposure
    return pd.DataFrame({"band": band, "area": area}), y, exposure


def _declared(basis=None, *, selection_penalty=None, specials=None) -> SuperGLM:
    band = OrderedCategorical(
        order=BANDS if specials is None else [*BANDS, *specials],
        basis=Spline(kind="ps", n_knots=6) if basis is None else basis,
        specials=specials,
    )
    return SuperGLM(
        family="poisson",
        features={"band": band, "area": Categorical()},
        spline_penalty=20.0,
        selection_penalty=selection_penalty,
    )


@pytest.fixture(scope="module")
def book():
    X, y, w = _book(n=4000)
    return _declared().fit(X, y, sample_weight=w), X, y, w


def _session(book) -> EditorSession:
    model, X, y, w = book
    return EditorSession.from_model(model, train_data=(X, y, w))


def _rebuilt(spec, X, **changes):
    """``spec`` rebuilt with ``changes``, keeping the reference its fit resolved, or its draft names."""
    return rebuilt_ordered_spec(
        spec,
        grouping=None,
        base=spec._base_level or spec.base,
        data=X["band"].to_numpy(),
        level=True,
        **changes,
    )


@pytest.mark.parametrize(
    "basis", [Spline(kind="ps", n_knots=6), Piecewise(breaks=["Mi030", "Mi048"])]
)
def test_levels_taken_off_the_curve_go_back_to_their_places_and_the_fit_returns(basis):
    """Both freed levels go back in order, whichever goes back first, on a spline or a positional axis.

    A Piecewise axis numbers its bands 0..L-1 again on every build, so a
    freed level cannot keep its old number: it goes back after the nearest
    level before it that is on the curve.
    """
    X, y, w = _book(n=1200)
    model = _declared(basis).fit(X, y, sample_weight=w)
    spec = model._specs["band"]
    one = clone_with_replaced_features(model, {"band": _rebuilt(spec, X, freed=("Mi036",))})
    one.fit(X, y, sample_weight=w)
    two = _rebuilt(one._specs["band"], X, freed=("Mi042",))
    assert list(two._special_display) == ["Mi036", "Mi042"]
    assert full_level_order(two) == BANDS
    for first, second in (("Mi036", "Mi042"), ("Mi042", "Mi036")):
        back = _rebuilt(_rebuilt(two, X, returned=(first,)), X, returned=(second,))
        assert list(back._declared_smooth_levels) == BANDS
        assert not freed_levels(back)
        refit = clone_with_replaced_features(model, {"band": back}).fit(X, y, sample_weight=w)
        np.testing.assert_array_equal(refit.predict(X), model.predict(X))


def test_a_freed_level_keeps_its_place_through_a_fit_and_a_pickle(book):
    model, X, y, w = book
    freed = _rebuilt(model._specs["band"], X, freed=(BUMP,))
    refit = clone_with_replaced_features(model, {"band": freed}).fit(X, y, sample_weight=w)
    kept = pickle.loads(pickle.dumps(refit))._specs["band"]
    assert freed_levels(kept) == {
        BUMP: (freed_levels(freed)[BUMP][0], ("Mi030", "Mi024", "Mi018", "Mi012", "Mi006"))
    }
    assert full_level_order(kept) == BANDS


def test_make_special_waits_refits_undoes_and_puts_back_the_original_fit(book):
    model, X, *_ = book
    session = _session(book)
    session.stage_structural("special", "band", {"levels": [BUMP]})
    term = session_payload(session)["band"]
    assert term["pending"]["specials"] == [BUMP]
    assert term["shape"]["specials"] == []
    assert session.pending[0].label == f"make {BUMP} special in band"

    session.refit_pending()
    assert list(session.model._specs["band"]._special_display) == [BUMP]
    shape = session_payload(session)["band"]["shape"]
    assert (shape["specials"], shape["returnable"]) == ([BUMP], [BUMP])
    # The level keeps its own estimate, off the curve: the bump the smooth spread.
    term = session.terms["band"]
    estimate = term.original_log_effect[list(term.levels).index(BUMP)]
    neighbour = term.original_log_effect[list(term.levels).index("Mi030")]
    assert estimate - neighbour > 0.3

    session.undo()
    assert list(session.model._specs["band"]._special_display) == []
    assert [step.operation for step in session.pending] == ["special"]
    session.redo()
    assert list(session.model._specs["band"]._special_display) == [BUMP]

    session.replace_with_special_levels("band", [BUMP], special=False)
    assert list(session.model._specs["band"]._special_display) == []
    np.testing.assert_array_equal(session.model.predict(X), model.predict(X))


def test_the_structure_export_records_the_special_and_applies_it_to_the_declaration(book):
    model, X, y, w = book
    session = _session(book)
    session.replace_with_special_levels("band", [BUMP])
    entry = json.loads(session.export_structure())["features"]["band"]
    assert entry["specials"] == [BUMP]
    assert entry["levels"] == BANDS
    from superglm import read_structure

    applied = read_structure(json.loads(session.export_structure())).apply(_declared())
    applied.fit(X, y, sample_weight=w)
    np.testing.assert_array_equal(applied.predict(X), session.model.predict(X))


def test_make_special_and_back_on_the_curve_refuse_in_fixed_sentences(book):
    session = _session(book)
    reference = str(session.model._specs["band"]._base_level)
    refusals = [
        (
            "special",
            [reference],
            f"{reference!r} is the reference of 'band', which must stay on the curve; "
            "set another reference first.",
        ),
        (
            "special",
            [level for level in BANDS if level != reference],
            "'band' needs at least two levels on its curve; make fewer levels special.",
        ),
        ("special", ["Mi999"], "'Mi999' is not a level of term 'band'."),
        ("on_curve", [BUMP], f"{BUMP!r} is on the curve of 'band' already."),
    ]
    for operation, levels, sentence in refusals:
        with pytest.raises(EditorValueError) as refused:
            session.stage_structural(operation, "band", {"levels": levels})
        assert str(refused.value) == sentence
    session.stage_structural("special", "band", {"levels": [BUMP]})
    for operation, levels, sentence in [
        ("special", [BUMP], f"{BUMP!r} is already a special level of 'band'."),
        ("special", [], "Select the levels to make special."),
    ]:
        with pytest.raises(EditorValueError) as refused:
            session.stage_structural(operation, "band", {"levels": levels})
        assert str(refused.value) == sentence
    session.pending.clear()
    # The refit's own rows and weights decide: these hold no Mi072, then none
    # of positive weight, then the session's rows under the caller's weights.
    X, _y, w = book[1:]
    sentence = (
        "'Mi072' has no rows of positive weight in the data the refit reads, so it has nothing "
        "to estimate a free value from."
    )
    for rows, weights in (
        (X[X["band"] != "Mi072"], None),
        (X, np.where(X["band"] == "Mi072", 0.0, w)),
        (None, np.where(X["band"] == "Mi072", 0.0, w)),
    ):
        with pytest.raises(EditorValueError) as refused:
            session.stage_structural(
                "special", "band", {"levels": ["Mi072"]}, X=rows, sample_weight=weights
            )
        assert str(refused.value) == sentence
    assert session.pending == []


def test_a_declared_special_cannot_go_on_the_curve_and_a_grouped_level_cannot_leave_it():
    X, y, w = _book(n=1200)
    X.loc[X.index[:60], "band"] = "MISSING"
    model = _declared(specials=["MISSING"]).fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    with pytest.raises(EditorValueError) as declared:
        session.stage_structural("on_curve", "band", {"levels": ["MISSING"]})
    assert str(declared.value) == (
        "'MISSING' is declared special in 'band', so it has no place on the curve; "
        "declare it in the term's order to put it there."
    )
    session.stage_structural("collapse", "band", {"levels": ["Mi060", "Mi066"]})
    session.refit_pending()
    with pytest.raises(EditorValueError) as grouped:
        session.stage_structural("special", "band", {"levels": ["Mi060"]})
    assert str(grouped.value) == "'Mi060' is in group 'Mi060+Mi066' of 'band'; ungroup it first."
    with pytest.raises(EditorTypeError):
        session.stage_structural("special", "area", {"levels": ["A"]})


def test_a_level_its_grouping_renames_is_refused_in_a_sentence():
    """A group of one under another name: rebuilt special, the term refused it as a 500."""
    X, y, w = _book(n=300)
    grouping = collapse_levels(X["band"], groups={"Bumped": [BUMP]}, order=BANDS)
    band = OrderedCategorical(order=BANDS, basis=Spline(kind="ps", n_knots=6), grouping=grouping)
    model = SuperGLM(family="poisson", features={"band": band}, spline_penalty=20.0)
    session = EditorSession.from_model(model.fit(X, y, sample_weight=w), train_data=(X, y, w))
    with pytest.raises(EditorValueError) as renamed:
        session.stage_structural("special", "band", {"levels": [BUMP]})
    assert str(renamed.value) == (
        f"{BUMP!r} is named 'Bumped' by the grouping of 'band', and a special level keeps its "
        f"own name: take {BUMP!r} out of that grouping where the model is declared first."
    )


def test_make_special_refuses_breaks_positional_breaks_and_a_basis_left_too_small():
    X, y, w = _book(n=300)
    cases = [
        (
            Piecewise(breaks=["Mi030", "Mi048"]),
            ["Mi030"],
            "'band' has a break, knot or shaped-range edge at 'Mi030', so it can't leave the "
            "curve; move or remove it first.",
        ),
        (
            Piecewise(breaks=[4, 7]),
            [BUMP],
            "'band' states its breaks by position, which a level leaving the curve would move; "
            "state them by band name to make a level special.",
        ),
        (
            Polynomial(powers=list(range(1, 12))),
            [BUMP],
            "Taking those levels off the curve of 'band' leaves its basis too few levels for its "
            "degree; make fewer levels special, or lower the degree in code.",
        ),
        (
            Piecewise(breaks=["Mi018"], degrees=[2, 1]),
            ["Mi012"],
            "Taking those levels off the curve of 'band' leaves its basis too few levels for its "
            "degree; make fewer levels special, or lower the degree in code.",
        ),
    ]
    for basis, levels, sentence in cases:
        model = _declared(basis).fit(X, y, sample_weight=w)
        session = EditorSession.from_model(model, train_data=(X, y, w))
        with pytest.raises(EditorValueError) as refused:
            session.stage_structural("special", "band", {"levels": levels})
        assert str(refused.value) == sentence


def test_a_level_returning_between_members_of_one_group_is_refused():
    """Mi036 leaves, Mi030 and Mi042 are then neighbours and are grouped: Mi036 would land inside."""
    X, y, w = _book(n=1200)
    session = EditorSession.from_model(_declared().fit(X, y, sample_weight=w), train_data=(X, y, w))
    session.replace_with_special_levels("band", [BUMP])
    session.stage_structural("collapse", "band", {"levels": ["Mi030", "Mi042"]})
    session.refit_pending()
    with pytest.raises(EditorValueError) as inside:
        session.stage_structural("on_curve", "band", {"levels": [BUMP]})
    assert str(inside.value) == (
        f"'{BUMP}' would go back between members of group 'Mi030+Mi042' of 'band'; ungroup it first."
    )


def test_free_levels_are_a_plain_categorical_fit_and_flag_the_level_the_smooth_overrides():
    """A 0.3 bump the smooth spreads is flagged, and no other level.

    The curve has moved toward the bump's own data, so the gap is the
    smoother's residual: on this book it is 4.9 standard errors against the
    Sidak cut of 2.86.
    """
    X, y, w = _book(bump=0.3)
    model = _declared().fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    free = free_level_comparison(session, "band")
    reference = model._specs["band"]._base_level
    direct = SuperGLM(
        family="poisson",
        features={"band": Categorical(base=reference), "area": Categorical()},
        spline_penalty=20.0,
    ).fit(X, y, sample_weight=w)
    inference = direct.term_inference("band")
    expected = dict(zip(inference.levels, inference.log_relativity, strict=True))
    se = dict(zip(inference.levels, inference.se_log_relativity, strict=True))
    # The free levels are drawn as the plain categorical's relativities, the
    # reference at exactly 1, with its pointwise intervals. Each fit stops once
    # its deviance moves by under tol = 1e-6 relative. Near the optimum the
    # deviance is quadratic in the coefficients' error, so that step bounds the
    # error before it by about sqrt(tol); Newton's last step leaves it far
    # smaller, so 1e-3 is loose, for the standard errors too.
    assert free["levels"] == BANDS
    at = free["levels"].index(reference)
    assert free["y"][at] == free["lower"][at] == free["upper"][at] == 1.0
    log_y = np.log(free["y"])
    np.testing.assert_allclose(log_y, [expected[level] for level in BANDS], rtol=0, atol=1e-3)
    half = (np.log(free["upper"]) - np.log(free["lower"])) / 2
    z = norm.ppf(0.975)
    np.testing.assert_allclose(half, [z * se[level] for level in BANDS], rtol=1e-3, atol=1e-12)
    assert free["flagged"] == [BUMP]
    assert free["shrunk"] is False


def test_free_levels_on_an_identity_link_are_the_amounts_added_the_reference_at_0():
    """On an identity link the free levels are drawn as the curve is: the amount each adds."""
    X, _, w = _book(n=1200)
    index = np.array([BANDS.index(band) for band in X["band"]])
    noise = np.random.default_rng(20261112).normal(0.0, 5.0, len(X))
    y = 3000.0 - 15.0 * index + 40.0 * (X["band"] == BUMP).to_numpy() + noise
    band = OrderedCategorical(order=BANDS, basis=Spline(kind="ps", n_knots=6))
    model = SuperGLM(
        family="gaussian", features={"band": band, "area": Categorical()}, spline_penalty=20.0
    ).fit(X, y, sample_weight=w)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y, w)), "band")
    reference = model._specs["band"]._base_level
    direct = SuperGLM(
        family="gaussian",
        features={"band": Categorical(base=reference), "area": Categorical()},
        spline_penalty=20.0,
    ).fit(X, y, sample_weight=w)
    inference = direct.term_inference("band")
    expected = dict(zip(inference.levels, inference.log_relativity, strict=True))
    se = dict(zip(inference.levels, inference.se_log_relativity, strict=True))
    at = free["levels"].index(reference)
    assert free["y"][at] == free["lower"][at] == free["upper"][at] == 0.0
    # A Gaussian identity fit is one weighted least-squares solve: both agree
    # to the solve's rounding, far inside 1e-6 of the effects' size.
    scale = 1.0 + max(abs(value) for value in expected.values())
    wanted = [expected[level] for level in BANDS]
    np.testing.assert_allclose(free["y"], wanted, rtol=0, atol=1e-6 * scale)
    half = (np.asarray(free["upper"]) - np.asarray(free["lower"])) / 2
    np.testing.assert_allclose(half, [norm.ppf(0.975) * se[level] for level in BANDS], rtol=1e-6)


def _fitted_free_models(monkeypatch) -> list:
    """Record each model the comparison fits."""
    fitted = []
    real = free_levels_module.fit_refit_model

    def recorded(source, refit, **kwargs):
        fitted.append(refit)
        return real(source, refit, **kwargs)

    monkeypatch.setattr(free_levels_module, "fit_refit_model", recorded)
    return fitted


@pytest.mark.parametrize(
    ("declared_features", "kept"),
    [(None, frozenset({"area"})), (["band", "area"], frozenset({"area"})), (["band"], None)],
)
def test_free_levels_lift_a_selection_penalty_from_the_term_only(
    monkeypatch, declared_features, kept
):
    X, y, w = _book(n=1200)
    selected = SuperGLM(
        family="poisson",
        features={"band": OrderedCategorical(order=BANDS), "area": Categorical()},
        selection_penalty=0.5,
        penalty_features=declared_features,
    ).fit(X, y, sample_weight=w)
    fitted = _fitted_free_models(monkeypatch)
    free = free_level_comparison(EditorSession.from_model(selected, train_data=(X, y, w)), "band")
    penalty = fitted[0].penalty
    # The other terms keep the penalty, at its strength; with none left to
    # penalise, it is off.
    assert penalty.lambda1 == (0.5 if kept else None)
    if kept:
        assert penalty.features == kept
    assert free["shrunk"] is False
    # Left on, the penalty would have shrunk the free levels.
    monkeypatch.setattr(free_levels_module, "_lift_selection", lambda *_args: False)
    shrunk = free_level_comparison(EditorSession.from_model(selected, train_data=(X, y, w)), "band")
    assert np.max(np.abs(np.log(shrunk["y"]) - np.log(free["y"]))) > 1e-2


def test_a_penalty_that_cannot_be_restricted_is_reported_as_shrinking_the_free_levels():
    class Unrestricted:
        lambda1 = 0.5

    class Model:
        penalty = Unrestricted()

    assert free_levels_module._lift_selection(Model(), Model(), "band") is True


def test_free_levels_refuse_a_categorical_term_and_a_session_without_its_data(book):
    session = _session(book)
    with pytest.raises(EditorTypeError):
        free_level_comparison(session, "area")
    X, y, w = _book(n=300)
    bare = SuperGLM(
        family="poisson",
        features={"band": OrderedCategorical(order=BANDS), "area": Categorical()},
        retain_fit_state=False,
    ).fit(X, y, sample_weight=w)
    with pytest.raises(EditorValueError) as missing:
        free_level_comparison(EditorSession.from_model(bare), "band")
    assert str(missing.value) == free_levels_module._NO_DATA


def test_the_widget_fits_free_levels_once_per_fit_in_force(book, monkeypatch):
    fitted = _fitted_free_models(monkeypatch)
    session = _session(book)
    widget = session.widget()
    try:
        first = _post_json(f"{widget.url}/free_levels", {"term": "band"})
        token = widget._state()["fit_token"]
        assert first["fit_token"] == token
        # A hand edit changes neither fit: the comparison and its token stand.
        session.select_levels("band", ["Mi042"])
        session.shift("band", 0.05)
        second = _post_json(f"{widget.url}/free_levels", {"term": "band"})
        assert first == second and widget._state()["fit_token"] == token
        assert len(fitted) == 1
        _post_refit_at_once(widget, "special", "band", {"levels": [BUMP]})
        assert list(session.model._specs["band"]._special_display) == [BUMP]
        third = _post_json(f"{widget.url}/free_levels", {"term": "band"})
        assert len(fitted) == 2 and BUMP not in third["levels"]
    finally:
        widget.close()


def test_a_level_freed_before_a_collapse_returns_to_its_place():
    """Free Mi036, collapse Mi060+Mi066, put Mi036 back: as if only the collapse were made.

    The collapse's grouping lists the special last, and the bands of a grouped
    term follow its grouping: Mi036 must go back between Mi030 and Mi042.
    """
    X, y, w = _book(n=300)
    for basis in (Spline(kind="ps", n_knots=6), Piecewise(breaks=["Mi030", "Mi048"])):
        model = _declared(basis).fit(X, y, sample_weight=w)
        session = EditorSession.from_model(model, train_data=(X, y, w))
        session.replace_with_special_levels("band", [BUMP])
        session.stage_structural("collapse", "band", {"levels": ["Mi060", "Mi066"]})
        session.refit_pending()
        session.replace_with_special_levels("band", [BUMP], special=False)
        only = EditorSession.from_model(model, train_data=(X, y, w))
        only.stage_structural("collapse", "band", {"levels": ["Mi060", "Mi066"]})
        only.refit_pending()
        spec = session.model._specs["band"]
        assert list(spec._smooth_levels) == list(only.model._specs["band"]._smooth_levels)
        grouping = only.model._specs["band"]._grouping
        assert spec._grouping.all_original_levels == grouping.all_original_levels
        assert list(session.terms["band"].levels) == list(only.terms["band"].levels)
        np.testing.assert_array_equal(session.model.predict(X), only.model.predict(X))
        # Its neighbours are its neighbours again, for a collapse.
        session.stage_structural("collapse", "band", {"levels": [BUMP, "Mi042"]})
        session.pending.clear()
        with pytest.raises(EditorValueError, match="must be contiguous"):
            session.stage_structural("collapse", "band", {"levels": ["Mi072", BUMP]})


def test_a_curve_that_misfits_its_reference_flags_the_misfit_not_every_level():
    """A sharp first band beside the most exposed one, which is the reference.

    The smooth cannot drop that fast, so it misfits the reference itself.
    Measured from the reference, every other level's gap carries that misfit
    and nearly all were flagged; on freMTPL2's vehicle age, 19 of 20. Centred
    on the levels' mean, only the bands at the drop are.
    """
    rng = np.random.default_rng(20261009)
    n = 4000
    band = rng.choice(BANDS, n, p=[0.06, 0.3] + [0.064] * 10)
    w = rng.uniform(0.2, 1.0, n)
    index = np.array([BANDS.index(b) for b in band])
    y = rng.poisson(w * np.exp(-1.5 + 0.8 * (index == 0) - 0.03 * index)) / w
    X = pd.DataFrame({"band": band})
    model = SuperGLM(
        family="poisson",
        features={"band": OrderedCategorical(order=BANDS, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
    ).fit(X, y, sample_weight=w)
    assert model._specs["band"]._base_level == "Mi012"
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y, w)), "band")
    assert free["flagged"]
    assert set(free["flagged"]) <= set(BANDS[:4])


def _captured_gaps(monkeypatch) -> list:
    """Every comparison's ``_Gaps``, in order, as Free levels computes them."""
    found = []
    gaps = free_levels_module._gaps
    monkeypatch.setattr(
        free_levels_module, "_gaps", lambda *args: found.append(gaps(*args)) or found[-1]
    )
    return found


def test_both_fits_are_centred_on_one_exposure_weighted_mean(monkeypatch):
    """A declared band with no rows is on the curve but not in the free fit.

    Centring the curve over it as well moved every gap by one amount. Both
    sides are centred on the compared levels' exposure-weighted mean, so the
    gaps' weighted sum is zero.
    """
    found = _captured_gaps(monkeypatch)
    X, y, w = _book(n=1200)
    values = {band: float(i) for i, band in enumerate([*BANDS, "Mi078"])}
    model = SuperGLM(
        family="poisson",
        features={
            "band": OrderedCategorical(values=values, basis=Spline(kind="ps", n_knots=6)),
            "area": Categorical(),
        },
        spline_penalty=20.0,
    ).fit(X, y, sample_weight=w)
    session = EditorSession.from_model(model, train_data=(X, y, w))
    free = free_level_comparison(session, "band")
    assert free["levels"] == BANDS == found[-1].labels
    share = found[-1].share
    # Each level's exposure: the code sums a level's rows in one pass, then
    # the levels, then divides; the test's sums are correctly rounded.
    u = np.finfo(np.float64).eps / 2
    exposure = np.array([math.fsum(w[X["band"].to_numpy() == level]) for level in BANDS])
    np.testing.assert_allclose(share, exposure / math.fsum(exposure), rtol=(len(X) + 16) * u)
    gaps = found[-1].free - found[-1].curve
    # Each gap is (f_k - share.f) - (c_k - share.c). Each weighted mean errs by
    # at most gamma_L of its largest value and is shared by every gap; the
    # computed shares sum to one within (L + 1) u, which leaves
    # (1 - sum share)(share.f - share.c) over; each gap takes three more
    # roundings, and each product of the sum one more.
    L = len(gaps)
    native = free_levels_module._values(session.model, "band", BANDS)
    scale = (
        np.max(np.abs(found[-1].free)) + np.max(np.abs(found[-1].curve)) + np.max(np.abs(native))
    )
    assert abs(math.fsum(share * gaps)) <= (4 * L + 10) * u * scale


def test_hand_edits_move_neither_the_free_levels_nor_their_flags(book):
    """A Refit moves the fit in force off the opened model's line; a hand edit moves the drawn one.

    The comparison is of fits: the flags are judged against the fit in force,
    and a hand edit moves no diamond, interval or flag.
    """
    session = _session(book)
    session.replace_with_special_levels("band", ["Mi072"])
    before = free_level_comparison(session, "band")
    session.select_levels("band", [BUMP])
    session.shift("band", 0.3)
    after = free_level_comparison(session, "band")
    assert after == before
    assert after["flagged"]


def test_a_curve_whose_covariance_is_stale_is_taken_as_fixed(monkeypatch):
    """An export with hand edits baked in keeps the covariance of the fit before them.

    ``term_inference`` gives such a curve no errors, and Free levels takes it
    as fixed: the gaps it judges flags by have the free fit's variance alone,
    so two curves on the same data, smoothed differently, get the same widths.
    Fitted, they differ.
    """
    found = _captured_gaps(monkeypatch)
    X, y, w = _book(n=1200)
    widths = {}
    for penalty in (20.0, 2.0):
        model = SuperGLM(
            family="poisson",
            features={
                "band": OrderedCategorical(order=BANDS, basis=Spline(kind="ps", n_knots=6)),
                "area": Categorical(),
            },
            spline_penalty=penalty,
        ).fit(X, y, sample_weight=w)
        for stale in (False, True):
            model._editor_inference_stale = stale
            free_level_comparison(EditorSession.from_model(model, train_data=(X, y, w)), "band")
            widths[penalty, stale] = np.sqrt(found[-1].gap_var)
    # Taken as fixed, the curve adds nothing: both widths are the free fit's,
    # which the curve's smoothing does not touch, to the last bit. Fitted, the
    # curve's own uncertainty moves them by far more than rounding.
    np.testing.assert_array_equal(widths[20.0, True], widths[2.0, True])
    assert not np.allclose(widths[20.0, False], widths[2.0, False], rtol=1e-6, atol=0.0)
    # A shape repair after the fit leaves its covariance as stale: the same path.
    model._editor_inference_stale = False
    monkeypatch.setattr(free_levels_module, "_shape_repaired", lambda model, name: True)
    free_level_comparison(EditorSession.from_model(model, train_data=(X, y, w)), "band")
    np.testing.assert_array_equal(np.sqrt(found[-1].gap_var), widths[2.0, True])


# Each family with a log link, and a response with mean mu under prior weight w.
_FAMILIES = {
    "poisson": (lambda: "poisson", "log", lambda rng, w, mu: rng.poisson(w * mu) / w),
    "gamma": (lambda: "gamma", "log", lambda rng, w, mu: mu * rng.gamma(2.0, 0.5, mu.size)),
    "tweedie": (
        lambda: Tweedie(p=1.5),
        "log",
        lambda rng, w, mu: rng.poisson(mu) * rng.gamma(2.0, 0.5, mu.size),
    ),
    "negative binomial": (
        lambda: NegativeBinomial(theta=5.0),
        "log",
        lambda rng, w, mu: rng.negative_binomial(5.0, 5.0 / (5.0 + w * mu)) / w,
    ),
    # alpha = (y + mu) / (2 mu): the generic rows on a link other than the log.
    "poisson, sqrt link": (lambda: "poisson", "sqrt", lambda rng, w, mu: rng.poisson(w * mu) / w),
}


@pytest.mark.parametrize("family", list(_FAMILIES))
def test_the_gap_variance_is_both_fits_linearised_on_the_same_rows(monkeypatch, family):
    """Linearise both fits on the same rows, using observed curvature off canonical links.

    Using mismatched working weights or Fisher curvature misstates gap variances and can falsely
    flag bands; forward differences of full refits in each cell's weighted response total check it.
    """
    found = _captured_gaps(monkeypatch)
    declared, link, sampled = _FAMILIES[family]
    rng = np.random.default_rng(20261009)
    bands = TWELVE[:5]
    band = np.repeat(np.arange(5), 4)
    area = np.tile(np.repeat([0, 1], 2), 5)
    cell = 2 * band + area
    w = rng.uniform(0.5, 1.5, band.size)
    mu = np.exp(np.array([1.2, 2.0, 3.2, 1.3, 0.9])[band] + 0.3 * area)
    y = sampled(rng, w, mu)
    if family == "tweedie":
        y[0] = 0.0  # ensure a zero response enters the observed curvature
    X = pd.DataFrame({"band": np.array(bands)[band], "area": np.where(area, "B", "A")})

    def compared(y):
        curve = OrderedCategorical(order=bands, basis=Spline(kind="ps", k=5))
        model = SuperGLM(
            family=declared(),
            link=link,
            features={"band": curve, "area": Categorical()},
            spline_penalty=5.0,
            tol=1e-11,
        ).fit(X, y, sample_weight=w)
        free_level_comparison(EditorSession.from_model(model, train_data=(X, y, w)), "band")
        return found[-1].free - found[-1].curve

    fitted = compared(y)
    gaps = found[-1]
    totals = np.bincount(cell, weights=w * y)
    h = 1e-4 * totals.min()
    jacobian = np.empty((len(gaps.labels), 10))
    for c in range(10):
        # The fits read a cell through its weighted total alone, so the step
        # goes on its positive rows, which no step takes below zero.
        moved = (cell == c) & (y > 0.0)
        step = np.where(moved, h / np.sum(w[moved]), 0.0)
        jacobian[:, c] = (compared(y + step) - fitted) / h
    # A cell's weighted total varies as phi V(mu) times the cell's weight, under
    # the free fit, here refitted on its own.
    free = SuperGLM(
        family=declared(),
        link=link,
        features={"band": Categorical(), "area": Categorical()},
        tol=1e-11,
    ).fit(X, y, sample_weight=w)
    variance = free.result.phi * np.bincount(
        cell, weights=w * free._distribution.variance(free.predict(X))
    )
    # Forward-difference error is O(h / T) <= 1e-4, above tol = 1e-11 and well below rtol = 1e-3.
    np.testing.assert_allclose(gaps.gap_var, (jacobian**2) @ variance, rtol=1e-3)


def test_free_levels_put_both_variances_on_one_dispersion():
    """A Gaussian bump the smooth flattens: the two fits estimate very different dispersions."""
    rng = np.random.default_rng(43)
    k = np.repeat(np.arange(12), 50)
    noise = rng.normal(0.0, 1.0, k.size)
    noise -= np.bincount(k, noise)[k] / 50
    y = 10.0 + 0.05 * k + 10.0 * (k == 5) + noise
    X = pd.DataFrame({"band": np.array(BANDS)[k]})
    model = SuperGLM(
        family="gaussian",
        features={"band": OrderedCategorical(order=BANDS, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
    ).fit(X, y)
    # The free fit's dispersion is near 1, the smooth's near 6.5: the gap's
    # variance is taken under the free fit, whose dispersion is the data's.
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert BANDS[5] in free["flagged"]


def test_free_levels_read_the_column_through_the_declaration():
    """A column of 1.0..8.0 against order=[1..8]: the levels are the declaration's."""
    order = list(range(1, 9))
    rng = np.random.default_rng(3)
    band = rng.choice(np.arange(1.0, 9.0), 600)
    y = rng.poisson(np.exp(-1 + 0.1 * band + 0.6 * (band == 4.0))).astype(float)
    X = pd.DataFrame({"band": band})
    for grouping in (None, collapse_levels(X["band"], groups={"6-7": ["6.0", "7.0"]})):
        model = SuperGLM(
            family="poisson",
            features={"band": OrderedCategorical(order=order, grouping=grouping)},
        ).fit(X, y)
        session = EditorSession.from_model(model, train_data=(X, y))
        free = free_level_comparison(session, "band")
        assert free["levels"] == [str(level) for level in session.terms["band"].levels]
        # Make special reads the refit's rows through the declaration too.
        session.stage_structural("special", "band", {"levels": ["4"]})


def test_free_levels_keep_a_reference_named_first_as_a_level(monkeypatch):
    order = ["first", "B", "C", "D", "E", "F", "G", "H"]
    rng = np.random.default_rng(5)
    band = rng.choice(order, 600)
    y = rng.poisson(np.exp(-1 + 0.1 * np.array([order.index(b) for b in band]))).astype(float)
    X = pd.DataFrame({"band": band})
    model = SuperGLM(
        family="poisson", features={"band": OrderedCategorical(order=order, base="first")}
    ).fit(X, y)
    fitted = _fitted_free_models(monkeypatch)
    free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert fitted[0]._specs["band"]._base_level == "first"


def test_free_levels_compare_a_term_the_selection_penalty_removed():
    rng = np.random.default_rng(9)
    band = np.repeat(BANDS, 100)
    y = rng.poisson(0.5, band.size).astype(float)
    X = pd.DataFrame({"band": band})
    model = SuperGLM(
        family="poisson",
        features={"band": OrderedCategorical(order=BANDS, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
        selection_penalty=1000.0,
    ).fit(X, y)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["levels"] == BANDS


def test_the_sidak_cut_counts_the_comparisons_judged():
    """Twelve bands with two groups of two: ten comparisons, one per group, not twelve."""
    from scipy.stats import norm

    X, y, w = _book(n=1200)
    groups = {"a": ["Mi012", "Mi018"], "b": ["Mi060", "Mi066"]}
    grouping = collapse_levels(X["band"], groups=groups, order=BANDS)
    band = OrderedCategorical(
        order=BANDS, grouping=grouping, base="Mi006", basis=Spline(kind="ps", n_knots=6)
    )
    model = SuperGLM(
        family="poisson", features={"band": band, "area": Categorical()}, spline_penalty=100.0
    ).fit(X, y, sample_weight=w)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y, w)), "band")
    assert free["z"] == pytest.approx(float(norm.ppf(0.5 + 0.5 * 0.95 ** (1 / 10))), rel=1e-12)


def test_a_grouped_term_compares_each_member_with_its_group(book):
    _model, X, y, w = book
    grouping = collapse_levels(X["band"], groups={"Mi060-66": ["Mi060", "Mi066"]}, order=BANDS)
    declared = SuperGLM(
        family="poisson",
        features={
            "band": OrderedCategorical(
                order=BANDS, basis=Spline(kind="ps", n_knots=6), grouping=grouping
            ),
            "area": Categorical(),
        },
        spline_penalty=20.0,
    ).fit(X, y, sample_weight=w)
    free = free_level_comparison(EditorSession.from_model(declared, train_data=(X, y, w)), "band")
    at = {level: k for k, level in enumerate(free["levels"])}
    assert free["y"][at["Mi060"]] == free["y"][at["Mi066"]]
    assert free["levels"] == BANDS


def test_free_levels_read_a_group_through_its_members():
    """Merged bands named "1" to "4" compare as they do under names no single band has."""
    rng = np.random.default_rng(11)
    X = pd.DataFrame({"band": rng.choice(list("12345678"), 2400)})
    y = rng.poisson(np.where(X["band"].isin(["7", "8"]), np.e, 1.0)).astype(float)
    pairs = (["1", "2"], ["3", "4"], ["5", "6"], ["7", "8"])

    def compared(names):
        grouping = collapse_levels(X["band"], groups=dict(zip(names, pairs, strict=True)))
        basis = Polynomial(degree=1)
        band = OrderedCategorical(order=list("12345678"), grouping=grouping, basis=basis)
        model = SuperGLM(family="poisson", features={"band": band}, selection_penalty=0.0)
        session = EditorSession.from_model(model.fit(X, y), train_data=(X, y))
        return free_level_comparison(session, "band")

    numbered, named = compared(list("1234")), compared(["12", "34", "56", "78"])
    for part in ("y", "lower", "upper"):
        np.testing.assert_allclose(numbered[part], named[part], rtol=1e-9)
    assert numbered["flagged"] == named["flagged"]


TWELVE = [f"B{i:02d}" for i in range(12)]


def _gaussian(seed: int, *, effect=None):
    """Twelve bands of 50 rows, the noise centred within each band."""
    k = np.repeat(np.arange(12), 50)
    noise = np.random.default_rng(seed).normal(0.0, 1.0, k.size)
    noise -= np.bincount(k, noise)[k] / 50
    y = 10.0 + 0.05 * k + (0.0 if effect is None else effect(k)) + noise
    return pd.DataFrame({"band": np.array(TWELVE)[k]}), y, k


@pytest.mark.parametrize("first", ["band", "area"])
def test_a_level_another_term_aliases_is_left_out_and_named(first):
    """``area`` is exactly B05's rows, so B05's free value is not estimable.

    Centring over it moved every gap by an undetermined amount: declared
    band first, all twelve bands were flagged, declared second only B05.
    """
    X, y, k = _gaussian(10, effect=lambda k: 3.0 * (k == 5))
    X["area"] = np.where(k == 5, "x", "y")
    features = {
        "band": OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6)),
        "area": Categorical(),
    }
    model = SuperGLM(
        family="gaussian",
        features={name: features[name] for name in (first, *(set(features) - {first}))},
        spline_penalty=20.0,
    ).fit(X, y)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["levels"] == [level for level in TWELVE if level != "B05"]
    assert free["gaps"] == ["B05"]
    assert free["flagged"] == []
    assert free["notice"] == (
        "No free value is drawn for B05: the model's other terms cover the same rows, "
        "so the data cannot separate its value from theirs."
    )


def test_the_line_through_the_diamonds_breaks_at_a_level_with_no_free_value():
    """B11 has rows and no claims; B12 is declared on the curve and has no rows."""
    rng = np.random.default_rng(5)
    k = np.repeat(np.arange(12), 50)
    y = rng.poisson(np.exp(-1.0 + 0.1 * k)).astype(float)
    y[k == 11] = 0.0
    X = pd.DataFrame({"band": np.array(TWELVE)[k]})
    band = OrderedCategorical(order=[*TWELVE, "B12"], basis=Spline(kind="ps", n_knots=6))
    model = SuperGLM(family="poisson", features={"band": band}, spline_penalty=20.0).fit(X, y)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["levels"] == TWELVE[:11]
    assert free["gaps"] == ["B11", "B12"]


def test_a_response_the_curve_fits_exactly_compares_with_no_dispersion():
    X, _y, _k = _gaussian(0)
    y = np.full(len(X), 10.0)
    model = SuperGLM(
        family="gaussian",
        features={"band": OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
    ).fit(X, y)
    # Exact on any platform: the sums of 10.0 are integers, so the centred
    # response, the band's coefficients and the residuals are all zero.
    assert model.result.phi == 0.0
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["levels"] == TWELVE
    assert free["flagged"] == []
    assert free["notice"] is None


def test_a_level_with_almost_no_weight_keeps_finite_ends_and_moves_no_other_level(monkeypatch):
    """B05 weighs 1e-8: its free interval is wider than float64 holds.

    Centred on the levels' plain mean, B05's free variance reached every other
    level's, and every interval was some 300 wide on the log scale. Centred on
    their exposure-weighted mean, the others are as if B05 had no rows.
    """
    found = _captured_gaps(monkeypatch)
    X, y, k = _gaussian(4)
    compared = {}
    for thin in (True, False):
        w = np.where(k == 5, 1e-8, 1.0)
        rows = slice(None) if thin else k != 5
        model = SuperGLM(
            family="gaussian",
            features={"band": OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6))},
            spline_penalty=20.0,
        ).fit(X[rows], y[rows], sample_weight=w[rows])
        session = EditorSession.from_model(model, train_data=(X[rows], y[rows], w[rows]))
        compared[thin] = (free_level_comparison(session, "band"), found[-1])
    free = compared[True][0]
    json.dumps(free, allow_nan=False)
    at = free["levels"].index("B05")
    assert free["lower"][at] < free["y"][at] < free["upper"][at]
    # Each gap's standard error, which its flag is judged on.
    sd = {
        thin: dict(zip(gaps.labels, np.sqrt(gaps.gap_var), strict=True))
        for thin, (_free, gaps) in compared.items()
    }
    others = [level for level in TWELVE if level != "B05"]
    # The free fit counts B05's rows in its residual degrees of freedom, so its
    # dispersion, and with it every other standard error, moves by one factor.
    # Otherwise B05's 1e-8 of a band's weight moves the centre, the curve and
    # each contrast by a relative amount of that order; Gaussian fits are
    # direct solves, so 1e-6 leaves a factor of 100. B05's free variance in
    # every contrast made the ratios differ by half again.
    ratio = np.array([sd[True][level] / sd[False][level] for level in others])
    np.testing.assert_allclose(ratio, ratio.mean(), rtol=1e-6)


def test_a_level_whose_every_response_is_zero_is_left_out_and_named():
    """A band with exposure and no claims has no finite free value.

    Fitted free, it drifted far below the curve with a vast variance, and the
    model's own separation="error" refused the comparison outright.
    """
    rng = np.random.default_rng(5)
    k = np.repeat(np.arange(12), 50)
    y = rng.poisson(np.exp(-1.0 + 0.1 * k)).astype(float)
    y[k == 11] = 0.0
    X = pd.DataFrame({"band": np.array(TWELVE)[k]})
    band = OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6))
    model = SuperGLM(
        family="poisson", features={"band": band}, spline_penalty=20.0, separation="error"
    ).fit(X, y)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["levels"] == TWELVE[:11]
    assert free["notice"] == (
        "No free value is drawn for B11: every response on its rows is 0, so its free value "
        "has no finite estimate."
    )


def test_a_level_whose_every_yes_no_response_is_one_is_named_at_that_bound():
    """A logit fit's upper bound: a band where every response is 1."""
    rng = np.random.default_rng(6)
    k = np.repeat(np.arange(12), 50)
    y = rng.binomial(1, 0.3 + 0.02 * k).astype(float)
    y[k == 11] = 1.0
    X = pd.DataFrame({"band": np.array(TWELVE)[k]})
    band = OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6))
    model = SuperGLM(family="binomial", features={"band": band}, spline_penalty=20.0).fit(X, y)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["levels"] == TWELVE[:11]
    assert free["notice"] == (
        "No free value is drawn for B11: every response on its rows is 1, so its free value "
        "has no finite estimate."
    )


def test_free_levels_refuse_a_free_fit_that_fails_and_a_single_level_in_sentences(monkeypatch):
    model, X, y = _twelve_bands(order=TWELVE)
    model.fit(X, y)
    session = EditorSession.from_model(model, train_data=(X, y))
    one = X["band"] == "B00"
    with pytest.raises(EditorValueError) as single:
        free_level_comparison(
            EditorSession.from_model(model.fit(X[one], y[one]), train_data=(X[one], y[one])),
            "band",
        )
    assert str(single.value) == (
        "Comparing 'band' with free levels needs rows of positive weight in at least two of its "
        "levels, and the data the refit reads has them in 1."
    )

    def fails(*args, **kwargs):
        raise ValueError("the solver gave up")

    monkeypatch.setattr(free_levels_module, "fit_refit_model", fails)
    with pytest.raises(EditorValueError) as failed:
        free_level_comparison(session, "band")
    assert str(failed.value) == (
        "The free levels of 'band' could not be estimated, so there is nothing to compare."
    )


def test_free_levels_on_other_rows_than_the_curve_say_so_and_bound_the_gap(
    monkeypatch,
):
    """The same rows in another order: subtracted row by row, the influences mismatched.

    The fingerprints cannot tell a reordering from other rows, so each gap's
    variance is bounded whatever the two fits' correlation, (sd + sd)^2.
    """
    found = _captured_gaps(monkeypatch)
    X, y, _k = _gaussian(43, effect=lambda k: 0.5 * (k == 5))
    model = SuperGLM(
        family="gaussian",
        features={"band": OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
    ).fit(X, y)
    order = np.random.default_rng(99).permutation(len(X))
    shuffled = X.iloc[order].reset_index(drop=True), y[order]
    free = free_level_comparison(EditorSession.from_model(model, train_data=shuffled), "band")
    assert free["levels"] == TWELVE
    assert free["notice"] == (
        "Each interval allows for any correlation between the curve and the free estimate, "
        "without the curve's pull toward the level: "
        "the curve was fitted on other rows than the comparison reads."
    )
    assert np.all(found[-1].gap_var > found[-1].free_var)


def test_a_model_saved_before_the_digest_scheme_compares_on_its_own_rows(monkeypatch):
    """A pandas guard saved before the scheme tag holds the same digest as one written now.

    Its curve and the free refit read the same rows, so the comparison
    measures the gap as it does for a model fitted now, without a warning.
    """
    found = _captured_gaps(monkeypatch)
    X, y, _k = _gaussian(43, effect=lambda k: 0.5 * (k == 5))
    model = SuperGLM(
        family="gaussian",
        features={"band": OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
    ).fit(X, y)
    fresh = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    # What a model pickled before the tag loads as: the same digest, no scheme.
    model._fit_geometry_guard = dataclasses.replace(model._fit_geometry_guard, x_digest_scheme=None)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        saved = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert fresh["notice"] is None
    assert saved["notice"] is None
    np.testing.assert_array_equal(found[1].gap_var, found[0].gap_var)


def test_free_levels_say_when_the_fits_cannot_be_matched_or_their_curvature_is_signed(
    monkeypatch,
):
    """A fit with no fingerprint, and a Gaussian/log curve far below some rows.

    Gaussian/log rows above twice their fitted mean have negative observed
    curvature, which the comparison does not factor; both fall back to the
    bound that holds for any correlation, and say so.
    """
    found = _captured_gaps(monkeypatch)
    X, y, k = _gaussian(7)
    model = SuperGLM(
        family="gaussian",
        features={"band": OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
    ).fit(X, y)
    model._fit_geometry_guard = None
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["notice"] == (
        "Each interval allows for any correlation between the curve and the free estimate, "
        "without the curve's pull toward the level: "
        "this fit cannot measure it."
    )
    mu = np.exp(0.1 * k)
    y = mu * (1.0 + 0.6 * np.random.default_rng(1).normal(size=mu.size))
    assert np.any(y > 2.0 * mu)
    model = SuperGLM(
        family="gaussian",
        link="log",
        features={"band": OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
    ).fit(X, y)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["notice"] == (
        "Each interval allows for any correlation between the curve and the free estimate, "
        "without the curve's pull toward the level: "
        "under this family and link, rows far from their fitted mean leave it unmeasured."
    )
    assert np.all(found[-1].gap_var > found[-1].free_var)


@pytest.mark.parametrize(("family", "drop"), [("gaussian", 0.0), ("gaussian", 4.0), ("gamma", 0.8)])
def test_a_curve_held_by_its_binding_constraints_moves_only_along_their_face(
    monkeypatch, family, drop
):
    """An increasing curve over falling bands: its constraints bind on all of it, or part.

    Held flat, the curve does not move with the response at all; subtracting its
    unconstrained influence halves the end bands' gap variance and falsely flags both.
    Refit differences in each band's total check the active-face linearisation while the face
    holds: central differences for Gamma/log (observed curvature) and one-sided differences
    for Gaussian, whose fit is linear in the response on a fixed face.
    """
    found = _captured_gaps(monkeypatch)
    bands = TWELVE[:6]
    k = np.repeat(np.arange(6), 15)
    if family == "gaussian":
        noise = np.random.default_rng(3).normal(0.0, 1.0, k.size)
        noise -= np.bincount(k, noise)[k] / 15
        y = 20.0 + (-0.1 * k if drop == 0.0 else 1.2 * k - drop * (k >= 3)) + noise
    else:
        jitter = np.random.default_rng(5).gamma(4.0, 0.25, k.size)
        y = np.exp(1.0 + 0.35 * k - drop * (k >= 3)) * jitter / (np.bincount(k, jitter)[k] / 15)
    link = "identity" if family == "gaussian" else "log"
    X = pd.DataFrame({"band": np.array(bands)[k]})

    def compared(y):
        band = OrderedCategorical(
            order=bands,
            basis=Spline(kind="bs", n_knots=4, constraint=Constraint.fit.increasing),
        )
        model = SuperGLM(
            family=family, link=link, features={"band": band}, spline_penalty=1.0, tol=1e-12
        ).fit(X, y)
        free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
        group = model._groups[0]
        theta = model.result.beta[group.start : group.end]
        binding = group.constraints.A @ theta - group.constraints.b <= 1e-9
        return free, found[-1], binding

    free, gaps, binding = compared(y)
    assert binding.any() and binding.all() == (drop == 0.0)
    if drop == 0.0:
        # Flat on noise alone; over a drop the constraint does hold levels off their data.
        assert free["flagged"] == []
    totals = np.bincount(k, y)
    h = 1e-3
    jacobian = np.empty((6, 6))
    for j in range(6):
        step = np.where(k == j, h * y / totals[j], 0.0)
        _, up, up_binding = compared(y + step)
        down, down_binding = gaps, binding
        if family == "gamma":
            _, down, down_binding = compared(y - step)
        assert np.array_equal(up_binding, binding) and np.array_equal(down_binding, binding)
        width = h if family == "gaussian" else 2 * h
        jacobian[:, j] = ((up.free - up.curve) - (down.free - down.curve)) / width
    # A band total varies as phi V(mu) times its 15 rows under the free fit,
    # here refitted on its own.
    free_fit = SuperGLM(family=family, link=link, features={"band": Categorical()}, tol=1e-12).fit(
        X, y
    )
    mu = totals / 15
    variance = free_fit.result.phi * 15 * free_fit._distribution.variance(mu)
    # Measured at h = 1e-3, tol = 1e-12: Gaussian agrees to 1e-10, the fit
    # being linear within its face; Gamma/log to 5e-7. 1e-5 sits above both
    # and far below the defect, a factor of 2.
    np.testing.assert_allclose(gaps.gap_var, (jacobian**2) @ variance, rtol=1e-5)


@pytest.mark.parametrize("family", ["gamma", "poisson"])
@pytest.mark.parametrize("kind", ["bs", "cr"])
def test_a_curve_held_flat_beside_a_fitted_term_adds_nothing_to_a_gap(monkeypatch, family, kind):
    """An increasing curve over falling bands beside a fitted term.

    Held flat, the curve's coefficients sit at the other term's round-off,
    which each row's own scale read as free slopes on most of its rows, so
    the curve kept a pull. Its rows are now the ones the fit holds, and each
    gap's variance is the one with the curve taken as fixed, to the
    restriction's relative accuracy of 1e-6. The Gamma/log fit takes the
    observed curvature and the rows it recorded. The Poisson fit loads as a
    model pickled before fits recorded them does, and the editor reads its
    rows. The ``cr`` curve has seven rows over six active columns. Mutation:
    the per-row reading moves a gap's variance by up to 94%; indexing the
    pivots past the QR's diagonal raises on ``cr``; and telling a 0.41 record
    by a missing face entry, which a real load fills, holds nothing on the
    Poisson cases.
    """
    bands = TWELVE[:8]
    rng = np.random.default_rng(5)
    k = np.repeat(np.arange(8), 30)
    z = rng.uniform(0.0, 1.0, k.size)
    mean = np.exp(1.0 - 0.1 * k + 2.0 * z)
    y = mean * rng.gamma(4.0, 0.25, k.size) if family == "gamma" else rng.poisson(mean)
    X = pd.DataFrame({"band": np.array(bands)[k], "z": z})
    band = OrderedCategorical(
        order=bands, basis=Spline(kind=kind, n_knots=4, constraint=Constraint.fit.increasing)
    )
    model = SuperGLM(
        family=family,
        link="log",
        features={"band": band, "z": Numeric()},
        spline_penalty=1.0,
        tol=1e-12,
    ).fit(X, y)
    group, solver = model._groups[0], model._solver_pirls_result()
    assert not np.any(solver.rank_info.face[group.start : group.end])
    if family == "poisson":
        # a record from before the face fields, published as a fit's result
        # is, through a pickle: the load fills the fields with their defaults
        unrecorded = object.__new__(type(solver.rank_info))
        unrecorded.__dict__.update(
            {key: value for key, value in vars(solver.rank_info).items() if "face" not in key}
        )
        result = dataclasses.replace(solver, rank_info=unrecorded)
        result._publish()
        model._solver_result = result
        model.__dict__.pop("_coef_covariance", None)
        model = pickle.loads(pickle.dumps(model))
        assert model._solver_pirls_result().rank_info.face_rows is None
    found = _captured_gaps(monkeypatch)
    free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    monkeypatch.setattr(free_levels_module, "_ordered_contrasts", lambda *args: None)
    free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    held, fixed = found
    np.testing.assert_allclose(held.gap_var, fixed.gap_var, rtol=1e-6)


def test_a_curve_whose_rows_the_fit_does_not_hold_moves_with_its_whole_influence(monkeypatch):
    """A free increasing curve beside a term contributing 1e11, Gaussian.

    Its smallest slack, 0.056, is below 1e-12 of that contribution, so the
    fit's reading would count its rows as binding; the QP never held them and
    the fit recorded no face, so the editor holds none. Mutation: reading
    every row as the fit reads its active set raised the first gap's
    variance from 6.1e-7 to 1.1e-5 and dropped both flags.
    """
    bands = TWELVE[:8]
    k = np.repeat(np.arange(8), 30)
    z = np.tile(np.linspace(-1.0, 1.0, 30), 8)
    noise = np.random.default_rng(5).normal(0.0, 0.02, k.size)
    y = 1e11 * z + 0.1 * k + noise + 0.05 * (k == 0)
    X = pd.DataFrame({"band": np.array(bands)[k], "z": z})
    band = OrderedCategorical(
        order=bands, basis=Spline(kind="bs", n_knots=4, constraint=Constraint.fit.increasing)
    )
    model = SuperGLM(
        family="gaussian", features={"band": band, "z": Numeric()}, spline_penalty=1.0, tol=1e-12
    ).fit(X, y)
    assert model._solver_pirls_result().rank_info.face is None
    found = _captured_gaps(monkeypatch)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    monkeypatch.setattr(free_levels_module, "_on_binding_face", lambda m, a, apply, *rest: apply)
    whole = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    np.testing.assert_array_equal(found[0].gap_var, found[1].gap_var)
    assert free["flagged"] == whole["flagged"] != []


def _restriction_case(case):
    """Rows, the QP's active rows, coefficients, F, a probe, and ``c' move(c)``, None for the fit's face."""
    width = {"slack-row-near-the-face": 10, "nearly-dependent-rows": 100}.get(case, 2)
    A, f = np.zeros((2, width)), np.ones(width)
    active, beta, c, expected = [0, 1], np.zeros(width), np.zeros(width), 0.0
    if case == "slack-row-near-the-face":
        A[:, 0], A[1, 1], beta[1], f[1], c[1], active, expected = (
            1,
            1e-14,
            1e14,
            1e28,
            1e-14,
            [0],
            1,
        )
    elif case == "row-in-small-units":
        A[0, :] = 1.0, 1e-16
        f[1], c[1], active, expected = 1e32, 1e-16, [0], 0.5
    elif case == "row-in-small-units-leading":
        A[0, :] = 1e-16, 1.0
        f[0], c[0], active, expected = 1e32, 1e-16, [0], 0.5
    elif case == "rows-redundant-in-the-curvature-metric":  # rank 2; e0 held, e2 free
        A = np.array([[0.9, 0.9, 0, 0], [0.9, -0.9, 0, 0], [1e6, 0, 0, 0], [0, 1.0, 0, 0]])
        active, beta, f = [0, 1, 2, 3], np.zeros(4), np.array([1.0, 1e12, 1.0, 1.0])
        c, expected = np.array([1.0, 0.0, 1.0, 0.0]), 1.0
    elif case == "rows-in-micro-units":  # both bind; the face leaves e2 free
        A, f = np.array([[1.0, 0.0, 0.0], [1e-6, 1e-6, 0.0]]), np.array([1.0, 1e12, 1.0])
        beta, c = np.zeros(3), np.array([0.0, 1e-6, 0.0])
    elif case == "rows-in-other-units":
        A[0, 0], A[1, 1], f[1], c[1] = 1.0, 1e-6, 1e12, 1e-6
    elif case == "restriction-near-underflow":
        A[0, 0], f[:], c[0], active = 1.0, 2e-308, 1.0, [0]
    elif case == "restriction-near-underflow-correlated":  # the fit holds e0 + e1
        A[0, :], active, c[0], expected = 1.0, [0], 1.0, None
        f = np.linalg.inv(np.array([[1.0, 0.9], [0.9, 1.0]])) * 1e-308
    elif case == "rows-parallel-to-rounding-under-unit-curvature":  # the fit holds both
        A[:, 0], A[1, 1], c[1], expected = 1.0, 1e-10, 1.0, None
    elif case == "nearly-dependent-rows":  # e0 and e0 + 1.5e-15 e1, which the fit holds both of
        A[:, 0], A[1, 1], f[1], c[1] = 1.0, 1.5e-15, 1.5e-15**-2, 1.0
    else:  # rows-equal-to-rounding: the fit holds e0 alone
        d = 2.0**-51
        A = np.array([[1.0, d, 0.0], [2.0, 0.0, 0.0], [1.0, -d, 0.0]])
        f, c, active, beta = (
            np.array([1.0, 2.0**96, 1.0]),
            np.array([0.0, 2.0**-48, 0.0]),
            [0, 1, 2],
            np.zeros(3),
        )
        expected = 1.0  # on the fit's recorded face
    return A, active, beta, f if f.ndim == 2 else np.diag(f), c, expected


@pytest.mark.parametrize(
    "case",
    [
        "slack-row-near-the-face",
        "row-in-small-units",
        "row-in-small-units-leading",
        "rows-in-other-units",
        "rows-in-micro-units",
        "restriction-near-underflow",
        "nearly-dependent-rows",
        "rows-redundant-in-the-curvature-metric",
        "restriction-near-underflow-correlated",
        "rows-parallel-to-rounding-under-unit-curvature",
        "rows-equal-to-rounding",
    ],
)
def test_the_editor_holds_the_rows_the_fit_held_in_their_own_units(case):
    """An independent set of the rows a fit records holding, in their own units, is the restriction.

    Each case is a defect an earlier form of the restriction had, with
    ``c' move(c)`` checked against its value on the face to 1e-6 of
    ``c' F c``, the restriction's relative accuracy:

    - ``slack-row-near-the-face``: rows ``e0`` and ``e0 + 1e-14 e1`` beside a
      coefficient of 1e14 along ``e1``. The QP held ``e0``; the second row has
      slack 1. A cut on its share of the face (1e-14) held it too and took
      ``e1``'s response (03ab16f5).
    - ``row-in-small-units`` and ``-leading``: one row ``[1, 1e-16]``, or
      ``[1e-16, 1]``, under a curvature of 1e32 on its small column. An SVD
      of the face basis (3f622ba9), or of the rows (d9fcbe4d), loses the small
      entry, and ``c' move(c)`` read 1 against 0.5.
    - ``rows-in-other-units``: rows ``diag(1, 1e-6)``, ``F = diag(1, 1e12)``.
      Each row scaled to a unit largest entry left ``R F R'`` a condition near
      1e12, so the restriction was refused (66ebf657).
    - ``rows-in-micro-units``: rows ``[1, 0, 0]`` and ``[1e-6, 1e-6, 0]``
      under ``F = diag(1, 1e12, 1)``. Rotated to their singular vectors
      (d9fcbe4d), the restriction's condition was near 5e11 even after
      equilibration, and it was refused.
    - ``rows-redundant-in-the-curvature-metric``: four rows of rank 2 under
      ``F = diag(1, 1e12, 1, 1)``. A pivoted QR of the rows kept two that are
      nearly parallel in F's metric, and the restriction was refused; scaling
      two inequalities by 1.2 made it succeed (8794e05e).
    - ``restriction-near-underflow-correlated``: one row ``[1, 1]`` under a
      correlated F near 1e-308. The rank taken on the equilibrated rows
      overflowed their squared norms, read 0, and raised (1021ce9a). Checked
      against the fit's recorded face.
    - ``rows-parallel-to-rounding-under-unit-curvature``: ``e0`` and
      ``e0 + 1e-10 e1`` under ``F = I``, which the fit holds both of. The
      restriction may be refused, but must not keep one row and publish
      ``e1``'s whole variance, which a rank from the pivoting would.
    - ``restriction-near-underflow``: one row under ``F = 2e-308``. The
      inverse of the unscaled ``R F R'`` overflowed to inf (66ebf657).
    - ``nearly-dependent-rows``: ``e0`` and ``e0 + 1.5e-15 e1`` beside 98 other
      columns. The fit's rank rule holds both, but a pivot cut scaled by the
      model's width dropped the second and freed ``e1`` (66ebf657).
    - ``rows-equal-to-rounding`` (#541):
      rows ``[1, ±d, 0]`` and ``[2, 0, 0]`` with ``d = 2**-51``, under
      ``F = diag(1, 2**96, 1)``. The fit holds only ``e0``, leaving a variance
      of 1 for the contrast along ``e1``. Without projection off the recorded
      free subspace, keeping a slanted row would yield 64/65.
    """
    from types import SimpleNamespace

    from superglm.solvers.irls_direct import _active_face_basis, _binding_rows
    from superglm.types import GroupSlice, LinearConstraintSet

    A, active, beta, F, c, expected = _restriction_case(case)
    width, b = A.shape[1], np.zeros(A.shape[0])
    # recorded as the fit records them: the binding rows of its active set
    face_rows = _binding_rows(A[active], b[active], beta, np.ones(width))
    record = SimpleNamespace(face=_active_face_basis(face_rows), face_rows=face_rows)
    if case == "nearly-dependent-rows":
        assert record.face.shape[1] == width - 2
    if case == "rows-equal-to-rounding":
        assert record.face.shape[1] == width - 1  # the fit's rule holds one direction
    group = GroupSlice(name="t", start=0, end=width, constraints=LinearConstraintSet(A, b))
    model = SimpleNamespace(
        _groups=[group],
        result=SimpleNamespace(beta=beta),
        _solver_pirls_result=lambda: SimpleNamespace(rank_info=record),
    )
    move = free_levels_module._on_binding_face(
        model, [group], lambda v: F @ v, SimpleNamespace(p=width), None
    )
    if case == "rows-parallel-to-rounding-under-unit-curvature" and move is None:
        return  # refused as unmeasured: a condition near 1e20 cannot resolve it
    assert move is not None
    if expected is None:
        face = record.face
        expected = c @ face @ np.linalg.solve(face.T @ np.linalg.solve(F, face), face.T @ c)
    moved = c @ move(c)
    assert np.isfinite(moved)
    tolerance = 1e-6 * float(c @ F @ c)
    assert abs(moved - expected) <= tolerance


def test_free_levels_judge_no_level_when_a_fit_stops_before_converging():
    """Bands a million times apart, five iterations: the free refit stops unconverged.

    Its unfinished values were judged as estimates, and every band flagged.
    """
    means = np.array([1e-6, 1e6, 1e-6, 1e6, 1e-6, 1e6, 1e6, 1e-6, 1e6, 1e-6, 1e6, 1e-6])
    k = np.repeat(np.arange(12), 50)
    y = means[k]
    X = pd.DataFrame({"band": np.array(TWELVE)[k]})
    model = SuperGLM(
        family="poisson",
        features={"band": OrderedCategorical(order=TWELVE, basis=Polynomial(powers=[1]))},
        max_iter=5,
        tol=1e-8,
    ).fit(X, y)
    assert model.result.converged
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["flagged"] == []
    # The intervals keep the Sidak cut for the twelve levels that would be judged.
    assert free["z"] == pytest.approx(norm.ppf(0.5 + 0.5 * 0.95 ** (1 / 12)), rel=1e-12)
    assert free["notice"] == (
        "The free fit stopped before it converged, so no level is judged: raise the model's "
        "max_iter to compare."
    )


@pytest.mark.parametrize("family", ["gamma", "tweedie"])
def test_the_generic_observed_rows_are_the_library_kernels_where_it_declares_them(family):
    """``alpha W`` with ``g''/g' = -h''/h'^2``, against the kernels the solver iterates on."""
    declared, _link, sampled = _FAMILIES[family]
    rng = np.random.default_rng(11)
    k = np.repeat(np.arange(12), 50)
    mu = np.exp(0.1 * k)
    w = rng.uniform(0.5, 1.5, k.size)
    y = sampled(rng, w, mu)
    X = pd.DataFrame({"band": np.array(TWELVE)[k]})
    model = SuperGLM(
        family=declared(),
        link="log",
        features={"band": OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
    ).fit(X, y, sample_weight=w)
    fitted = model.predict(X)
    eta = np.log(fitted)
    distribution, link = model._distribution, model._link
    fisher = fisher_working_weights(
        distribution=distribution, link=link, mu=fitted, eta=eta, sample_weight=w
    )
    generic = free_levels_module._observed_rows(distribution, link, y, eta, fisher)
    kernel = coefficient_working_rows(
        distribution=distribution,
        link=link,
        y=y,
        mu=fitted,
        eta=eta,
        sample_weight=w,
        prefer_observed=True,
    ).weights
    # alpha = 1 + (y - mu)(p - 1)/mu, each side a few roundings of terms no
    # larger than W (1 + |y - mu| (p - 1)/mu).
    u = np.finfo(np.float64).eps / 2
    p = 2.0 if family == "gamma" else 1.5
    scale = fisher * (1.0 + np.abs(y - fitted) * (p - 1.0) / fitted)
    assert np.all(np.abs(generic - kernel) <= 16 * u * scale)


def test_a_logit_row_past_the_binomial_clip_is_still_canonical():
    """At eta = -17 the binomial clips the mean to 1e-7, while expit(eta) is 4.1e-8.

    Read at the clipped mean, V'/V no longer cancelled the link's own term,
    so a logit fit left its covariance for the dense rebuild, or fell back
    to the bound as if the pair were not canonical.
    """
    eta = np.array([-17.0, 0.3, 17.0])
    fisher = np.array([4.1e-8, 0.24, 4.1e-8])
    rows = free_levels_module._observed_rows(
        Binomial(), LogitLink(), np.array([1.0, 0.0, 0.0]), eta, fisher
    )
    assert rows is fisher


def test_a_probit_row_past_the_binomial_clip_takes_fishers_curvature():
    """Past the clip the fit's weight is formed at the clipped mean, 1 - 1e-7.

    Alpha formed at the link's own mean multiplied it, a curvature neither the
    likelihood's nor the solver's, and past eta = 8.25, where Phi(eta) rounds to
    1, the comparison went unmeasured for every level. Such a row now keeps
    Fisher's curvature, as the fit's covariance does. A row inside the clip, at
    eta = 4 with y = 0, keeps its observed curvature, checked against the
    complement Phi's own tail gives.
    """
    link, family = ProbitLink(), Binomial()
    eta = np.array([0.3, 4.0, 6.0, 7.3, 10.0])
    y = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    fisher = fisher_working_weights(
        distribution=family,
        link=link,
        mu=clip_mu(link.inverse(eta), family),
        eta=eta,
        sample_weight=np.ones(eta.size),
    )
    rows = free_levels_module._observed_rows(family, link, y, eta, fisher)
    assert rows is not None
    alpha = rows / fisher
    np.testing.assert_array_equal(alpha[2:], [1.0, 1.0, 1.0])
    mean, tail = norm.cdf(4.0), norm.sf(4.0)
    exact = 1.0 - mean * ((1.0 - 2.0 * mean) / (mean * tail) + 4.0 / norm.pdf(4.0))
    # 1 - Phi(4) is formed by cancellation, to a relative u / sf, and the
    # bracket's two terms agree to 1/eta^2, which magnifies it eta^2-fold.
    u = np.finfo(np.float64).eps / 2
    assert alpha[1] > 1.0
    assert abs(alpha[1] - exact) <= 4 * 16 * u / tail * abs(exact)


def test_a_flat_curve_beside_a_band_of_almost_no_weight_flags_nothing():
    """A flat increasing curve over a band of weight 1e-16.

    That band leaves the fit a direction of nearly no information that the
    binding rows cross, and R F R' a condition near 1e16: its default
    pseudo-inverse dropped binding directions, gave the flat curve a pull,
    and flagged two bands.  The fit's covariance is now its face's, formed on
    the null space of the binding rows (``RankInfo.augmented_inverse``)
    without solving with R F R', so the flat curve has no pull and the
    comparison is measured.
    """
    bands = TWELVE[:8]
    k = np.repeat(np.arange(8), 30)
    noise = np.random.default_rng(3).normal(0.0, 1.0, k.size)
    noise -= np.bincount(k, noise)[k] / 30
    y = 20.0 - 0.1 * k + noise
    w = np.where(k == 7, 1e-16, 1.0)
    X = pd.DataFrame({"band": np.array(bands)[k]})
    band = OrderedCategorical(
        order=bands, basis=Spline(kind="bs", n_knots=4, constraint=Constraint.fit.increasing)
    )
    model = SuperGLM(family="gaussian", features={"band": band}, spline_penalty=0.0, tol=1e-12).fit(
        X, y, sample_weight=w
    )
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y, w)), "band")
    assert free["flagged"] == []
    assert free["notice"] is None


def test_fits_on_partly_shared_rows_are_judged_on_a_bound_for_any_correlation(monkeypatch):
    """Two Gaussian fits sharing four rows, the other term's column flipped on the rest.

    Shared rows need not make the two fits correlate positively: here the sum
    of the two fits' variances, 0.1298, fell below the exact gap variance and
    flagged both levels at z 2.19 against 2.24.
    """
    found = _captured_gaps(monkeypatch)
    shared_k = np.array([-0.5, -0.5, 0.5, 0.5])
    shared_x = np.array([-1.0, 1.0, -1.0, 1.0])
    own_k = np.repeat([-0.5, 0.5], 20)

    def frame(sign):
        k = np.concatenate([shared_k, own_k])
        x = np.concatenate([shared_x, sign * own_k])
        noise = np.concatenate([1.2 * shared_x, np.tile([-1.0, 1.0], 20)])
        X = pd.DataFrame({"band": np.where(k < 0, "A", "B"), "x": x})
        return X, 10.0 + 0.2 * k + 0.3 * x + noise

    def features():
        return {
            "band": OrderedCategorical(order=["A", "B"], basis=Polynomial(powers=[1])),
            "x": Numeric(),
        }

    (X_curve, y_curve), (X_free, y_free) = frame(1.0), frame(-1.0)
    model = SuperGLM(family="gaussian", features=features()).fit(X_curve, y_curve)
    free = free_level_comparison(
        EditorSession.from_model(model, train_data=(X_free, y_free)), "band"
    )
    assert free["flagged"] == []

    def design(X):
        return np.column_stack([np.ones(len(X)), X["band"] == "B", X["x"]]).astype(float)

    def coefficient_b(X):
        """Row of the least-squares map from the response to the B coefficient."""
        return np.linalg.solve(design(X).T @ design(X), design(X).T)[1]

    # Both fits are least squares, and the two levels weigh alike, so each
    # level's centred gap is half the difference of the two B coefficients:
    # linear in the 84 distinct observations, the four shared ones read by both.
    a_free, a_curve = coefficient_b(X_free), coefficient_b(X_curve)
    moved = np.concatenate([a_free[:4] - a_curve[:4], a_free[4:], -a_curve[4:]])
    residual = y_free - design(X_free) @ np.linalg.lstsq(design(X_free), y_free, rcond=None)[0]
    sigma2 = residual @ residual / (len(y_free) - 3)
    exact = 0.25 * sigma2 * float(moved @ moved)
    assert np.all(found[-1].gap_var >= exact)


def test_a_free_term_a_custom_penalty_removes_is_drawn_unjudged():
    """A penalty with no feature list cannot be lifted, and here it selects the free term out."""

    class Custom:
        def __init__(self, lambda1):
            self._inner = GroupLasso(lambda1=lambda1)
            self.lambda1 = lambda1
            self.flavor = None

        def prox(self, *args, **kwargs):
            return self._inner.prox(*args, **kwargs)

        def prox_group(self, *args, **kwargs):
            return self._inner.prox_group(*args, **kwargs)

        def eval(self, *args, **kwargs):
            return self._inner.eval(*args, **kwargs)

    k = np.repeat(np.arange(12), 100)
    y = np.random.default_rng(9).poisson(0.5, k.size).astype(float)
    X = pd.DataFrame({"band": np.array(TWELVE)[k]})
    model = SuperGLM(
        family="poisson",
        features={"band": OrderedCategorical(order=TWELVE, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
        penalty=Custom(1000.0),
    ).fit(X, y)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["shrunk"] is True
    assert free["flagged"] == []
    assert free["notice"] == (
        "The model's penalty removes 'band' from the free fit, so its levels are drawn flat and "
        "no level is judged."
    )


def test_free_levels_hold_their_intervals_whatever_the_weights_size():
    """Gamma/log on means near 1e-30 under weights of 1e280: products of the two overflowed."""
    k = np.repeat(np.arange(12), 50)
    jitter = np.random.default_rng(8).gamma(3.0, 1.0 / 3.0, k.size)
    jitter /= np.bincount(k, jitter)[k] / 50
    y = 1e-30 * np.exp(0.05 * k + 0.8 * (k == 5)) * jitter
    X = pd.DataFrame({"band": np.array(TWELVE)[k]})
    compared = []
    for weight in (1.0, 1e280):
        w = np.full(k.size, weight)
        model = SuperGLM(
            family="gamma",
            link="log",
            features={"band": OrderedCategorical(order=TWELVE, basis=Polynomial(powers=[1]))},
            direct_solve="qr",
        ).fit(X, y, sample_weight=w)
        compared.append(
            free_level_comparison(EditorSession.from_model(model, train_data=(X, y, w)), "band")
        )
    json.dumps(compared[1], allow_nan=False)
    assert compared[1]["flagged"] == compared[0]["flagged"] == ["B05"]
    # Scaling every prior weight by one factor scales the dispersion with it,
    # and leaves each interval where it was. 1e280 is no power of two, so each
    # weight rounds once, by u; the straight-line term keeps the fits' error
    # within a small multiple of that, and 1e-9 leaves room for a condition
    # number near 1e6.
    for end in ("lower", "upper"):
        np.testing.assert_allclose(compared[1][end], compared[0][end], rtol=1e-9)


@pytest.mark.parametrize("collapse", [False, True])
def test_a_level_put_back_beside_an_equal_value_keeps_its_place(collapse):
    """B05 and B06 share a value: put back last, B05 sorted after B06.

    The two orders predict alike, but B04 and B05 were no longer adjacent to
    collapse, and the exported structure no longer matched the declaration.
    A collapse made while B05 is special lists it last in its grouping too.
    """
    X, y, _k = _gaussian(1)
    values = {level: i / 11 for i, level in enumerate(TWELVE)}
    values["B06"] = values["B05"]
    model = SuperGLM(
        family="gaussian",
        features={"band": OrderedCategorical(values=values, basis=Spline(kind="ps", n_knots=6))},
        spline_penalty=20.0,
    ).fit(X, y)
    session = EditorSession.from_model(model, train_data=(X, y))
    session.replace_with_special_levels("band", ["B05"])
    if collapse:
        session.stage_structural("collapse", "band", {"levels": ["B00", "B01"]})
        session.refit_pending()
    session.replace_with_special_levels("band", ["B05"], special=False)
    spec = session.model._specs["band"]
    assert full_level_order(spec) == TWELVE
    smooth = [str(level) for level in spec._smooth_levels]
    assert smooth[smooth.index("B05") + 1] == "B06"
    session.stage_structural("collapse", "band", {"levels": ["B04", "B05"]})


def _twelve_bands(retain_fit_state: bool = True, **declared):
    X, y, _k = _gaussian(0)
    band = OrderedCategorical(basis=Spline(kind="ps", n_knots=6), **declared)
    model = SuperGLM(
        family="gaussian",
        features={"band": band},
        spline_penalty=20.0,
        retain_fit_state=retain_fit_state,
    )
    return model, X, y


def test_free_levels_compare_a_term_whose_reference_has_no_rows():
    """The categorical took the reference B11, which the rows do not hold, and refused to fit."""
    model, X, y = _twelve_bands(order=TWELVE, base="B11")
    held = X["band"] != "B11"
    X, y = X[held], y[held.to_numpy()]
    model.fit(X, y)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["levels"] == TWELVE[:11]


def test_free_levels_give_each_text_of_the_column_its_level():
    """An object column of 1 and 1.0: one value to a hash, two texts to the categorical."""
    model, X, y = _twelve_bands(order=list(range(1, 13)))
    k = np.repeat(np.arange(12), 50)
    column = [int(v + 1) if i % 2 else float(v + 1) for i, v in enumerate(k)]
    X = pd.DataFrame({"band": pd.Series(column, dtype=object)})
    assert {type(value) for value in X["band"]} == {int, float}
    model.fit(X, y)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["levels"] == [str(level) for level in range(1, 13)]


def test_free_levels_without_a_fitted_design_say_they_bound_the_gap():
    model, X, y = _twelve_bands(retain_fit_state=False, order=TWELVE)
    model.fit(X, y)
    free = free_level_comparison(EditorSession.from_model(model, train_data=(X, y)), "band")
    assert free["levels"] == TWELVE
    assert free["notice"] == (
        "Each interval allows for any correlation between the curve and the free estimate, "
        "without the curve's pull toward the level: "
        "the model keeps no fitted design to measure it. Refit it with retain_fit_state=True to "
        "include it."
    )
