"""Editor structural steps: one stack, set reference, shaped ranges, revert."""

from __future__ import annotations

import gc
import io
import json
import pickle
import re
import urllib.error
import urllib.request
import warnings
import weakref
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from superglm import (
    Categorical,
    Constraint,
    Numeric,
    OrderedCategorical,
    Piecewise,
    Polynomial,
    RandomEffect,
    Spline,
    Structure,
    SuperGLM,
    collapse_levels,
    read_structure,
)
from superglm.editor import EditorSession
from superglm.editor import session as session_module
from superglm.editor.errors import EditorTypeError, EditorValueError
from superglm.editor.payloads import session_payload, timeline_payload, undo_redo_payload
from superglm.editor.shapes import EDITOR_CHOSEN_SHAPE_ATTRIBUTE, _numeric_edges, snap_edge
from superglm.editor.staging import _SHAPE_REFUSED, _STRETCH_REFUSED
from superglm.editor.summaries import summary_payload
from superglm.editor.widget import EditorWidget
from superglm.export.summary import build_summary_export_payload
from superglm.features.rebuild import current_ranges
from superglm.features.spline import _SplineBase
from tests.test_editor import (
    _editor_token_header,
    _post_json,
    _post_refit_at_once,
    _refit_at_once,
)

pytestmark = pytest.mark.usefixtures("pooled_editor_server", "compact_editor_sessions")


@pytest.fixture(scope="module")
def region_model():
    rng = np.random.default_rng(20260924)
    region = rng.choice(["A", "B", "C", "D"], 240, p=[0.3, 0.3, 0.2, 0.2])
    x = rng.uniform(0.0, 10.0, 240)
    effects = {"A": 0.0, "B": 0.15, "C": 0.2, "D": -0.1}
    y = 0.4 + np.array([effects[r] for r in region]) + 0.05 * x + rng.normal(0.0, 0.05, 240)
    X = pd.DataFrame({"region": region, "x": x})
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={"region": Categorical(base="first"), "x": Spline(kind="ps", n_knots=6)},
    )
    model.fit(X, y)
    return model, X


def test_every_structural_step_pushes_one_restorable_entry(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region"])
    opened = session.model

    session.select_levels("region", ["B", "C"])
    collapsed = session.replace_with_collapsed_levels("region", method="fit")
    assert [s.operation for s in session.structure_history] == ["collapse_levels"]
    assert session.structure_history[-1].state.model is opened
    assert session.structure_history[-1].label == "collapse B + C in region"

    session.select_levels("region", ["B", "C"])
    session.replace_with_ungrouped_levels("region", method="fit")
    # The ungroup removes the last group, so the pre-collapse fit is reused ...
    assert session.model is opened
    # ... but it is still a step of its own: Undo takes it back.
    assert [s.operation for s in session.structure_history] == [
        "collapse_levels",
        "ungroup_levels",
    ]
    assert session.structure_history[-1].label == "ungroup B, C in region"
    assert session.undo().model is collapsed
    assert session.undo().model is opened
    assert session.structure_history == []


def test_a_reset_after_undoing_a_step_ends_the_steps_redo(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region"])
    session.select_levels("region", ["B"])
    session.shift("region", 0.1)
    session.select_levels("region", ["B", "C"])
    session.replace_with_collapsed_levels("region", method="fit")
    session.undo()
    assert session.model is model and session.structure_redo

    session.clear_selection("region")
    session.reset("region")
    session.redo()

    assert session.model is model
    np.testing.assert_array_equal(
        session.terms["region"].edited_log_effect, session.terms["region"].original_log_effect
    )


def test_state_names_what_undo_and_redo_would_take(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region"])
    widget = EditorWidget(session)
    try:
        assert widget._state()["undo_redo"] == {"undo": None, "redo": None}
        session.select_levels("region", ["B", "C"])
        envelope = _refit_at_once(widget, "collapse", "region")
        assert envelope["state"]["undo_redo"] == {"undo": "collapse B + C in region", "redo": None}
        # An edit after the step is what Undo takes first.
        widget._select("region", [0])
        widget._operate("shift_up")
        assert widget._state()["undo_redo"]["undo"] == "shift region"
        widget._operate("undo")
        assert widget._state()["undo_redo"] == {
            "undo": "collapse B + C in region",
            "redo": "shift region",
        }
        undone = widget._operate("undo")
        assert undone["undo_redo"] == {"undo": None, "redo": "collapse B + C in region"}
        assert session.model is model
    finally:
        widget.close()


def test_state_says_when_the_in_force_model_is_not_the_opened_one(region_model, monkeypatch):
    model, _ = region_model

    def fit_instead_of_profiling(self, X, y, sample_weight=None, offset=None, **kwargs):
        self.fit(X, y, sample_weight=sample_weight, offset=offset)

    monkeypatch.setattr(type(model), "estimate_p", fit_instead_of_profiling)
    session = EditorSession.from_model(model, terms=["region"])
    widget = EditorWidget(session)
    try:
        assert widget._state()["in_force_is_original"] is True
        session.reprofile_distribution("tweedie_p")
        state = widget._state()
        # A re-profile replaces the in-force model and clears both histories:
        # only this fact leaves Revert something to do.
        assert state["undo_redo"] == {"undo": None, "redo": None}
        assert state["timeline"] == [{"kind": "marker"}]
        assert state["in_force_is_original"] is False
        assert widget._revert_to_original()["state"]["in_force_is_original"] is True
    finally:
        widget.close()


def test_offset_refit_summary_goes_unavailable_after_a_notebook_side_edit(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    widget = EditorWidget(session)
    try:
        session.select_indices("x", [3, 4])
        session.shift("x", 0.1)
        assert widget._refit_offset("fit")["available"] is True
        session.shift("x", 0.1)  # made in the notebook: never passes through the widget
        assert widget._summary("refit")["available"] is False
    finally:
        widget.close()


def test_set_reference_keeps_predictions_and_puts_the_level_at_one(region_model):
    model, X = region_model
    session = EditorSession.from_model(model, terms=["region"])
    before = session.model.predict(X)
    session.replace_with_reference_level("region", "C", method="fit")
    region = session.terms["region"]
    assert region.relativity[region.levels.index("C")] == 1.0
    # An unpenalized factor's reference is a reparametrisation: the optimum is
    # unchanged, so predictions agree to the refit's own convergence tolerance.
    np.testing.assert_allclose(session.model.predict(X), before, rtol=10 * model._tol)


def test_set_reference_on_an_ordered_smooth_keeps_predictions():
    rng = np.random.default_rng(20260925)
    bands = [f"B{i}" for i in range(1, 9)]
    band = rng.choice(bands, 240)
    y = 0.3 + 0.05 * np.array([bands.index(b) for b in band]) + rng.normal(0.0, 0.05, 240)
    X = pd.DataFrame({"band": band})
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={
            "band": OrderedCategorical(order=bands, basis=Spline(kind="ps", k=5), base="first")
        },
    )
    model.fit(X, y)
    session = EditorSession.from_model(model, terms=["band"])
    before = session.model.predict(X)
    session.replace_with_reference_level("band", "B5", method="fit")
    # Holds because the constant lies in the smoothing penalty's null space
    # (spec §3.4). If this fails, stop and report; do not loosen the tolerance.
    np.testing.assert_allclose(session.model.predict(X), before, rtol=10 * model._tol)


def test_set_reference_changes_the_fit_under_a_selection_penalty(region_model):
    _, X = region_model
    y = region_model[0]._fit_y_ref
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.5,
        features={"region": Categorical(base="first"), "x": Numeric()},
    )
    model.fit(X, y)
    session = EditorSession.from_model(model, terms=["region"])
    # The factor must survive the penalty, or both fits agree trivially. If it
    # is zeroed, lower selection_penalty until it is active; never assert on a
    # dropped factor. The reference-dependence is first order in the penalty,
    # so a penalty much weaker than this falls under the threshold below.
    assert np.ptp(session.terms["region"].original_log_effect) > 0
    before = session.model.predict(X)
    session.replace_with_reference_level("region", "C", method="fit")
    # The hover text says the fit changes here; this pins that it is true.
    assert np.max(np.abs(session.model.predict(X) - before)) > 1e3 * model._tol


def test_unseen_levels_rated_at_the_reference_move_with_it():
    rng = np.random.default_rng(20260930)
    region = rng.choice(["A", "B", "C"], 200)
    y = 0.4 + 0.2 * (region == "C") + rng.normal(0.0, 0.05, 200)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"region": Categorical(base="first", unseen="base")},
    )
    model.fit(pd.DataFrame({"region": region}), y)
    session = EditorSession.from_model(model, terms=["region"])
    unseen = pd.DataFrame({"region": ["Z"]})
    with pytest.warns(UserWarning, match="unseen at fit"):
        before = session.model.predict(unseen)
    session.replace_with_reference_level("region", "C", method="fit")
    with pytest.warns(UserWarning, match="unseen at fit"):
        after = session.model.predict(unseen)
    # Disclosed in the hover, Help and tutorial (Max, 2026-09-25): an unseen
    # level is rated at the reference, so it moves from A's rate to C's.
    reference_rate = session.model.predict(pd.DataFrame({"region": ["C"]}))
    np.testing.assert_allclose(after, reference_rate, rtol=10 * model._tol)
    assert abs(after[0] - before[0]) > 1e3 * model._tol


def test_set_reference_maps_a_numeric_level_label_to_its_native_value():
    rng = np.random.default_rng(20260926)
    band = rng.choice([1, 2, 3], 120)
    y = 0.5 + 0.1 * band + rng.normal(0.0, 0.05, 120)
    model = SuperGLM(
        family="gaussian", selection_penalty=0.0, features={"band": Categorical(base="first")}
    )
    model.fit(pd.DataFrame({"band": band}), y)
    session = EditorSession.from_model(model, terms=["band"])
    session.replace_with_reference_level("band", "3", method="fit")
    assert session.model._specs["band"]._base_level == 3


def test_set_reference_on_a_grouped_member_pins_its_group(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region"])
    session.select_levels("region", ["B", "C"])
    session.replace_with_collapsed_levels("region", method="fit")
    session.replace_with_reference_level("region", "B", method="fit")
    assert session.model._specs["region"]._base_level == "B+C"


@pytest.mark.parametrize(
    ("fixture", "term", "members"),
    [("region_model", "region", ["B", "C"]), ("banded", "band", ["B4", "B5"])],
    ids=["categorical", "ordered"],
)
def test_set_reference_on_a_group_label_pins_the_group(request, fixture, term, members):
    model = request.getfixturevalue(fixture)[0]
    session = EditorSession.from_model(model, terms=[term])
    session.select_levels(term, members)
    session.replace_with_collapsed_levels(term, method="fit")
    # A click on a group in the Collapsed display, or a selection of all its
    # members, sends the group's own label.
    label = "+".join(members)
    session.replace_with_reference_level(term, label, method="fit")
    assert session.model._specs[term]._base_level == label


def test_a_pinned_reference_survives_a_later_collapse(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region"])
    session.replace_with_reference_level("region", "C", method="fit")
    session.select_levels("region", ["A", "B"])
    session.replace_with_collapsed_levels("region", method="fit")
    assert session.model._specs["region"]._base_level == "C"


@pytest.mark.parametrize("name", ["first", "most_exposed"])
def test_a_reference_level_named_like_a_base_policy_stays_that_level(name):
    """A level is set as the reference, kept through a collapse, exported and applied.

    A weighs most and sorts first, so either policy picks A: each step that
    passed the level on as base= read its name as the policy and moved the
    reference to A.
    """
    X = pd.DataFrame({"x": np.tile(["A", name, "C", "D"], 30)})
    y, w = np.tile([1.0, 2.0, 4.0, 8.0], 30), np.tile([4.0, 1.0, 1.0, 1.0], 30)

    def declared():
        return SuperGLM(
            family="gaussian", selection_penalty=10.0, features={"x": Categorical(base="C")}
        )

    session = EditorSession.from_model(declared().fit(X, y, sample_weight=w), train_data=(X, y, w))
    session.replace_with_reference_level("x", name, method="fit")
    pinned = (session.model._specs["x"]._base_level, session_payload(session)["x"]["reference"])
    session.select_levels("x", ["C", "D"])
    session.replace_with_collapsed_levels("x", method="fit")
    kept = (session.model._specs["x"]._base_level, session_payload(session)["x"]["reference"])
    applied = Structure.from_model(session.model).apply(declared()).fit(X, y, sample_weight=w)

    assert pinned == (name, {"level": name, "policy": "pinned"})
    assert kept == (name, {"level": name, "policy": "kept"})
    assert applied._specs["x"]._base_level == name


@pytest.mark.parametrize("name", ["first", "most_exposed"])
def test_an_ordered_reference_band_named_like_a_base_policy_stays_that_band(name):
    """A band is set as the reference, kept through a shape, a collapse and an ungroup, and applied.

    A weighs most and is the first band, so either policy picks A: each step
    that passed the band on as base= read its name as the policy and rebased
    the reported relativities to A.
    """
    bands = ["A", name, "C", "D", "E", "F"]
    X = pd.DataFrame({"band": np.tile(bands, 30)})
    y = np.tile([1.0, 2.0, 4.0, 8.0, 9.0, 9.5], 30)
    w = np.tile([4.0, 1.0, 1.0, 1.0, 1.0, 1.0], 30)

    def declared():
        band = OrderedCategorical(order=bands, basis=Spline(kind="ps", k=5), base="C")
        return SuperGLM(family="gaussian", features={"band": band})

    session = EditorSession.from_model(declared().fit(X, y, sample_weight=w), train_data=(X, y, w))
    session.replace_with_reference_level("band", name, method="fit")
    references = [session.model._specs["band"]._base_level]
    session.replace_with_shaped_range("band", lo="C", hi="D", degree=1, method="fit")
    references.append(session.model._specs["band"]._base_level)
    session.select_levels("band", ["E", "F"])
    session.replace_with_collapsed_levels("band", method="fit")
    references.append(session.model._specs["band"]._base_level)
    session.stage_structural("ungroup", "band", {"levels": ["E", "F"]})
    session.refit_pending(method="fit")
    references.append(session.model._specs["band"]._base_level)
    applied = Structure.from_model(session.model).apply(declared()).fit(X, y, sample_weight=w)
    references.append(applied._specs["band"]._base_level)

    assert references == [name] * 5
    assert session_payload(session)["band"]["reference"] == {"level": name, "policy": "kept"}


def _exposed_region_session(
    base: str, groups: dict[str, list[str]] | None = None, reference: str = "B"
) -> EditorSession:
    """B is the most exposed level; C + D outweigh it, and A + B weigh less than C + D.

    ``groups`` declares a grouping on the opened model, whose fit resolves ``reference``.
    """
    rng = np.random.default_rng(20261003)
    region = rng.permutation(np.repeat(["A", "B", "C", "D", "E"], [36, 72, 66, 66, 20]))
    effects = {"A": -0.1, "B": 0.0, "C": 0.15, "D": 0.2, "E": 0.05}
    y = 0.5 + np.array([effects[r] for r in region]) + rng.normal(0.0, 0.05, region.size)
    weight = np.ones(region.size)
    X = pd.DataFrame({"region": region})
    grouping = None if groups is None else collapse_levels(X["region"], groups=groups)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"region": Categorical(base=base, grouping=grouping)},
    )
    model.fit(X, y, sample_weight=weight)
    assert model._specs["region"]._base_level == reference, (
        f"precondition: {reference} is the reference"
    )
    return EditorSession.from_model(model, terms=["region"], train_data=(X, y, weight))


def _declared_grouping_session() -> EditorSession:
    """C + D (660) and A + E (280) declared under most_exposed: C + D is the reference."""
    return _exposed_region_session(
        "most_exposed", groups={"C+D": ["C", "D"], "A+E": ["A", "E"]}, reference="C+D"
    )


@pytest.mark.parametrize(
    ("options", "reference"),
    [
        ({}, {"level": "B", "policy": "kept"}),
        ({"keep_reference": False}, {"level": "C+D", "policy": "most_exposed"}),
    ],
    ids=["kept", "off"],
)
def test_a_collapse_keeps_a_most_exposed_reference(options, reference):
    # C + D outweigh B, so most_exposed, chosen again at the refit, moves the reference.
    session = _exposed_region_session("most_exposed")
    session.select_levels("region", ["C", "D"])
    session.replace_with_collapsed_levels("region", method="fit", **options)
    assert session_payload(session)["region"]["reference"] == reference


def test_collapsing_the_reference_makes_its_group_the_reference():
    session = _exposed_region_session("most_exposed")
    session.select_levels("region", ["C", "D"])
    session.replace_with_collapsed_levels("region", method="fit")
    # A + B weigh less than C + D, which most_exposed alone would pick.
    session.select_levels("region", ["A", "B"])
    session.replace_with_collapsed_levels("region", method="fit")
    assert session.model._specs["region"]._base_level == "A+B"


@pytest.mark.parametrize(
    ("pulled", "options", "reference"),
    [
        (["D"], {}, "B+C"),
        (["B"], {}, "C+D"),
        (["B", "C"], {}, "D"),
        # Off, the declared-base rule is unchanged: the first level pulled out.
        (["D"], {"keep_reference": False}, "D"),
    ],
    ids=["majority", "reference-pulled", "tie", "off"],
)
def test_a_partial_ungroup_leaves_the_reference_with_the_levels_that_stay(
    pulled, options, reference
):
    session = _exposed_region_session("B")
    # A + E stays grouped, so no ungroup here can reuse the pre-collapse fit.
    session.select_levels("region", ["A", "E"])
    session.replace_with_collapsed_levels("region", method="fit")
    session.select_levels("region", ["B", "C", "D"])
    session.replace_with_collapsed_levels("region", method="fit")
    assert session.model._specs["region"]._base_level == "B+C+D"

    session.select_levels("region", pulled)
    session.replace_with_ungrouped_levels("region", method="fit", **options)
    assert session.model._specs["region"]._base_level == reference


@pytest.mark.parametrize(
    ("options", "reference"),
    [
        # C + D loses D; C and D tie on members, and C was not pulled out.
        ({}, {"level": "C", "policy": "kept"}),
        # Off, most_exposed resolves again over B (360), C, D (330 each) and A + E (280).
        ({"keep_reference": False}, {"level": "B", "policy": "most_exposed"}),
    ],
    ids=["kept", "off"],
)
def test_a_partial_ungroup_keeps_a_most_exposed_reference(options, reference):
    # The declared base is symbolic, so the reference to keep is the one the fit resolved.
    session = _declared_grouping_session()
    session.select_levels("region", ["D"])
    session.replace_with_ungrouped_levels("region", method="fit", **options)
    assert session_payload(session)["region"]["reference"] == reference


def test_the_ungroup_shortcut_does_not_read_a_base_policy_as_a_level_of_that_name():
    """A term declaring the policy "first" does not fit again a model whose reference is the level "first".

    The policy picks A, the first level; the fitted reference is the most
    exposed level, which is named "first".
    """
    fitted = Categorical(base="most_exposed")
    fitted.build(np.array(["A", "first", "C"]), sample_weight=np.array([1.0, 4.0, 1.0]))
    assert fitted._base_level == "first"

    assert not session_module._fits_again(Categorical(base="first"), fitted)
    assert session_module._fits_again(Categorical(base="most_exposed"), fitted)


def test_keeping_the_reference_keeps_integer_levels_native():
    rng = np.random.default_rng(20261004)
    band = rng.permutation(np.repeat([1, 2, 10], [50, 80, 70]))
    y = 0.5 + 0.1 * (band == 10) + rng.normal(0.0, 0.05, band.size)
    weight = np.ones(band.size)
    X = pd.DataFrame({"band": band})
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"band": Categorical(base="most_exposed")},
    )
    model.fit(X, y, sample_weight=weight)
    assert model._specs["band"]._base_level == 2, "precondition: native integer levels"

    setup = EditorSession.from_model(model, terms=["band"], train_data=(X, y, weight))
    setup.select_levels("band", ["1", "10"])
    collapsed = setup.replace_with_collapsed_levels("band", method="fit")
    # 1 + 10 outweigh 2, which stays the reference; a grouped fit spells levels as text.
    assert collapsed._specs["band"]._base_level == "2"

    # A fresh session has no pre-collapse fit to reuse, so the ungroup refits.
    session = EditorSession.from_model(collapsed, terms=["band"], train_data=(X, y, weight))
    session.select_levels("band", ["1", "10"])
    session.replace_with_ungrouped_levels("band", method="fit")
    assert session.model._specs["band"]._base_level == 2
    assert session_payload(session)["band"]["reference"] == {"level": "2", "policy": "kept"}


def test_set_reference_refuses_a_special_level():
    rng = np.random.default_rng(20260927)
    levels = ["0", "1", "2", "3", "4", "5"]
    band = rng.choice(levels, 200)
    y = 0.2 + 0.05 * band.astype(float) + rng.normal(0.0, 0.05, 200)
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={
            "band": OrderedCategorical(order=levels, basis=Spline(kind="ps", k=5), specials=["0"])
        },
    )
    model.fit(pd.DataFrame({"band": band}), y)
    session = EditorSession.from_model(model, terms=["band"])
    with pytest.raises(EditorValueError, match="special level can't be the reference"):
        session.replace_with_reference_level("band", "0", method="fit")
    assert session.structure_history == []


def test_set_reference_refuses_a_term_used_by_an_interaction(region_model):
    _, X = region_model
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"region": Categorical(base="first"), "x": Numeric()},
        interactions=[("x", "region")],
    )
    model.fit(X, region_model[0]._fit_y_ref)
    session = EditorSession.from_model(model, terms=["region"])
    with pytest.raises(EditorValueError, match="used by interaction"):
        session.replace_with_reference_level("region", "C", method="fit")
    assert session.structure_history == []


@pytest.mark.parametrize("centering", ["native", "mean"])
def test_payload_reports_the_reference_and_reanchors_the_original_line(region_model, centering):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"], centering=centering)
    payload = session_payload(session)
    assert payload["region"]["reference"] == {"level": "A", "policy": "first"}
    assert payload["x"]["reference"] is None
    session.replace_with_reference_level("region", "C", method="fit")
    region = session_payload(session)["region"]
    assert region["reference"] == {"level": "C", "policy": "pinned"}
    # A pure reparametrisation: the opened model's curve, re-expressed against
    # the new reference, is the current curve.
    np.testing.assert_allclose(region["original_y"], region["y"], rtol=10 * model._tol)


def test_a_mean_centred_original_line_stays_put_for_an_untouched_term(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"], centering="mean")
    opened = session_payload(session)["region"]["original_y"]
    session.replace_with_shaped_range("x", lo=2.0, hi=4.0, degree=1, method="fit")
    # A mean-centred curve has no reference to anchor at: the untouched term's
    # original line (and the impact read from it) is still the opened model's.
    np.testing.assert_allclose(
        session_payload(session)["region"]["original_y"], opened, rtol=10 * model._tol
    )


def test_payload_marks_the_terms_that_carry_hand_edits(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    assert {name: term["edited"] for name, term in session_payload(session).items()} == {
        "region": False,
        "x": False,
    }
    session.select_indices("x", [3, 4])
    session.shift("x", 0.1)
    payload = session_payload(session)
    assert (payload["x"]["edited"], payload["region"]["edited"]) == (True, False)
    session.undo()
    assert session_payload(session)["x"]["edited"] is False


def test_widget_http_set_reference_returns_transition_envelope(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region"])
    widget = session.widget()
    try:
        payload = _post_refit_at_once(widget, "set_reference", "region", {"level": "C"})
        assert set(payload) == {"state", "summary", "timing"}
        assert payload["timing"]["operation"] == "set_reference"
        assert payload["state"]["terms"]["region"]["reference"] == {
            "level": "C",
            "policy": "pinned",
        }
        assert payload["state"]["undo_redo"]["undo"] == "set reference of region to C"
    finally:
        widget.close()


@pytest.mark.parametrize(
    ("body", "reference"),
    [
        ({}, {"level": "B", "policy": "kept"}),
        ({"keep_reference": False}, {"level": "C+D", "policy": "most_exposed"}),
    ],
    ids=["default", "off"],
)
def test_widget_http_collapse_reads_keep_reference_from_the_body(body, reference):
    session = _exposed_region_session("most_exposed")
    widget = session.widget()
    try:
        _post_json(f"{widget.url}/select", {"term": "region", "indices": [2, 3]})
        payload = _post_refit_at_once(widget, "collapse", "region", **body)
        assert payload["state"]["terms"]["region"]["reference"] == reference
    finally:
        widget.close()


@pytest.mark.parametrize(
    ("body", "reference"),
    [
        ({}, {"level": "C", "policy": "kept"}),
        ({"keep_reference": False}, {"level": "B", "policy": "most_exposed"}),
    ],
    ids=["default", "off"],
)
def test_widget_http_ungroup_reads_keep_reference_from_the_body(body, reference):
    session = _declared_grouping_session()
    widget = session.widget()
    try:
        _post_json(f"{widget.url}/select", {"term": "region", "indices": [3]})
        payload = _post_refit_at_once(widget, "ungroup", "region", **body)
        assert payload["state"]["terms"]["region"]["reference"] == reference
    finally:
        widget.close()


@pytest.mark.parametrize("operation", ["collapse", "ungroup"])
def test_widget_http_refuses_a_keep_reference_that_is_not_a_boolean(region_model, operation):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region"])
    widget = session.widget()
    try:
        session.select_levels("region", ["B", "C"])
        with pytest.raises(urllib.error.HTTPError) as error:
            _post_refit_at_once(widget, operation, "region", keep_reference="no")
        assert error.value.code == 400
        assert json.loads(error.value.read().decode("utf-8")) == {
            "error": "keep_reference must be true or false."
        }
        assert session.model is model and session.structure_history == []
    finally:
        widget.close()


BANDS = [f"B{i}" for i in range(1, 9)]


@pytest.fixture(scope="module")
def banded():
    rng = np.random.default_rng(20260928)
    band = rng.choice(BANDS, 400)
    x = rng.uniform(0.0, 10.0, 400)
    kink = np.array([min(BANDS.index(b), 4) for b in band]) * 0.08
    y = 0.3 + kink + 0.04 * x + rng.normal(0.0, 0.05, 400)
    X = pd.DataFrame({"band": band, "x": x})
    features = {
        "band": OrderedCategorical(order=BANDS, basis=Spline(kind="ps", k=5), base="first"),
        "x": Spline(n_knots=8),
    }
    model = SuperGLM(
        family="gaussian", selection_penalty=0.0, spline_penalty=0.1, features=features
    )
    model.fit(X, y)
    return model, X, y


EPS = np.finfo(np.float64).eps


@pytest.fixture(scope="module")
def aged():
    # Every whole-year age in 18..90 is present: a snapped edge on the 0.1 grid of the
    # 72-year span is exact, and adjacent ages bound an interval holding two values.
    rng = np.random.default_rng(20260930)
    n = 600
    age = np.concatenate([np.arange(18, 91), rng.integers(18, 91, n - 73)])
    rng.shuffle(age)
    region = rng.choice(["N", "S", "E"], n)
    y = rng.poisson(np.exp(-2.0 + 0.3 * np.sin(age / 12.0) + 0.1 * (region == "S")))
    X = pd.DataFrame({"age": age, "region": region})
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.0,
        features={"age": Spline(kind="bs", k=12), "region": Categorical(base="first")},
    )
    model.fit(X, y)
    return model, X


def _ranges(spec):
    return [(r.lo, r.hi, r.degree) for r in spec.polynomial_ranges]


def _two_value_range(X, name):
    """Adjacent distinct training values: a range holding exactly two of them."""
    values = np.unique(X[name])
    return float(values[10]), float(values[11])


def _line_residual(x, effect):
    """Largest distance of ``effect`` from its best straight line over ``x``."""
    lo, hi = x.min(), x.max()
    vander = np.polynomial.legendre.legvander((2.0 * x - lo - hi) / (hi - lo), 1)
    fit = vander @ np.linalg.lstsq(vander, effect, rcond=None)[0]
    return float(np.max(np.abs(effect - fit)))


def _pinning_tolerance(model, name, spec, effect):
    """Round-off bound on a fitted term's distance from its pinned polynomial.

    The term is B(x) @ c with c = R_inv @ beta. Each null-space member is
    within n_basis * (degree + 1) eps of its polynomial and the weights total
    at most sqrt(n_cols) * ||c||; the editor's centring shift adds the
    round-off of one subtraction per value.
    """
    beta = np.concatenate(
        [model.result.beta[g.sl] for g in model._groups if g.feature_name == name]
    )
    coefficients = spec._R_inv @ beta
    members = np.sqrt(beta.size) * spec._n_basis * (spec.degree + 1) * EPS
    return members * np.linalg.norm(coefficients) + 4 * EPS * np.max(np.abs(effect))


def test_line_range_pins_the_curve_and_undo_takes_it_back(aged):
    model, X = aged
    session = EditorSession.from_model(model, terms=["age", "region"])
    before = session.model.predict(X)
    session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, method="fit")
    spec = session.model._specs["age"]
    assert _ranges(spec) == [(30.0, 45.0, 1)]
    step = session.structure_history[-1]
    assert (step.operation, step.term, step.label) == ("shape_range", "age", "Line 30–45 in age")
    # The curve the editor draws is the pinned line on the range.
    term = session.terms["age"]
    inside = (term.x >= 30.0) & (term.x <= 45.0)
    effect = term.edited_log_effect[inside]
    assert _line_residual(term.x[inside], effect) <= _pinning_tolerance(
        session.model, "age", spec, effect
    )
    session.undo()
    np.testing.assert_array_equal(session.model.predict(X), before)


def test_second_shape_keeps_the_free_knots(aged):
    model, _ = aged
    session = EditorSession.from_model(model, terms=["age"])
    placed = model._specs["age"].fitted_knots
    session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, method="fit")
    session.replace_with_shaped_range("age", lo=70.0, hi=80.0, degree=0, method="fit")
    spec = session.model._specs["age"]
    np.testing.assert_array_equal(spec.fitted_base_knots, placed)
    assert _ranges(spec) == [(30.0, 45.0, 1), (70.0, 80.0, 0)]
    assert spec.fitted_boundary == model._specs["age"].fitted_boundary


def test_the_same_range_replaces_and_a_range_meeting_it_at_an_edge_keeps_it(aged):
    model, _ = aged
    session = EditorSession.from_model(model, terms=["age"])
    session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, method="fit")
    session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=2, method="fit")
    assert _ranges(session.model._specs["age"]) == [(30.0, 45.0, 2)]
    # Ranges meeting at an edge do not overlap: they join at a kink, and the
    # new one cuts nothing.
    session.replace_with_shaped_range("age", lo=45.0, hi=60.0, degree=0, method="fit")
    assert _ranges(session.model._specs["age"]) == [(30.0, 45.0, 2), (45.0, 60.0, 0)]
    assert session.structure_history[-1].label == "Flat 45–60 in age"


# A Line with Corner joins is in force on each term, and a Flat is painted
# over it: the Flat's span, the ranges the refit puts in force, and the label.
_IN_FORCE = {"aged": ("age", 30.0, 60.0), "banded": ("band", "B2", "B7")}
_PAINTED = {
    "age-trims-left": (
        "aged",
        (20.0, 40.0),
        [(20.0, 40.0, 0, "tangent"), (40.0, 60.0, 1, "kink")],
        "Flat 20–40 in age (trims Line 30–60 to 40–60)",
    ),
    "age-trims-right": (
        "aged",
        (50.0, 70.0),
        [(30.0, 50.0, 1, "kink"), (50.0, 70.0, 0, "tangent")],
        "Flat 50–70 in age (trims Line 30–60 to 30–50)",
    ),
    "age-splits": (
        "aged",
        (40.0, 50.0),
        [(30.0, 40.0, 1, "kink"), (40.0, 50.0, 0, "tangent"), (50.0, 60.0, 1, "kink")],
        "Flat 40–50 in age (splits Line 30–60 into 30–40 and 50–60)",
    ),
    "age-covers": (
        "aged",
        (25.0, 65.0),
        [(25.0, 65.0, 0, "tangent")],
        "Flat 25–65 in age (removes Line 30–60)",
    ),
    "age-same-span": (
        "aged",
        (30.0, 60.0),
        [(30.0, 60.0, 0, "tangent")],
        "Flat 30–60 in age (replaces Line 30–60)",
    ),
    "band-trims-left": (
        "banded",
        ("B1", "B4"),
        [("B1", "B4", 0, "tangent"), ("B4", "B7", 1, "kink")],
        "Flat B1–B4 in band (trims Line B2–B7 to B4–B7)",
    ),
    "band-trims-right": (
        "banded",
        ("B5", "B8"),
        [("B2", "B5", 1, "kink"), ("B5", "B8", 0, "tangent")],
        "Flat B5–B8 in band (trims Line B2–B7 to B2–B5)",
    ),
    "band-splits": (
        "banded",
        ("B4", "B5"),
        [("B2", "B4", 1, "kink"), ("B4", "B5", 0, "tangent"), ("B5", "B7", 1, "kink")],
        "Flat B4–B5 in band (splits Line B2–B7 into B2–B4 and B5–B7)",
    ),
    "band-covers": (
        "banded",
        ("B1", "B7"),
        [("B1", "B7", 0, "tangent")],
        "Flat B1–B7 in band (removes Line B2–B7)",
    ),
    "band-same-span": (
        "banded",
        ("B2", "B7"),
        [("B2", "B7", 0, "tangent")],
        "Flat B2–B7 in band (replaces Line B2–B7)",
    ),
}
_PIECE_SENTENCE = (
    "That range would cut the Quadratic range {span} down to {piece}, too short for a "
    "Quadratic. Cover all of it, or leave more of it outside the new range."
)


def _in_force(spec):
    return [(r.lo, r.hi, r.degree, r.join) for r in current_ranges(spec)]


@pytest.mark.parametrize(("fixture", "span", "painted", "label"), _PAINTED.values(), ids=_PAINTED)
def test_a_new_range_paints_over_the_ranges_it_overlaps(request, fixture, span, painted, label):
    model = request.getfixturevalue(fixture)[0]
    term, lo, hi = _IN_FORCE[fixture]
    session = EditorSession.from_model(model, terms=[term])
    session.replace_with_shaped_range(term, lo=lo, hi=hi, degree=1, join="kink", method="fit")
    shaped = session.model
    before = _in_force(shaped._specs[term])

    step = session.stage_structural("shape", term, {"lo": span[0], "hi": span[1], "degree": 0})
    assert step.label == label
    assert undo_redo_payload(session)["undo"] == label
    # The chart draws as waiting each range the refit would put in force that
    # is not in force now: the new one, and the part a cut range keeps.
    waiting = session_payload(session)[term]["pending"]["ranges"]
    assert [(r["lo"], r["hi"], r["degree"], r["join"]) for r in waiting] == [
        r for r in painted if r not in before
    ]

    session.refit_pending(method="fit")
    assert _in_force(session.model._specs[term]) == painted
    # Undo puts the ranges from before back in force, and the change waits again.
    session.undo()
    assert session.model is shaped and _in_force(session.model._specs[term]) == before
    assert [change.label for change in session.pending] == [label]


@pytest.mark.parametrize(
    ("fixture", "old", "short", "piece", "enough", "after"),
    [
        (
            "aged",
            (30.0, 45.0),
            (31.0, 50.0),
            "30–31",
            (32.0, 50.0),
            [(30.0, 32.0, 2), (32.0, 50.0, 0)],
        ),
        # Every piece is counted: here the second piece of a split.
        (
            "aged",
            (30.0, 45.0),
            (35.0, 44.0),
            "44–45",
            (35.0, 43.0),
            [(30.0, 35.0, 2), (35.0, 43.0, 0), (43.0, 45.0, 2)],
        ),
        (
            "banded",
            ("B2", "B5"),
            ("B3", "B8"),
            "B2–B3",
            ("B4", "B8"),
            [("B2", "B4", 2), ("B4", "B8", 0)],
        ),
    ],
    ids=["left-piece", "split-right-piece", "bands"],
)
def test_a_cut_range_left_too_short_for_its_shape_is_refused_by_name(
    request, fixture, old, short, piece, enough, after
):
    # A Quadratic needs three values: whole-year ages hold two in 30-31, and
    # each band is one value.
    model = request.getfixturevalue(fixture)[0]
    term = _IN_FORCE[fixture][0]
    session = EditorSession.from_model(model, terms=[term])
    session.replace_with_shaped_range(term, lo=old[0], hi=old[1], degree=2, method="fit")
    shaped = session.model
    with pytest.raises(EditorValueError) as caught:
        session.stage_structural("shape", term, {"lo": short[0], "hi": short[1], "degree": 0})
    span = f"{old[0]:g}–{old[1]:g}" if fixture == "aged" else f"{old[0]}–{old[1]}"
    assert str(caught.value) == _PIECE_SENTENCE.format(span=span, piece=piece)
    assert session.pending == [] and session.model is shaped
    # A piece holding one value more is enough, and the refit fits it.
    session.stage_structural("shape", term, {"lo": enough[0], "hi": enough[1], "degree": 0})
    session.refit_pending(method="fit")
    assert [r[:3] for r in _in_force(session.model._specs[term])] == after


def test_a_cut_range_counts_only_the_values_the_refit_weighs(aged):
    # Rows aged 31 weigh nothing, so 30-31 holds one value the refit sees: too
    # few for a Line, though the frame holds two there.
    model, X = aged
    weights = np.where(X["age"] == 31, 0.0, 1.0)
    weighed = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.0,
        features={"age": Spline(kind="bs", k=12)},
    )
    weighed.fit(X[["age"]], model._fit_y_ref, sample_weight=weights)
    session = EditorSession.from_model(weighed, terms=["age"])
    session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, method="fit")
    with pytest.raises(EditorValueError) as caught:
        session.stage_structural("shape", "age", {"lo": 31.0, "hi": 50.0, "degree": 0})
    assert str(caught.value) == (
        "That range would cut the Line range 30–45 down to 30–31, too short for a Line. "
        "Cover all of it, or leave more of it outside the new range."
    )
    assert session.pending == []


def test_single_point_selection_is_refused_before_the_library(aged):
    model, _ = aged
    session = EditorSession.from_model(model, terms=["age"])
    with pytest.raises(EditorValueError, match="^Select at least two points to shape a range.$"):
        session.replace_with_shaped_range("age", lo=33.0, hi=33.0, degree=1, method="fit")
    assert session.model is model and session.structure_history == []


def test_library_refusal_reaches_the_browser_as_the_fixed_sentence(aged):
    model, X = aged
    session = EditorSession.from_model(model, terms=["age"])
    # Two distinct values cannot carry a quadratic: the library refuses by
    # name, and the editor turns that into its one intentional sentence.
    lo, hi = _two_value_range(X, "age")
    with pytest.raises(EditorValueError) as caught:
        session.replace_with_shaped_range("age", lo=lo, hi=hi, degree=2, method="fit")
    assert str(caught.value) == _SHAPE_REFUSED
    assert "distinct values" in str(caught.value.__cause__)
    assert session.model is model and session.structure_history == []
    # The same two values hold a line.
    session.replace_with_shaped_range("age", lo=lo, hi=hi, degree=1, method="fit")
    assert _ranges(session.model._specs["age"]) == [(lo, hi, 1)]


@pytest.mark.parametrize("discrete", [False, True])
def test_a_range_leaving_too_few_values_beside_it_says_to_widen_it(aged, discrete):
    # A third-order penalty needs two values on the free stretch past a range
    # a Corner join leaves free. Stopping at 89 leaves one: even a Flat is
    # refused, and reaching the end is not. (A Tangent edge carries the slope
    # across too, which settles that stretch.)
    model, X = aged
    third = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.0,
        discrete=discrete,
        features={"age": Spline(kind="bs", k=12, m=3), "region": Categorical(base="first")},
    )
    third.fit(X, model._fit_y_ref)
    session = EditorSession.from_model(third, terms=["age"])
    with pytest.raises(EditorValueError) as caught:
        session.replace_with_shaped_range(
            "age", lo=30.0, hi=89.0, degree=0, join="kink", method="fit"
        )
    assert str(caught.value) == _STRETCH_REFUSED
    assert session.model is third and session.structure_history == []
    session.replace_with_shaped_range("age", lo=30.0, hi=90.0, degree=0, method="fit")
    assert _ranges(session.model._specs["age"]) == [(30.0, 90.0, 0)]


def test_a_binned_term_refit_gives_a_new_range_bins_of_its_own():
    # The demo's settings: 512 bins, a 260-point grid and a pile of exposure
    # at the youngest age. The first two grid points snap to [18, 18.3],
    # which holds two bin centres: enough for a Line, not for a Cubic, whose
    # third free direction nothing in the binned fit would set.
    rng = np.random.default_rng(20261001)
    n = 20_000
    age = np.clip(rng.normal(48.0, 13.5, n), 18.0, 80.0)
    exposure = rng.gamma(4.0, 0.25, n) + 0.05
    y = rng.poisson(np.exp(-1.0 + 0.2 * np.sin((age - 18.0) / 6.0)) * exposure) / exposure
    X = pd.DataFrame({"age": age})
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"age": Spline(kind="bs", k=14, knot_strategy="quantile_tempered")},
        discrete=True,
        n_bins=512,
    )
    model.fit_reml(X, y, sample_weight=exposure)
    session = EditorSession.from_model(model, terms=["age"], n_points=260)
    grid = session.terms["age"].x
    # The palette counts the fitted term's bins. The refit adds the range's
    # edges as knots and its bins follow them (``discretize_column``), so it
    # gives [18, 18.3] cells of its own and carries the Cubic the palette
    # counted two values for: the palette is conservative there.
    support = session_payload(session)["age"]["shape"]["support"]
    assert support["through"][1] - support["below"][0] == 2
    assert support["through"][2] - support["below"][0] == 4
    session.replace_with_shaped_range("age", lo=grid[0], hi=grid[1], degree=3, method="fit")
    assert session.model is not model and len(session.structure_history) == 1
    session.replace_with_shaped_range("age", lo=grid[0], hi=grid[1], degree=1, method="fit")
    assert _ranges(session.model._specs["age"]) == [(18.0, 18.3, 1)]
    session.undo()
    session.replace_with_shaped_range("age", lo=grid[0], hi=grid[2], degree=3, method="fit")
    assert _ranges(session.model._specs["age"]) == [(18.0, 18.5, 3)]


@pytest.mark.pins_behaviour
def test_the_palette_counts_the_values_in_the_range_a_refit_builds(aged):
    """Pin the positive-weight value count reported by the palette for a 200-point chart range."""
    # A run i..j holds through[j] - below[i] values: the distinct positive-
    # weight ages inside the snapped range the refit is built on. Age 30
    # carries no weight, so it counts for nothing.
    model, X = aged
    y = model._fit_y_ref
    weight = np.where(X["age"] == 30, 0.0, 1.0)
    weighted = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.0,
        features={"age": Spline(kind="bs", k=12), "region": Categorical(base="first")},
    )
    weighted.fit(X, y, sample_weight=weight)
    session = EditorSession.from_model(
        weighted, terms=["age"], train_data=(X, y, weight), n_points=200
    )
    grid = session.terms["age"].x
    support = session_payload(session)["age"]["shape"]["support"]
    counted = np.unique(X["age"][weight > 0])
    runs = [(i, i + 1) for i in range(grid.size - 1)] + [(0, grid.size - 1), (3, 40)]
    edges = np.array(
        [_numeric_edges(weighted._specs["age"].fitted_boundary, grid[i], grid[j]) for i, j in runs]
    )
    held = np.searchsorted(counted, edges[:, 1], side="right") - np.searchsorted(
        counted, edges[:, 0]
    )
    i, j = np.array(runs).T
    np.testing.assert_array_equal(
        np.array(support["through"])[j] - np.array(support["below"])[i], held
    )
    # The fixture exercises both: snapping moves an edge across an age, and
    # a run spans the weightless one.
    raw = np.searchsorted(counted, grid[j], side="right") - np.searchsorted(counted, grid[i])
    assert np.any(raw != held)
    assert np.any((edges[:, 0] <= 30) & (edges[:, 1] >= 30))


def test_revert_after_two_shapes_restores_the_opened_model(aged):
    model, X = aged
    session = EditorSession.from_model(model, terms=["age"])
    opened = session.to_model().predict(X)
    session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, method="fit")
    session.replace_with_shaped_range("age", lo=70.0, hi=80.0, degree=0, method="fit")
    session.revert_to_reference_model()
    np.testing.assert_array_equal(session.to_model().predict(X), opened)
    assert [s.operation for s in session.structure_history] == [
        "shape_range",
        "shape_range",
        "revert_to_original",
    ]
    session.undo()
    assert _ranges(session.model._specs["age"]) == [(30.0, 45.0, 1), (70.0, 80.0, 0)]


def test_a_selection_through_the_last_point_ends_on_the_boundary(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["x"])
    lo_b, hi_b = model._specs["x"].fitted_boundary
    span = hi_b - lo_b
    # The data ends are off the span's grid, so snapping outward passes them.
    assert snap_edge(lo_b, span, -1) < lo_b and snap_edge(hi_b, span, 1) > hi_b
    session.replace_with_shaped_range("x", lo=lo_b, hi=2.0, degree=1, method="fit")
    session.replace_with_shaped_range("x", lo=8.0, hi=hi_b, degree=0, method="fit")
    spec = session.model._specs["x"]
    # Both edges are the boundary exactly, so neither is inserted as a knot a
    # round-off away from the end.
    assert _ranges(spec) == [(lo_b, 2.0, 1), (8.0, hi_b, 0)]
    knots = spec.fitted_knots
    assert lo_b < knots.min() and knots.max() < hi_b


@pytest.mark.parametrize(
    ("value", "span", "direction", "expected"),
    [
        (30.04, 72.0, -1, 30.0),
        (30.06, 72.0, -1, 30.0),
        (44.96, 72.0, 1, 45.0),
        (44.94, 72.0, 1, 45.0),
        # 3 * 0.1 is 0.30000000000000004: an on-grid edge stays put.
        (0.3, 10.0, -1, 0.3),
        (0.3, 10.0, 1, 0.3),
        (1234.5, 5000.0, -1, 1230.0),
        (1234.5, 5000.0, 1, 1240.0),
    ],
)
def test_snap_edge_rounds_outward_on_three_figures_of_the_span(value, span, direction, expected):
    assert snap_edge(value, span, direction) == expected


def test_a_p_spline_is_shaped_as_a_b_spline_with_its_knots_degree_and_order(region_model):
    model, X = region_model
    source = model._specs["x"]
    session = EditorSession.from_model(model, terms=["x"])
    session.replace_with_shaped_range("x", lo=2.0, hi=4.0, degree=1, method="fit")
    shaped = session.model._specs["x"]
    assert type(shaped).__name__ == "BSplineSmooth" and type(source).__name__ == "PSpline"
    np.testing.assert_array_equal(shaped.fitted_base_knots, source.fitted_knots)
    assert shaped.fitted_boundary == source.fitted_boundary
    assert (shaped.degree, shaped._m_orders) == (source.degree, source._m_orders)
    assert getattr(shaped, EDITOR_CHOSEN_SHAPE_ATTRIBUTE) is True


def test_a_cubic_regression_spline_stays_one(aged):
    _, X = aged
    y = aged[0]._fit_y_ref
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.0,
        features={"age": Spline(kind="cr", k=10)},
    )
    model.fit(X, y)
    session = EditorSession.from_model(model, terms=["age"])
    session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, method="fit")
    assert type(session.model._specs["age"]).__name__ == "CubicRegressionSpline"


UNAVAILABLE = [
    ({"x": Numeric()}, "Shapes need a spline term."),
    ({"x": Piecewise(breaks=[5.0])}, "Shapes need a spline term."),
    ({"x": Polynomial(degree=2)}, "Shapes need a spline term."),
    (
        {"x": Spline(kind="cr_cardinal", n_knots=6)},
        "Shapes are not available for cardinal cubic regression splines.",
    ),
    (
        {"x": Spline(n_knots=6, constraint=Constraint.fit.increasing)},
        "Remove the term's shape constraint to add shaped ranges.",
    ),
    (
        {"x": Spline(n_knots=6, select=True)},
        "Remove select=True from the term to add shaped ranges.",
    ),
    (
        # A degree-1 P-spline keeps its second-order difference penalty, which
        # the bs derivative penalty a shaped term is rebuilt with cannot carry.
        {"x": Spline(kind="ps", n_knots=6, degree=1)},
        "Shapes need a penalty order no higher than the spline's degree.",
    ),
]


@pytest.mark.parametrize(("features", "reason"), UNAVAILABLE)
def test_an_unshapeable_term_says_why_and_is_refused_unchanged(region_model, features, reason):
    _, X = region_model
    model = SuperGLM(
        family="gaussian", selection_penalty=0.0, spline_penalty=0.1, features=features
    )
    model.fit(X, region_model[0]._fit_y_ref)
    session = EditorSession.from_model(model, terms=["x"])
    assert session_payload(session)["x"]["shape"] == {
        "available": False,
        "reason": reason,
        "ranges": [],
        "support": None,
        "specials": [],
        "returnable": [],
        "joins": ["tangent", "kink"],
        "join_reason": None,
    }
    with pytest.raises(EditorValueError, match=f"^{re.escape(reason)}$"):
        session.replace_with_shaped_range("x", lo=2.0, hi=4.0, degree=1, method="fit")
    assert session.model is model and session.structure_history == []


def test_an_interaction_parent_cannot_be_reshaped(region_model):
    _, X = region_model
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={"region": Categorical(base="first"), "x": Spline(kind="bs", n_knots=6)},
        interactions=[("x", "region")],
    )
    model.fit(X, region_model[0]._fit_y_ref)
    session = EditorSession.from_model(model, terms=["x"])
    reason = "A term used by an interaction cannot be reshaped."
    assert session_payload(session)["x"]["shape"]["reason"] == reason
    with pytest.raises(EditorValueError, match=f"^{reason}$"):
        session.replace_with_shaped_range("x", lo=2.0, hi=4.0, degree=1, method="fit")


def test_categorical_and_ordered_step_terms_report_shapes_unavailable(region_model, banded):
    session = EditorSession.from_model(region_model[0], terms=["region"])
    assert session_payload(session)["region"]["shape"] == {
        "available": False,
        "reason": "Shapes need a spline term.",
        "ranges": [],
        "support": None,
        "specials": [],
        "returnable": [],
        "joins": ["tangent", "kink"],
        "join_reason": None,
    }
    _, X, y = banded
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={
            "band": OrderedCategorical(order=BANDS, basis=Piecewise(breaks=["B4"]), base="first")
        },
    )
    model.fit(X, y)
    ordered = session_payload(EditorSession.from_model(model, terms=["band"]))["band"]
    assert ordered["shape"]["reason"] == "Shapes need a spline term."


@pytest.mark.parametrize("degree", [-1, 4, 2.9, True])
def test_a_degree_outside_the_four_shapes_is_refused(aged, degree):
    model, _ = aged
    session = EditorSession.from_model(model, terms=["age"])
    with pytest.raises(EditorValueError, match="Flat, Line, Quadratic or Cubic"):
        session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=degree, method="fit")


def test_shapes_default_to_a_tangent_join_and_a_corner_can_be_chosen(aged):
    model, _ = aged
    session = EditorSession.from_model(model, terms=["age"])
    session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, method="fit")
    spec = session.model._specs["age"]
    assert [r.join for r in spec.polynomial_ranges] == ["tangent"]
    assert np.count_nonzero(spec.fitted_knots == 30.0) == spec.degree - 1
    # The same range with the other join replaces it rather than overlapping.
    session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, join="kink", method="fit")
    spec = session.model._specs["age"]
    assert [(r.lo, r.hi, r.degree, r.join) for r in spec.polynomial_ranges] == [
        (30.0, 45.0, 1, "kink")
    ]
    assert np.count_nonzero(spec.fitted_knots == 30.0) == spec.degree
    assert session_payload(session)["age"]["shape"]["ranges"][0]["join"] == "kink"


@pytest.mark.parametrize("join", ["smooth", "round", 1, None])
def test_a_join_outside_tangent_and_corner_is_refused(aged, join):
    model, _ = aged
    session = EditorSession.from_model(model, terms=["age"])
    with pytest.raises(EditorValueError, match="^Choose a join: Tangent or Corner.$"):
        session.replace_with_shaped_range(
            "age", lo=30.0, hi=45.0, degree=1, join=join, method="fit"
        )
    assert session.model is model


def test_a_refit_failure_that_is_not_a_range_refusal_keeps_its_own_error(aged, banded, monkeypatch):
    # Only the library's range refusals are reworded: a solver failure on a
    # shaped or collapsed term must reach the caller, and the server log, as itself.
    from superglm.editor import session as session_module

    model, _ = aged
    shaping = EditorSession.from_model(model, terms=["age"])
    banded_model, _, _ = banded
    collapsing = EditorSession.from_model(banded_model, terms=["band"])
    collapsing.replace_with_shaped_range("band", lo="B3", hi="B6", degree=1, method="fit")
    collapsing.select_levels("band", ["B4", "B5"])

    def failed(*args, **kwargs):
        raise ValueError("solver failed")

    monkeypatch.setattr(session_module, "fit_refit_model", failed)
    for refit in (
        lambda: shaping.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, method="fit"),
        lambda: collapsing.replace_with_collapsed_levels("band", method="fit"),
    ):
        with pytest.raises(ValueError, match="^solver failed$") as raised:
            refit()
        assert not isinstance(raised.value, EditorValueError)


@pytest.mark.parametrize(
    ("boundary", "value", "direction", "expected"),
    [
        # 18.73, the second of 200 points, snaps to 18: 0.02 inside the end,
        # under NARROWEST_GAP of the 150 span, so the end itself is the edge.
        ((17.98, 167.98), 18.73, -1, 17.98),
        ((18.02, 168.02), 167.5, 1, 168.02),
        # Far enough inside, the grid value stands.
        ((17.98, 167.98), 20.4, -1, 20.0),
    ],
)
def test_an_edge_snapped_a_hair_inside_an_off_grid_end_goes_onto_it(
    boundary, value, direction, expected
):
    from superglm.editor.shapes import _snapped_edge

    assert _snapped_edge(boundary, value, direction) == expected


def test_a_narrow_gap_refusal_has_its_own_sentence():
    from superglm.editor import staging
    from superglm.features._spline_ranges import NarrowGapError

    chained = ValueError("Feature 'x': ...")
    chained.__cause__ = NarrowGapError("...")
    sentence = staging._range_refusal(chained, staging._SHAPE_SENTENCES)
    assert sentence == staging._NARROW_REFUSED


def test_select_all_then_flat_is_refused_in_words(aged):
    model, _ = aged
    session = EditorSession.from_model(model, terms=["age"])
    with pytest.raises(EditorValueError, match="^A Flat range over the whole axis"):
        session.replace_with_shaped_range("age", lo=18.0, hi=90.0, degree=0, method="fit")
    assert session.model is model


def test_a_degree_one_spline_refuses_a_tangent_join_and_takes_a_corner(aged):
    _, X = aged
    y = np.random.default_rng(3).poisson(np.exp(-2.0 + 0.3 * np.sin(X["age"] / 12.0)))
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.0,
        features={"age": Spline(kind="bs", k=10, degree=1, m=1)},
    ).fit(X[["age"]], y)
    session = EditorSession.from_model(model, terms=["age"])
    shape = session_payload(session)["age"]["shape"]
    assert shape["joins"] == ["kink"] and shape["join_reason"].startswith("A degree-1 spline")
    with pytest.raises(EditorValueError, match="^A degree-1 spline cannot join a range"):
        session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, method="fit")
    assert session.model is model

    session.replace_with_shaped_range("age", lo=30.0, hi=45.0, degree=1, join="kink", method="fit")
    assert [r.join for r in session.model._specs["age"].polynomial_ranges] == ["kink"]


@pytest.mark.parametrize("edge", [float("nan"), float("inf"), "30"])
def test_a_numeric_term_refuses_edges_that_are_not_finite_numbers(aged, edge):
    model, _ = aged
    session = EditorSession.from_model(model, terms=["age"])
    with pytest.raises(EditorValueError, match="must be finite numbers"):
        session.replace_with_shaped_range("age", lo=edge, hi=45.0, degree=1, method="fit")


def test_an_edge_far_past_the_boundary_is_the_boundary(aged):
    # Snapped on the span's grid, +-1e308 would overflow; clipped first, it is the end.
    model, _ = aged
    session = EditorSession.from_model(model, terms=["age"])
    lo_b, hi_b = model._specs["age"].fitted_boundary
    session.replace_with_shaped_range("age", lo=-1e308, hi=30.0, degree=1, method="fit")
    session.replace_with_shaped_range("age", lo=60.0, hi=1e308, degree=0, method="fit")
    assert _ranges(session.model._specs["age"]) == [(lo_b, 30.0, 1), (60.0, hi_b, 0)]


def test_a_special_level_is_refused_as_outside_the_bands(banded):
    _, X, y = banded
    band = OrderedCategorical(
        order=BANDS[:7], specials=["B8"], basis=Spline(kind="bs", k=5), base="first"
    )
    model = SuperGLM(family="gaussian", selection_penalty=0.0, features={"band": band})
    model.fit(X, y)
    session = EditorSession.from_model(model, terms=["band"])
    assert session_payload(session)["band"]["shape"]["specials"] == ["B8"]
    with pytest.raises(
        EditorValueError,
        match="^A shaped range covers only the bands of band; "
        "leave its special levels out of the selection.$",
    ):
        session.replace_with_shaped_range("band", lo="B6", hi="B8", degree=1, method="fit")
    assert session.model is model and session.structure_history == []


def test_an_ordered_term_pins_whole_bands_and_becomes_a_b_spline(banded):
    model, X, _ = banded
    session = EditorSession.from_model(model, terms=["band"])
    placed = model._specs["band"]._basis_spline.fitted_knots
    # Band labels in either order name the same run of bands.
    session.replace_with_shaped_range("band", lo="B6", hi="B3", degree=1, method="fit")
    spec = session.model._specs["band"]
    declared = spec._spline_obj
    assert type(declared).__name__ == "BSplineSmooth"
    assert [(r.lo, r.hi, r.degree) for r in declared.polynomial_ranges] == [("B3", "B6", 1)]
    assert getattr(declared, EDITOR_CHOSEN_SHAPE_ATTRIBUTE) is True
    np.testing.assert_array_equal(spec._basis_spline.fitted_base_knots, placed)
    assert session_payload(session)["band"]["shape"]["ranges"] == [
        {"lo": "B3", "hi": "B6", "degree": 1, "label": "Line", "join": "tangent"}
    ]
    assert session.structure_history[-1].label == "Line B3–B6 in band"
    # The four pinned bands lie on one line in their axis positions.
    term = session.terms["band"]
    run = [term.levels.index(b) for b in ("B3", "B4", "B5", "B6")]
    positions = np.array([spec._level_to_value[b] for b in ("B3", "B4", "B5", "B6")])
    effect = term.edited_log_effect[run]
    assert _line_residual(positions, effect) <= _pinning_tolerance(
        session.model, "band", spec._basis_spline, effect
    )


def test_a_collapse_respects_an_ordered_ranges_edges(banded):
    model, _, _ = banded
    session = EditorSession.from_model(model, terms=["band"])
    session.replace_with_shaped_range("band", lo="B3", hi="B6", degree=1, method="fit")
    shaped = session.model
    # A group taking in an edge band is refused in words, before the library.
    session.select_levels("band", ["B2", "B3"])
    with pytest.raises(EditorValueError, match="shaped-range edge at 'B3'"):
        session.replace_with_collapsed_levels("band", method="fit")
    assert session.model is shaped
    # A group strictly inside the range is allowed, and the range survives it.
    session.select_levels("band", ["B4", "B5"])
    session.replace_with_collapsed_levels("band", method="fit")
    ranges = session.model._specs["band"]._spline_obj.polynomial_ranges
    assert [(r.lo, r.hi) for r in ranges] == [("B3", "B6")]
    # A range cannot end on a collapsed group.
    with pytest.raises(EditorValueError, match="must start and end on single bands of band"):
        session.replace_with_shaped_range("band", lo="B7", hi="B4+B5", degree=0, method="fit")
    # A range added below an existing one is reported in axis order.
    session.replace_with_shaped_range("band", lo="B1", hi="B2", degree=0, method="fit")
    ranges = session_payload(session)["band"]["shape"]["ranges"]
    assert [(r["lo"], r["hi"], r["label"]) for r in ranges] == [
        ("B1", "B2", "Flat"),
        ("B3", "B6", "Line"),
    ]


def test_collapsing_a_cubic_ranges_interior_below_its_degree_is_refused_in_words(banded):
    # B3-B6 is four bands; a Cubic needs all four, so merging B4 and B5 leaves three.
    model, _, _ = banded
    session = EditorSession.from_model(model, terms=["band"])
    session.replace_with_shaped_range("band", lo="B3", hi="B6", degree=3, method="fit")
    shaped = session.model
    session.select_levels("band", ["B4", "B5"])
    with pytest.raises(EditorValueError, match="^Collapsing those bands leaves a shaped range"):
        session.replace_with_collapsed_levels("band", method="fit")
    assert session.model is shaped


def test_widget_http_shape_range_returns_transition_envelope(aged):
    model, _ = aged
    session = EditorSession.from_model(model, terms=["age", "region"])
    widget = session.widget()
    try:
        payload = _post_refit_at_once(widget, "shape", "age", {"lo": 30, "hi": 45.0, "degree": 1})
        assert set(payload) == {"state", "summary", "timing"}
        assert payload["timing"]["operation"] == "shape_range"
        assert payload["state"]["undo_redo"]["undo"] == "Line 30–45 in age"
        shape = payload["state"]["terms"]["age"]["shape"]
        support = shape.pop("support")
        assert shape == {
            "available": True,
            "reason": None,
            "ranges": [{"lo": 30.0, "hi": 45.0, "degree": 1, "label": "Line", "join": "tangent"}],
            "specials": [],
            "returnable": [],
            "joins": ["tangent", "kink"],
            "join_reason": None,
        }
        n_points = payload["state"]["terms"]["age"]["n_points"]
        assert len(support["below"]) == len(support["through"]) == n_points
        assert "transform" not in payload["state"]["terms"]["age"]
    finally:
        widget.close()


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            {"term": "age", "lo": True, "hi": 45.0, "degree": 1},
            "lo and hi must be band names or numbers.",
        ),
        (
            {"term": "age", "lo": [30], "hi": 45.0, "degree": 1},
            "lo and hi must be band names or numbers.",
        ),
        ({"term": "age", "lo": 30.0, "degree": 1}, "Missing required field: hi."),
        (
            {"term": "age", "lo": 30.0, "hi": 30.0, "degree": 1},
            "Select at least two points to shape a range.",
        ),
        # The degree is never truncated: 2.9 is no shape, and neither is True.
        (
            {"term": "age", "lo": 30.0, "hi": 45.0, "degree": 2.9},
            "Choose a shape: Flat, Line, Quadratic or Cubic.",
        ),
        (
            {"term": "age", "lo": 30.0, "hi": 45.0, "degree": True},
            "Choose a shape: Flat, Line, Quadratic or Cubic.",
        ),
        ({"term": "age", "lo": 30.0, "hi": 45.0, "degree": 2}, None),
    ],
)
def test_widget_http_shape_range_answers_refusals_with_intentional_messages(aged, body, message):
    model, X = aged
    session = EditorSession.from_model(model, terms=["age"])
    widget = session.widget()
    if message is None:
        # A library refusal: the browser gets the fixed sentence, never its text.
        lo, hi = _two_value_range(X, "age")
        body = {**body, "lo": lo, "hi": hi}
        message = _SHAPE_REFUSED
    try:
        with pytest.raises(urllib.error.HTTPError) as error:
            params = {key: value for key, value in body.items() if key != "term"}
            _post_refit_at_once(widget, "shape", body["term"], params)
        assert error.value.code == 400
        assert json.loads(error.value.read().decode("utf-8")) == {"error": message}
        assert session.model is model and session.structure_history == []
    finally:
        widget.close()


def _live_state(session) -> dict[str, object]:
    """Everything a structural undo must put back, held by value or by identity."""
    return {
        "model": session.model,
        "curves": {name: term.edited_log_effect.copy() for name, term in session.terms.items()},
        "levels": {name: term.levels and list(term.levels) for name, term in session.terms.items()},
        "selection": {name: session.selection(name) for name in session.terms},
        "level_orders": {name: list(labels) for name, labels in session._level_orders.items()},
        "history": [id(record) for record in session.history],
        "redo": [id(record) for record in session.redo_stack],
    }


def _assert_state_is(session, expected: dict[str, object]) -> None:
    assert session.model is expected["model"]
    for name, curve in expected["curves"].items():
        np.testing.assert_array_equal(session.terms[name].edited_log_effect, curve)
        np.testing.assert_array_equal(session.selection(name), expected["selection"][name])
    assert {name: term.levels for name, term in session.terms.items()} == expected["levels"]
    assert session._level_orders == expected["level_orders"]
    assert [id(record) for record in session.history] == expected["history"]
    assert [id(record) for record in session.redo_stack] == expected["redo"]


def test_undo_and_redo_walk_one_timeline_across_a_step_and_its_edits(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_levels("region", ["B", "C"])
    before_step = _live_state(session)
    session.replace_with_collapsed_levels("region", method="fit")
    after_step = _live_state(session)["curves"]
    session.select_indices("x", [2, 3])
    session.shift("x", 0.1)
    session.select_levels("region", ["D"])
    session.shift("region", -0.05)
    after_edits = _live_state(session)

    session.undo().undo()
    for name, curve in after_step.items():
        np.testing.assert_array_equal(session.terms[name].edited_log_effect, curve)
    session.undo()
    _assert_state_is(session, before_step)
    assert [step.label for step in session.structure_redo] == ["collapse B + C in region"]

    session.redo().redo().redo()
    _assert_state_is(session, after_edits)
    assert session.structure_redo == [] and session.redo_stack == []


def test_undoing_a_collapse_brings_back_the_edits_made_before_it(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_indices("x", list(range(10, 40)))
    session.smooth("x", 0.5)
    session.select_levels("region", ["D"])
    session.shift("region", 0.1)
    session.reorder_levels("region", target_index=0)
    session.select_levels("region", ["B", "C"])
    before = _live_state(session)
    # Precondition: two live edits and a display order for the step to set aside.
    assert len(before["history"]) == 2
    assert before["level_orders"] == {"region": ["D", "A", "B", "C"]}

    session.replace_with_collapsed_levels("region", method="fit")
    # x kept its grid, so its smoothing is carried over; region was restructured,
    # so its shift is not. One Undo takes the collapse back, carry-over and all.
    assert session.history == [] and session.edited_terms() == ["x"]
    assert [step.operation for step in session.structure_history] == ["collapse_levels"]
    session.undo()
    _assert_state_is(session, before)


def test_revert_is_one_step_that_undo_takes_back(region_model):
    model, X = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_levels("region", ["B", "C"])
    session.replace_with_collapsed_levels("region", method="fit")
    session.select_indices("x", [3, 4])
    session.shift("x", 0.1)
    session.select_levels("region", ["D"])
    session.reorder_levels("region", target_index=0)
    before = _live_state(session)

    session.revert_to_reference_model()
    assert session.model is model and session.history == [] and session._level_orders == {}
    assert session.terms["region"].levels == ["A", "B", "C", "D"]
    np.testing.assert_array_equal(session.to_model().predict(X), model.predict(X))
    assert session.structure_history[-1].label == "revert to original model"
    session.undo()
    _assert_state_is(session, before)


def test_a_new_edit_or_step_ends_the_future_of_what_was_undone(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_levels("region", ["B", "C"])
    session.replace_with_collapsed_levels("region", method="fit")
    session.select_indices("x", [0, 1])
    session.shift("x", 0.1)
    session.undo().undo()
    assert len(session.structure_redo) == 1
    session.select_indices("x", [0, 1])
    session.shift("x", -0.1)
    assert session.structure_redo == [] and session.redo_stack == []
    session.redo()
    assert session.model is model and [r.operation for r in session.history] == ["shift"]

    # An edit undone before a step is not what Redo brings back after it.
    session.undo()
    session.select_levels("region", ["A", "D"])
    collapsed = session.replace_with_collapsed_levels("region", method="fit")
    session.undo()
    assert session.redo_stack == []
    session.redo()
    assert session.model is collapsed and session.redo_stack == []


def test_undo_and_redo_of_a_step_swap_states_without_refitting(region_model, monkeypatch):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region"])
    session.select_levels("region", ["B", "C"])
    collapsed = session.replace_with_collapsed_levels("region", method="fit")
    refits = []
    fit = session_module.fit_refit_model
    monkeypatch.setattr(
        session_module, "fit_refit_model", lambda *a, **k: refits.append(a) or fit(*a, **k)
    )
    revision = session.model_revision

    assert session.undo().model is model
    assert session.redo().model is collapsed
    assert refits == []
    # Each swap is a new model revision, so every panel re-reads its evidence.
    assert session.model_revision == revision + 2


def test_the_timeline_holds_one_state_per_step(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.replace_with_shaped_range("x", lo=2.0, hi=4.0, degree=1, method="fit")
    session.replace_with_shaped_range("x", lo=6.0, hi=8.0, degree=0, method="fit")
    for _ in range(3):
        session.undo().undo()
        assert (len(session.structure_history), len(session.structure_redo)) == (0, 2)
        session.redo().redo()
        assert (len(session.structure_history), len(session.structure_redo)) == (2, 0)

    session.undo()
    dropped = weakref.ref(session.structure_redo[-1].state.model)
    session.select_indices("x", [0])
    session.shift("x", 0.1)
    gc.collect()
    # The new edit ended the undone step's future, and its model with it.
    assert dropped() is None


def _outline(session) -> list[tuple[str, str | None, bool | None]]:
    """Each timeline entry as (kind, label, redo): what a reader of the History tab sees."""
    return [(e["kind"], e.get("label"), e.get("redo")) for e in timeline_payload(session)]


def test_the_timeline_lists_every_action_around_the_current_position(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_levels("region", ["D"])
    session.shift("region", 0.1)
    session.replace_with_shaped_range("x", lo=2.0, hi=4.0, degree=1, method="fit")
    # The shape left region alone, so its edit is carried over, inside the step.
    assert session.edited_terms() == ["region"]
    shape = session.structure_history[-1].label
    session.select_indices("x", [0, 1])
    session.shift("x", -0.05)
    session.undo()

    assert _outline(session) == [
        ("edit", "shift region", False),
        ("structural", shape, False),
        ("marker", None, None),
        ("edit", "shift x", True),
    ]
    # The entries either side of the marker read as the Undo and Redo popovers do.
    assert undo_redo_payload(session) == {"undo": shape, "redo": "shift x"}
    undone = timeline_payload(session)[-1]

    session.redo()
    assert _outline(session) == [
        ("edit", "shift region", False),
        ("structural", shape, False),
        ("edit", "shift x", False),
        ("marker", None, None),
    ]
    # An edit's hash names its place in the session, whichever side of the marker it is on.
    assert timeline_payload(session)[2]["hash"] == undone["hash"]

    # Undone past the step, the step and the edits after it wait in the order Redo takes them.
    session.select_indices("x", [5, 6])
    session.smooth("x", 0.5)
    session.undo().undo().undo()
    assert _outline(session) == [
        ("edit", "shift region", False),
        ("marker", None, None),
        ("structural", shape, True),
        ("edit", "shift x", True),
        ("edit", "smooth x", True),
    ]


def test_a_collapse_keeps_the_edits_made_before_it_on_the_timeline(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_indices("x", [2, 3])
    session.shift("x", 0.1)
    session.select_levels("region", ["B", "C"])
    session.replace_with_collapsed_levels("region", method="fit")

    # x's edit is carried over inside the collapse's step, not as an entry of its own.
    assert session.history == [] and session.edited_terms() == ["x"]
    assert _outline(session) == [
        ("edit", "shift x", False),
        ("structural", "collapse B + C in region", False),
        ("marker", None, None),
    ]

    # Live edits undone after it queue for Redo in the order they were made.
    session.select_indices("x", [5, 6])
    session.smooth("x", 0.5)
    session.select_levels("region", ["D"])
    session.shift("region", 0.1)
    session.undo().undo()
    assert _outline(session)[2:] == [
        ("marker", None, None),
        ("edit", "smooth x", True),
        ("edit", "shift region", True),
    ]


def test_revert_is_a_timeline_entry_that_waits_as_redo_once_undone(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_indices("x", [2, 3])
    session.shift("x", 0.1)
    session.revert_to_reference_model()
    assert _outline(session) == [
        ("edit", "shift x", False),
        ("structural", "revert to original model", False),
        ("marker", None, None),
    ]

    session.undo()
    assert _outline(session) == [
        ("edit", "shift x", False),
        ("marker", None, None),
        ("structural", "revert to original model", True),
    ]


def test_widget_http_revert_to_original_returns_transition_envelope(region_model):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region"])
    widget = session.widget()
    try:
        session.select_levels("region", ["B", "C"])
        _refit_at_once(widget, "collapse", "region")
        payload = _post_json(f"{widget.url}/revert_to_original", {})
        assert set(payload) == {"state", "summary", "timing"}
        assert payload["timing"]["operation"] == "revert_to_original"
        assert payload["state"]["undo_redo"] == {"undo": "revert to original model", "redo": None}
        assert session.model is model
    finally:
        widget.close()


def test_undo_walks_a_mixed_two_term_sequence_back_and_redo_forward_exactly(banded):
    model, X, _ = banded
    territory = np.random.default_rng(20260929).choice(["T1", "T2", "T3", "T4"], len(X))
    X = X.assign(territory=territory)
    y = model._fit_y_ref + 0.05 * (territory == "T3")
    two_term = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={
            "band": OrderedCategorical(order=BANDS, basis=Spline(kind="ps", k=5), base="first"),
            "territory": Categorical(base="first"),
        },
    )
    two_term.fit(X, y)
    session = EditorSession.from_model(two_term, terms=["band", "territory"])
    before_each_step = [session.model.predict(X)]
    session.select_levels("territory", ["T1", "T2"])
    session.replace_with_collapsed_levels("territory", method="fit")
    before_each_step.append(session.model.predict(X))
    session.replace_with_shaped_range("band", lo="B3", hi="B6", degree=1, method="fit")
    before_each_step.append(session.model.predict(X))
    session.replace_with_reference_level("territory", "T3", method="fit")
    before_each_step.append(session.model.predict(X))
    session.select_levels("territory", ["T1", "T2"])
    session.replace_with_ungrouped_levels("territory", method="fit")
    after_every_step = session.model.predict(X)
    for expected in reversed(before_each_step):
        session.undo()
        np.testing.assert_array_equal(session.model.predict(X), expected)
    assert session.structure_history == []
    for _ in before_each_step:
        session.redo()
    np.testing.assert_array_equal(session.model.predict(X), after_every_step)


def test_a_model_pickled_before_shaped_ranges_opens_refits_and_takes_a_shape(banded):
    # Unpickling bypasses __init__, so every spline in a model pickled before
    # shaped ranges lacks the two attributes they added. Deleting them from a
    # live fitted model reproduces that object without a binary fixture; the
    # class-level defaults must read as no ranges, with base knots the fitted.
    model, X, y = banded
    legacy = pickle.loads(pickle.dumps(model))
    specs = legacy._specs.values()
    splines = [
        s for spec in specs for s in (spec, *vars(spec).values()) if isinstance(s, _SplineBase)
    ]
    assert len(splines) == 3  # x, and the ordered term's declared and working bases
    for spline in splines:
        spline.__dict__.pop("_polynomial_ranges")
        spline.__dict__.pop("_base_interior_knots")
    assert vars(_SplineBase)["_polynomial_ranges"] == ()  # immutable: shared by every legacy spec
    x_spec = legacy._specs["x"]
    np.testing.assert_array_equal(x_spec.fitted_base_knots, x_spec.fitted_knots)
    session = EditorSession.from_model(legacy, terms=["band", "x"])
    assert session_payload(session)["x"]["shape"]["ranges"] == []
    session.select_levels("band", ["B2", "B3"])
    session.replace_with_collapsed_levels("band", method="fit")
    session.replace_with_shaped_range("x", lo=2.0, hi=4.0, degree=1, method="fit")
    assert _ranges(session.model._specs["x"]) == [(2.0, 4.0, 1)]
    np.testing.assert_array_equal(session.model._specs["x"].fitted_base_knots, x_spec.fitted_knots)
    legacy.fit(X, y)
    np.testing.assert_array_equal(legacy._specs["x"].fitted_knots, model._specs["x"].fitted_knots)


def test_shape_note_reaches_every_renderer_and_survives_export(banded):
    model, _, _ = banded
    session = EditorSession.from_model(model, terms=["band", "x"])
    session.replace_with_shaped_range("band", lo="B3", hi="B6", degree=2, method="fit")
    sentence = (
        "Shaped ranges for band were chosen in the editor from this data. "
        "Tests are conditional on them; judge them on validation deviance."
    )
    assert sentence in str(session.model.summary())
    assert sentence in session.model.summary()._repr_html_()
    assert any(sentence in note for note in build_summary_export_payload(session.model).notes)
    widget = EditorWidget(session)
    try:
        assert sentence in summary_payload(widget, "in_force")["note"]
    finally:
        widget.close()
    # A later rebuild of the term keeps the note: the mark lives on the basis.
    session.replace_with_reference_level("band", "B4", method="fit")
    edited = session.to_model()
    assert edited.summary()._info["editor_shape_terms"] == ["band"]
    buffer = io.BytesIO()
    joblib.dump(edited, buffer)
    buffer.seek(0)
    assert joblib.load(buffer).summary()._info["editor_shape_terms"] == ["band"]


@pytest.mark.parametrize(
    "step",
    [
        lambda s: (
            s.select_levels("band", ["B1", "B2"])
            or s.replace_with_collapsed_levels("band", method="fit")
        ),
        lambda s: s.replace_with_reference_level("band", "B3", method="fit"),
    ],
    ids=["collapse", "set_reference"],
)
def test_no_shape_note_without_an_editor_chosen_shape(banded, step):
    model, _, _ = banded
    session = EditorSession.from_model(model, terms=["band"])
    step(session)
    assert "editor_shape_terms" not in session.model.summary()._info


# -- The structure file (spec addendum S2) ------------------------------------------


def test_export_structure_is_the_in_force_model_without_its_waiting_changes(region_model, tmp_path):
    model, X = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.stage_structural("collapse", "region", {"levels": ["C", "D"]})
    path = tmp_path / "structure.json"
    text = session.export_structure(path)
    assert path.read_bytes() == text.encode("utf-8")
    assert text == Structure.from_model(model, X=X).to_json()
    assert read_structure(path).features["region"].groups == {}
    # Once the change is refit it is in force, and in the file.
    session.refit_pending(method="fit")
    assert read_structure(json.loads(session.export_structure())).features["region"].groups == {
        "C+D": ["C", "D"]
    }


def test_export_structure_keeps_a_grouped_terms_integer_levels_native():
    rng = np.random.default_rng(20261003)
    band = rng.permutation(np.repeat([1, 2, 10], [50, 80, 70]))
    y = 0.5 + 0.1 * (band == 10) + rng.normal(0.0, 0.05, band.size)
    X = pd.DataFrame({"band": band})
    model = SuperGLM(
        family="gaussian", selection_penalty=0.0, features={"band": Categorical(base="first")}
    )
    model.fit(X, y)
    session = EditorSession.from_model(model, terms=["band"], train_data=(X, y))
    session.select_levels("band", ["1", "10"])
    session.replace_with_collapsed_levels("band", method="fit")
    entry = read_structure(json.loads(session.export_structure())).features["band"]
    # In model order: the fitted levels are "1+10" then "2".
    assert entry.levels == [1, 10, 2]
    assert entry.groups == {"1+10": [1, 10]}
    # The fitted grouping alone knows its levels as text; the refit rows give them their types.
    assert Structure.from_model(session.model).features["band"].groups == {"1+10": ["1", "10"]}


def test_widget_exports_the_structure_for_download_and_to_a_kernel_path(region_model, tmp_path):
    model, _ = region_model
    session = EditorSession.from_model(model, terms=["region", "x"])
    widget = session.widget()
    try:
        request = urllib.request.Request(
            f"{widget.url}/download_export?format=structure&filename=book",
            headers=_editor_token_header(widget.url),
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            data, headers = response.read(), response.headers
        saved = _post_json(
            f"{widget.url}/export_file",
            {"format": "structure", "directory": str(tmp_path), "filename": "book"},
        )
        with pytest.raises(EditorValueError, match=r"extension must be \.json"):
            widget._export_bytes("structure", "book.joblib")
    finally:
        widget.close()
    assert data == session.export_structure().encode("utf-8")
    assert headers["content-type"] == "application/json"
    assert 'filename="book.json"' in headers["content-disposition"]
    assert headers["x-superglm-model-revision"] == str(session.model_revision)
    assert "x-superglm-validation" not in headers
    assert Path(saved["path"]).name == "book.json"
    assert Path(saved["path"]).read_bytes() == data


# -- Where new levels go (spec addendum S6) -------------------------------------------

_NOT_CATEGORICAL = "Only a categorical term has a New levels choice; {term!r} is not one."


def _grouped_region(unseen: str = "error"):
    """``region`` with C and D grouped as Other, beside a spline; fitted, unseen policy declared."""
    rng = np.random.default_rng(20261003)
    region = rng.choice(["A", "B", "C", "D"], 240, p=[0.3, 0.3, 0.2, 0.2])
    x = rng.uniform(0.0, 10.0, 240)
    effects = {"A": 0.0, "B": 0.15, "C": 0.2, "D": 0.25}
    y = 0.4 + np.array([effects[r] for r in region]) + 0.05 * x + rng.normal(0.0, 0.05, 240)
    X = pd.DataFrame({"region": region, "x": x})
    grouping = collapse_levels(X["region"], groups={"Other": ["C", "D"]})
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={
            "region": Categorical(base="first", grouping=grouping, unseen=unseen),
            "x": Spline(n_knots=6),
        },
    )
    model.fit(X, y)
    return model, X, y


def test_a_new_levels_choice_its_undo_and_redo_read_no_term_again(monkeypatch):
    # The choice swaps in a copy of the model with the same fit. At c3c56d40a the session took
    # the copy for a refit in place: each of the three re-read every term and moved the
    # revision on twice (0.7 s each on the freMTPL2 book, against 0.008 s).
    model, _, _ = _grouped_region()
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_x("x", 2.0, 4.0)
    session.shift("x", 0.1)
    reads = []
    real = EditorSession._editable_terms_from_model
    monkeypatch.setattr(
        EditorSession,
        "_editable_terms_from_model",
        staticmethod(lambda *args, **kwargs: reads.append(args) or real(*args, **kwargs)),
    )
    for act in (
        lambda: session.set_unseen("region", "Other"),
        session.undo,
        session.redo,
    ):
        revision = session.model_revision
        act()
        session_payload(session)
        assert session.model_revision == revision + 1
    assert reads == []
    assert session.edited_terms() == ["x"]


def test_a_refit_in_place_made_while_a_new_levels_copy_is_in_force_is_followed_on_undo():
    # The copy stands for the fit it was made from, so the session follows the opened model's
    # refit once Undo puts that model back in force, carrying the pending edit onto it.
    model, X, y = _grouped_region()
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_x("x", 2.0, 4.0)
    session.shift("x", 0.1)
    session.set_unseen("region", "Other")
    model.fit(X, y + 0.2 * np.sin(X["x"].to_numpy()))
    session.undo()  # the New levels choice: the opened, refitted model is in force again
    term = session.terms["x"]
    refitted = model.term_inference(
        "x", with_se=False, n_points=session.n_points, centering=session.centering
    )
    np.testing.assert_allclose(term.original_log_effect, refitted.log_relativity, atol=1e-12)
    chosen = (term.x >= 2.0) & (term.x <= 4.0)
    change = term.edited_log_effect - term.original_log_effect
    np.testing.assert_allclose(change[chosen], 0.1, atol=1e-12)
    np.testing.assert_allclose(change[~chosen], 0.0, atol=1e-12)


def test_a_repair_made_while_a_new_levels_copy_is_in_force_is_followed_through_undo_and_redo():
    # The copy stands for the opened model's fit as it was, which a repair in place replaces.
    # At f6346704d the session kept the copy: its curve stayed 0.17 off the repaired one and
    # to_model() carried no repair. Undo followed the repair; Redo put the copy back.
    rng = np.random.default_rng(20261003)
    region = rng.choice(["A", "B", "C", "D"], 240, p=[0.3, 0.3, 0.2, 0.2])
    x = rng.uniform(0.0, 10.0, 240)
    effects = {"A": 0.0, "B": 0.15, "C": 0.2, "D": 0.25}
    bump = 0.4 * np.exp(-(((x - 6.0) / 0.9) ** 2))
    y = 0.4 + np.array([effects[r] for r in region]) + 0.02 * (x - 5.0) ** 2 + bump
    X = pd.DataFrame({"region": region, "x": x})
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={
            "region": Categorical(
                base="first", grouping=collapse_levels(X["region"], groups={"Other": ["C", "D"]})
            ),
            "x": Spline(n_knots=10, constraint=Constraint.postfit.convex),
        },
    )
    model.fit(X, y + rng.normal(0.0, 0.02, 240))
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_x("x", 0.6, 0.8)
    session.shift("x", 0.1)
    session.set_unseen("region", "Other")
    model.apply_shape_postfit(X)

    def off_by() -> float:
        term = session.terms["x"]
        repaired = model.term_inference(
            "x", with_se=False, n_points=session.n_points, centering=session.centering
        )
        return float(np.max(np.abs(term.original_log_effect - repaired.log_relativity)))

    for act in (lambda: None, session.undo, session.redo):
        act()
        session_payload(session)
        assert off_by() <= 1e-12
        assert "x" in session.to_model()._shape_repairs
    assert session.model._specs["region"].unseen == "Other"
    assert session.edited_terms() == ["x"]


def _with_new_level(X, rows: int = 5):
    new = X.iloc[:40].copy()
    new.loc[new.index[:rows], "region"] = "Z"
    return new


def test_new_levels_routes_to_a_group_without_a_refit_and_undo_redo_step_across_it(
    monkeypatch,
):
    model, X, _ = _grouped_region()
    fits = []
    monkeypatch.setattr(SuperGLM, "fit", lambda self, *args, **kwargs: fits.append(self) or self)
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.set_unseen("region", "Other")
    assert fits == []
    in_force = session.model
    # The opened model is never changed: the in-force model is a copy.
    assert in_force is not model and model._specs["region"].unseen == "error"
    assert in_force._specs["region"].unseen == "Other"
    new = _with_new_level(X)
    with pytest.warns(UserWarning, match=r"group 'Other'.*\['Z'\] over 5 row\(s\)"):
        routed = in_force.predict(new)
    assert np.array_equal(routed, in_force.predict(new.replace({"region": {"Z": "C"}})))
    assert timeline_payload(session)[-2]["label"] == "New levels → Other"
    assert timeline_payload(session)[-2]["status"] == "edit"
    assert undo_redo_payload(session)["undo"] == "New levels → Other"
    assert session_payload(session)["region"]["unseen"] == {
        "policy": "Other",
        "choices": [
            {"value": "error", "label": "Refuse"},
            {"value": "base", "label": "Reference"},
            {"value": "Other", "label": "Other"},
        ],
        "reason": None,
    }

    session.undo()
    assert session.model is model
    assert undo_redo_payload(session) == {"undo": None, "redo": "New levels → Other"}
    session.redo()
    assert session.model is in_force
    assert fits == []


def test_new_levels_takes_its_place_in_time_among_edits_and_waiting_changes():
    model, _, _ = _grouped_region()
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_indices("x", [3, 4, 5])
    session.shift("x", 0.1)
    session.stage_structural("collapse", "region", {"levels": ["A", "B"]})
    session.undo()  # the collapse waits no longer; its future is the redo
    session.set_unseen("region", "base")
    assert session.pending_redo == []
    session.stage_structural("shape", "x", {"lo": 2.0, "hi": 6.0, "degree": 1})
    # Undo takes back the latest first: the waiting shape, the choice, then the edit.
    session.undo()
    assert len(session.pending) == 0 and session.model._specs["region"].unseen == "base"
    session.undo()
    assert session.model is model and session.edited_terms() == ["x"]
    session.undo()
    assert session.edited_terms() == []


def test_new_levels_carries_through_a_refit_and_comes_back_with_its_undo():
    model, _, _ = _grouped_region()
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.set_unseen("region", "Other")
    chosen = session.model
    session.stage_structural("shape", "x", {"lo": 2.0, "hi": 6.0, "degree": 1})
    session.refit_pending(method="fit")
    assert session.model._specs["region"].unseen == "Other"
    # A change to the term itself is built on the in-force spec, so it keeps the choice too.
    regrouped = EditorSession.from_model(session.model, terms=["region"])
    regrouped.stage_structural("collapse", "region", {"levels": ["A", "B"]})
    regrouped.refit_pending(method="fit")
    assert regrouped.model._specs["region"].unseen == "Other"
    # Run CV and Final fit refit the in-force model's declaration.
    assert session.model.clone_unfitted()._specs["region"].unseen == "Other"
    assert chosen.clone_unfitted()._specs["region"].unseen == "Other"
    session.undo()  # the Refit: the shape waits again
    assert session.model is chosen and len(session.pending) == 1
    session.undo()  # the waiting shape
    assert session.model is chosen and session.pending == []
    session.undo()  # the choice
    assert session.model is model
    # The opened model's declaration was never touched either.
    assert model.clone_unfitted()._specs["region"].unseen == "error"


_FIT_OUTPUTS = ("_fit_mu", "_fit_null_mu", "_fit_stats", "_fit_inference_info", "_coef_covariance")


def _arrays(value, path, seen=None):
    """Each array in a fit output, by its path: in a dict, list, tuple or object, or the output itself."""
    seen = set() if seen is None else seen
    if isinstance(value, np.ndarray):
        yield path, value
        return
    if id(value) in seen or isinstance(value, type):
        return
    seen.add(id(value))
    if isinstance(value, dict):
        for key, item in value.items():
            yield from _arrays(item, f"{path}[{key!r}]", seen)
    elif isinstance(value, list | tuple):
        for index, item in enumerate(value):
            yield from _arrays(item, f"{path}[{index}]", seen)
    else:
        state = dict(getattr(value, "__dict__", None) or {})
        for klass in type(value).__mro__:
            slots = klass.__dict__.get("__slots__", ())
            for name in (slots,) if isinstance(slots, str) else slots:
                if name not in ("__dict__", "__weakref__") and hasattr(value, name):
                    state[name] = getattr(value, name)
        for name, item in state.items():
            yield from _arrays(item, f"{path}.{name}", seen)


@pytest.mark.pins_behaviour
def test_new_levels_shares_the_fits_row_state_instead_of_copying_it_per_choice():
    """Pins that an unseen-level choice shares read-only fit arrays with the source model and binds ``metrics()`` to the copy's own fit record.

    Each choice's model stays in the history, so copying row-length state
    (fitted means, inference, metrics) per choice would add up. The copy reads
    the same memory through read-only views: the inference state and
    coefficient covariance computed after the fit was published stay writeable
    on the model itself, and a write through the choice's model must not reach
    it.
    """
    model, X, y = _grouped_region()
    # Override compact_editor_sessions so covariance and inference state exist to share.
    session = EditorSession.from_model(
        model, terms=["region", "x"], train_data=(X, y), with_se=True
    )
    model.metrics(X, y)
    fit_outputs = _FIT_OUTPUTS
    assert all(name in vars(model) for name in fit_outputs)
    assert model._fit_metrics_cache is not None

    sources = {
        path: array for name in fit_outputs for path, array in _arrays(vars(model)[name], name)
    }
    writeable = {path: array.flags.writeable for path, array in sources.items()}
    assert writeable["_coef_covariance[0]"] and writeable["_fit_inference_info['XtWX_inv']"]

    session.set_unseen("region", "Other")

    chosen = session.model
    assert vars(chosen)["_fit_stats"] == vars(model)["_fit_stats"]
    shared = {
        path: array for name in fit_outputs for path, array in _arrays(vars(chosen)[name], name)
    }
    assert shared.keys() == sources.keys()
    for path, array in shared.items():
        assert array.size == 0 or np.shares_memory(array, sources[path]), path
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0
    # The model's own arrays keep their flags, so its own writes still work.
    assert {path: array.flags.writeable for path, array in sources.items()} == writeable
    # The metrics cache is bound to its model: the copy builds its own when asked.
    assert chosen._fit_metrics_cache is None
    rebuilt, source = chosen.metrics(X, y), model.metrics(X, y)
    assert vars(rebuilt._model) is vars(chosen)  # Bound to the copy's own fit record.
    assert (rebuilt.deviance, rebuilt.aic) == (source.deviance, source.aic)
    # The prediction plan holds the specs, so the copy's reads its own policy.
    [region] = [term for term in chosen._prediction_plan["features"] if term["name"] == "region"]
    assert region["spec"] is chosen._specs["region"] and region["spec"].unseen == "Other"
    assert model._specs["region"].unseen == "error"
    new = _with_new_level(X)
    seen = (new["region"] != "Z").to_numpy()
    assert np.array_equal(chosen.predict(new[seen]), model.predict(new[seen]))
    with pytest.warns(UserWarning, match=r"group 'Other'"):
        routed = chosen.predict(new)
    assert np.array_equal(routed, model.predict(new.replace({"region": {"Z": "C"}})))


def test_new_levels_on_a_structured_fit_shares_no_state_the_choice_can_write():
    """A structured fit's covariance is objects over a factor, and the choice still cannot write it.

    With a random effect, ``fit_reml``'s structured solver keeps the
    covariance as accessor objects over its factor, not as arrays in a dict.
    The choice reads the factor's memory through read-only views and holds
    its own objects, so neither an array write nor an attribute write
    through the choice's model reaches the model it was made from.
    """
    rng = np.random.default_rng(862)
    broker = rng.permutation(np.repeat(np.arange(18), 18))
    x = rng.normal(size=broker.size)
    region = rng.choice(["A", "B", "C"], broker.size)
    offset = np.log(rng.uniform(0.5, 1.8, broker.size))
    effect = rng.normal(scale=0.3, size=18)[broker]
    y = rng.poisson(np.exp(offset - 0.3 + 0.2 * x + 0.1 * (region == "B") + effect)).astype(float)
    X = pd.DataFrame({"x": x, "region": region, "broker": [f"b{i}" for i in broker]})
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        direct_solve="structured",
        features={"x": Numeric(), "region": Categorical(base="first"), "broker": RandomEffect()},
    )
    model.fit_reml(X, y, offset=offset, max_reml_iter=4)
    inference = model._fit_inference_info
    assert inference["structured_covariance"] and model._coef_covariance is not None
    fit_outputs = _FIT_OUTPUTS
    sources = [array for name in fit_outputs for _, array in _arrays(vars(model)[name], name)]
    writeable = [array.flags.writeable for array in sources]
    assert any(writeable)

    session = EditorSession.from_model(model, terms=["region"], train_data=(X, y, None, offset))
    session.set_unseen("region", "base")

    chosen = session.model
    shared = [
        array
        for name in fit_outputs
        for _, array in _arrays(vars(chosen)[name], name)
        if array.size and any(np.shares_memory(array, source) for source in sources)
    ]
    assert shared
    for array in shared:
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0
    assert [array.flags.writeable for array in sources] == writeable
    covariance = chosen._fit_inference_info["XtWX_inv_aug"]
    assert covariance is not inference["XtWX_inv_aug"]
    covariance.scale = 99.0
    assert inference["XtWX_inv_aug"].scale == 1.0
    covariance.scale = 1.0
    # The choice's own objects answer as the model's do.
    relativities = chosen.relativities(with_se=True)
    for term, table in model.relativities(with_se=True).items():
        pd.testing.assert_frame_equal(relativities[term], table)
    assert str(chosen.summary()) == str(model.summary())


def test_new_levels_is_offered_on_plain_categoricals_only(banded):
    model, _, _ = _grouped_region()
    session = EditorSession.from_model(model, terms=["region", "x"])
    assert session_payload(session)["x"]["unseen"] is None
    with pytest.raises(EditorTypeError) as refused:
        session.set_unseen("x", "base")
    assert str(refused.value) == _NOT_CATEGORICAL.format(term="x")
    ordered = EditorSession.from_model(banded[0], terms=["band"])
    assert session_payload(ordered)["band"]["unseen"] is None
    with pytest.raises(EditorTypeError) as refused:
        ordered.set_unseen("band", "base")
    assert str(refused.value) == _NOT_CATEGORICAL.format(term="band")
    assert ordered.history == [] and session.history == []


def test_new_levels_can_go_back_to_the_one_level_group_the_model_opened_with():
    """The model sends new levels to B, a group of one level of its own name.

    Only groups that merge or rename levels are offered, so once the choice
    moved away from B (to Reference) the control no longer listed it and
    set_unseen refused it: only Undo could bring it back.
    """
    from superglm.editor.unseen import unseen_payload

    model, _, _ = _grouped_region(unseen="B")
    session = EditorSession.from_model(model, terms=["region", "x"])

    session.set_unseen("region", "base")
    offered = [choice["value"] for choice in unseen_payload(session, "region")["choices"]]
    session.set_unseen("region", "B")

    assert offered == ["error", "base", "Other", "B"]
    assert session.model._specs["region"].unseen == "B"
    # A level the model never sent new levels to is still not a group.
    with pytest.raises(EditorValueError):
        session.set_unseen("region", "A")


def test_new_levels_refuses_a_label_that_is_not_one_of_its_groups():
    model, _, _ = _grouped_region()
    session = EditorSession.from_model(model, terms=["region", "x"])
    for choice in ("Rest", "A", 3):
        with pytest.raises(EditorValueError) as refused:
            session.set_unseen("region", choice)
        assert str(refused.value) == (
            f"{choice!r} is not a group of 'region'. Choose Refuse, Reference or one of its groups."
        )
    # Choosing the policy in force changes nothing and adds no entry.
    session.set_unseen("region", "error")
    assert session.history == [] and session.model is model


def test_new_levels_waits_for_a_refit_of_its_terms_waiting_changes():
    model, _, _ = _grouped_region()
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.stage_structural("set_reference", "region", {"level": "B"})
    sentence = (
        "Refit or undo the waiting changes to 'region' before choosing where its new levels go."
    )
    assert session_payload(session)["region"]["unseen"]["reason"] == sentence
    with pytest.raises(EditorValueError) as refused:
        session.set_unseen("region", "Other")
    assert str(refused.value) == sentence
    session.refit_pending(method="fit")
    session.set_unseen("region", "Other")
    assert session.model._specs["region"].unseen == "Other"


def test_new_levels_refuses_a_term_an_interaction_uses():
    rng = np.random.default_rng(20261005)
    region = rng.choice(["A", "B", "C"], 160)
    x = rng.uniform(0.0, 10.0, 160)
    y = 0.4 + 0.1 * (region == "B") + 0.05 * x + rng.normal(0.0, 0.05, 160)
    X = pd.DataFrame({"region": region, "x": x})
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={"region": Categorical(base="first"), "x": Spline(n_knots=5)},
        interactions=[("x", "region")],
    )
    model.fit(X, y)
    session = EditorSession.from_model(model, terms=["region", "x"])
    sentence = (
        "Cannot choose where new levels go for term 'region' because it is used by "
        "interaction(s): x:region. Refit a model without those interactions first."
    )
    assert session_payload(session)["region"]["unseen"]["reason"] == sentence
    with pytest.raises(EditorValueError) as refused:
        session.set_unseen("region", "base")
    assert str(refused.value) == sentence


@pytest.mark.parametrize(
    ("operation", "levels"),
    [("collapse", ["B", "C"]), ("ungroup", ["C", "D"])],
    ids=["collapse", "ungroup"],
)
def test_a_waiting_change_that_removes_the_new_levels_group_is_refused(operation, levels):
    model, _, _ = _grouped_region(unseen="Other")
    session = EditorSession.from_model(model, terms=["region", "x"])
    with pytest.raises(EditorValueError) as refused:
        session.stage_structural(operation, "region", {"levels": levels})
    assert str(refused.value) == (
        "New levels of 'region' go to the group 'Other', which that change would remove. "
        "Choose where new levels go first, then make the change."
    )
    assert session.pending == []


def test_reset_keeps_the_new_levels_choice():
    model, _, _ = _grouped_region()
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_levels("region", ["A"])
    session.shift("region", 0.1)
    session.set_unseen("region", "Other")
    session.clear_selection("region")
    session.reset("region")
    assert session.edited_terms() == []
    assert session.model._specs["region"].unseen == "Other"
    assert [record.label for record in session.history] == ["New levels → Other"]
    session.undo()
    assert session.model is model


def test_a_saved_session_leaves_the_new_levels_choice_to_the_model_and_load_says_so(tmp_path):
    # The artifact holds curve edits; the model passed to load holds the policy.
    model, _, _ = _grouped_region()
    session = EditorSession.from_model(model, terms=["region", "x"])
    session.select_indices("x", [3, 4])
    session.shift("x", 0.1)
    session.set_unseen("region", "Other")
    session.save(tmp_path / "session.json")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = EditorSession.load(tmp_path / "session.json", model=model)
    assert [str(w.message) for w in caught if "edit file" in str(w.message)] == [
        "The edit file holds curve edits only, so these changes were not restored: "
        "New levels → Other in region. Pass the model they produced to load, or make them again."
    ]
    assert [record.operation for record in loaded.history] == ["shift"]


def test_new_levels_moves_the_model_revision_so_new_level_metrics_refresh():
    # Validation rows hold a level the fit never saw: base rates it at the
    # reference, Other at Other's effect, so the validation deviance moves.
    from superglm.editor.metrics import compute_dataset_metrics

    model, X, y = _grouped_region(unseen="base")
    validation = _with_new_level(X, rows=20)
    session = EditorSession.from_model(
        model, terms=["region", "x"], validation_data=(validation, y[:40])
    )
    widget = EditorWidget(session)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            before = widget._metrics("deviance", dataset="validation")
            revision = session.model_revision
            state = widget._set_unseen("region", "Other")
            after = widget._metrics("deviance", dataset="validation")
            expected = compute_dataset_metrics(
                session.model, session._evaluation_data["validation"]
            )["deviance"]
    finally:
        widget.close()
    assert state["model_revision"] > revision
    assert state["terms"]["region"]["unseen"]["policy"] == "Other"
    assert after["edited"] == pytest.approx(expected, rel=0.0, abs=0.0)
    assert after["edited"] != before["edited"]


def test_widget_http_set_unseen_returns_the_state_and_refuses_with_its_sentence(tmp_path):
    model, _, _ = _grouped_region()
    session = EditorSession.from_model(model, terms=["region", "x"])
    widget = session.widget()
    try:
        state = _post_json(f"{widget.url}/set_unseen", {"term": "region", "unseen": "Other"})
        with pytest.raises(urllib.error.HTTPError) as refused:
            _post_json(f"{widget.url}/set_unseen", {"term": "x", "unseen": "base"})
        body = json.loads(refused.value.read().decode("utf-8"))
        saved = _post_json(
            f"{widget.url}/export_file",
            {"format": "structure", "directory": str(tmp_path), "filename": "book"},
        )
    finally:
        widget.close()
    assert state["terms"]["region"]["unseen"]["policy"] == "Other"
    assert state["timeline"][-2]["label"] == "New levels → Other"
    assert body == {"error": _NOT_CATEGORICAL.format(term="x")}
    assert read_structure(saved["path"]).features["region"].unseen == "Other"
