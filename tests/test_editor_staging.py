"""Editor staging: waiting structural changes, one Refit, carried edits, history ids and notes."""

from __future__ import annotations

import functools
import io
import json
import re
import urllib.error
import warnings
from datetime import UTC, datetime

import joblib
import numpy as np
import pandas as pd
import pytest

from superglm import Categorical, Spline, SuperGLM, collapse_levels
from superglm.editor import EditorSession
from superglm.editor import session as session_module
from superglm.editor import staging as staging_module
from superglm.editor import widget as widget_module
from superglm.editor._types import new_step_id
from superglm.editor.collapse import (
    clone_with_replaced_features,
    collapsed_feature_spec,
    reference_feature_spec,
    ungrouped_feature_spec,
)
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.editor.payloads import timeline_payload, undo_redo_payload
from superglm.editor.refit import fit_refit_model
from superglm.editor.shapes import shaped_feature_spec
from superglm.editor.terms import native_log_effect_values
from superglm.model_code import term_block
from tests.test_editor import _post_json

pytestmark = pytest.mark.usefixtures("pooled_editor_server")

BRANDS = ["B1", "B2", "B10", "B11", "B12"]


@pytest.fixture(scope="module")
def book():
    """A small motor book: a brand factor, an area factor and a driver-age spline."""
    rng = np.random.default_rng(20261003)
    n = 360
    brand = rng.choice(BRANDS, n, p=[0.3, 0.25, 0.15, 0.15, 0.15])
    area = rng.choice(["A", "B", "C", "D"], n)
    age = rng.uniform(18.0, 80.0, n)
    effects = dict(zip(BRANDS, [0.0, 0.1, 0.25, 0.22, -0.1], strict=True))
    y = (
        0.5
        + np.array([effects[b] for b in brand])
        + 0.1 * (area == "C")
        + 0.2 * np.sin(age / 15.0)
        + rng.normal(0.0, 0.05, n)
    )
    X = pd.DataFrame({"brand": brand, "area": area, "age": age})
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={
            "brand": Categorical(base="first"),
            "area": Categorical(base="first"),
            "age": Spline(kind="ps", n_knots=6),
        },
    )
    model.fit(X, y)
    return model, X, y


def _term(model, name):
    return EditorSession.from_model(model, terms=[name], with_se=False).terms[name]


def _at(term, *labels):
    return np.array([term.levels.index(label) for label in labels], dtype=np.intp)


def _session(model, centering="native"):
    return EditorSession.from_model(
        model, terms=["brand", "area", "age"], centering=centering, with_se=False
    )


def _count_fits(monkeypatch) -> list[object]:
    """Every refit the session fits, recorded; each still fits."""
    fits: list[object] = []
    fit = session_module.fit_refit_model

    def counted(*args, **kwargs):
        fits.append(args[1])
        return fit(*args, **kwargs)

    monkeypatch.setattr(session_module, "fit_refit_model", counted)
    return fits


def _refused(url: str, body: dict) -> str:
    """The fixed sentence a 400 answer carries."""
    with pytest.raises(urllib.error.HTTPError) as error:
        _post_json(url, body)
    assert error.value.code == 400
    return json.loads(error.value.read().decode("utf-8"))["error"]


def test_a_reference_can_name_the_group_a_waiting_collapse_made(book):
    model, X, _ = book
    brand = _term(model, "brand")
    collapsed, _ = collapsed_feature_spec(model, brand, _at(brand, "B10", "B11"), X=X)
    pinned, step = reference_feature_spec(model, brand, "B10+B11", X=X, draft_spec=collapsed)
    assert (pinned.base, step["level"]) == ("B10+B11", "B10+B11")
    assert pinned._grouping.group_to_originals["B10+B11"] == ["B10", "B11"]


def test_keep_reference_keeps_the_waiting_reference_not_the_fitted_one(book):
    model, X, _ = book
    brand = _term(model, "brand")
    assert model._specs["brand"]._base_level == "B1"
    pinned, _ = reference_feature_spec(model, brand, "B2", X=X)
    collapsed, _ = collapsed_feature_spec(
        model, brand, _at(brand, "B10", "B11"), X=X, draft_spec=pinned, keep_reference=True
    )
    assert collapsed.base == "B2"
    again, _ = collapsed_feature_spec(
        model, brand, _at(brand, "B1", "B12"), X=X, draft_spec=collapsed, keep_reference=True
    )
    assert again.base == "B2"
    ungrouped, _ = ungrouped_feature_spec(
        model, brand, _at(brand, "B10"), X=X, draft_spec=again, keep_reference=True
    )
    assert ungrouped.base == "B2"


def test_keep_reference_after_a_waiting_change_that_let_the_policy_choose(book):
    model, X, _ = book
    brand = _term(model, "brand")
    loose, _ = collapsed_feature_spec(
        model, brand, _at(brand, "B10", "B11"), X=X, keep_reference=False
    )
    assert loose.base == "first"
    kept, _ = collapsed_feature_spec(
        model, brand, _at(brand, "B2", "B12"), X=X, draft_spec=loose, keep_reference=True
    )
    # The draft still has B1, the reference in force, so this step pins it.
    assert kept.base == "B1"
    # A waiting change that let the policy choose took B1 into a group, so the
    # reference in force is gone from the draft and the draft's policy stands.
    merged, _ = collapsed_feature_spec(
        model, brand, _at(brand, "B1", "B12"), X=X, keep_reference=False
    )
    after, _ = collapsed_feature_spec(
        model, brand, _at(brand, "B10", "B11"), X=X, draft_spec=merged, keep_reference=True
    )
    assert after.base == "first"


@pytest.mark.parametrize("operation", ["collapse", "ungroup"])
def test_a_reference_the_policy_chooses_again_is_not_called_kept(operation):
    """A keep-reference step on a draft whose policy chooses again keeps nothing.

    The first change lets the policy choose and takes B1, the reference in
    force, into a group; the second, with keep-reference on, hands that policy
    on. At the Refit the policy picks another level, so the chip must name
    the policy, not "kept".
    """
    from superglm.editor.collapse import KEPT_REFERENCE_ATTRIBUTE
    from superglm.editor.payloads import _reference_payload

    rng = np.random.default_rng(5)
    n = 600
    brand = rng.choice(BRANDS, n, p=[0.30, 0.05, 0.25, 0.25, 0.15])
    y = 0.5 + 0.1 * (brand == "B2") + rng.normal(0.0, 0.05, n)
    X = pd.DataFrame({"brand": brand, "age": rng.uniform(18.0, 80.0, n)})
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        spline_penalty=0.1,
        features={"brand": Categorical(base="most_exposed"), "age": Spline(n_knots=5)},
    ).fit(X, y)
    session = EditorSession.from_model(model, terms=["brand", "age"], train_data=(X, y))
    assert _reference_payload(session, "brand") == {"level": "B1", "policy": "most_exposed"}

    session.stage_structural("collapse", "brand", {"levels": ["B1", "B2"]}, keep_reference=False)
    if operation == "collapse":
        session.stage_structural(
            "collapse", "brand", {"levels": ["B10", "B11"]}, keep_reference=True
        )
    else:
        session.stage_structural(
            "collapse", "brand", {"levels": ["B10", "B11", "B12"]}, keep_reference=False
        )
        session.stage_structural("ungroup", "brand", {"levels": ["B12"]}, keep_reference=True)
    draft = session.draft_spec("brand")
    assert draft.base == "most_exposed"
    assert not getattr(draft, KEPT_REFERENCE_ATTRIBUTE, False)
    session.refit_pending(method="fit")

    assert _reference_payload(session, "brand") == {
        "level": "B10+B11",
        "policy": "most_exposed",
    }


def test_keep_reference_finds_its_level_again_when_a_waiting_group_breaks_up(book):
    model, X, y = book
    # B2 sorts after B10 and B11, so a tie settled by order alone would lose it.
    in_force = clone_with_replaced_features(model, {"brand": Categorical(base="B2")})
    fit_refit_model(model, in_force, method="fit", X=X, y=y)
    brand = _term(in_force, "brand")
    collapsed, _ = collapsed_feature_spec(in_force, brand, _at(brand, "B10", "B2"), X=X)
    assert collapsed.base == "B10+B2"
    # Ungrouping the whole group leaves every member on its own: B2 is the reference again.
    dissolved, _ = ungrouped_feature_spec(
        in_force, brand, _at(brand, "B10", "B2"), X=X, draft_spec=collapsed
    )
    assert dissolved._grouping is None and dissolved.base == "B2"
    # Taking B2 into a new group leaves B10 alone: the reference goes with B2.
    moved, _ = collapsed_feature_spec(
        in_force, brand, _at(brand, "B2", "B11"), X=X, draft_spec=collapsed
    )
    assert moved.base == "B11+B2"
    # A waiting reference is the one kept, not the one in force (B1 in the book).
    term = _term(model, "brand")
    pinned, _ = reference_feature_spec(model, term, "B2", X=X)
    grouped, _ = collapsed_feature_spec(model, term, _at(term, "B1", "B2"), X=X, draft_spec=pinned)
    dissolved, _ = ungrouped_feature_spec(
        model, term, _at(term, "B1", "B2"), X=X, draft_spec=grouped
    )
    assert dissolved.base == "B2"


@pytest.mark.parametrize("staged", [True, False], ids=["waiting", "refitted-at-once"])
def test_keep_reference_keeps_the_reference_through_its_own_group_and_back(staged):
    rng = np.random.default_rng(20261005)
    code = rng.choice([1, 2, 3, 10], 150)
    y = 0.5 + 0.1 * (code == 2) - 0.1 * (code == 10) + rng.normal(0.0, 0.05, 150)
    X = pd.DataFrame({"code": code})
    model = SuperGLM(
        family="gaussian", selection_penalty=0.0, features={"code": Categorical(base=3)}
    )
    model.fit(X, y)
    session = EditorSession.from_model(model, terms=["code"])
    if staged:
        session.stage_structural("collapse", "code", {"levels": ["1", "3"]})
        session.stage_structural("ungroup", "code", {"levels": ["1", "3"]})
        session.refit_pending(method="fit")
    else:
        session.select_levels("code", ["1", "3"])
        session.replace_with_collapsed_levels("code", method="fit")
        # A second group keeps the ungroup from reusing the fit before the collapse.
        session.select_levels("code", ["2", "10"])
        session.replace_with_collapsed_levels("code", method="fit")
        session.select_levels("code", ["1", "3"])
        session.replace_with_ungrouped_levels("code", method="fit")
    # Ungrouped, the reference is native (3); beside a group, the fit spells it as text.
    assert session.model._specs["code"]._base_level == (3 if staged else "3")


def test_collapse_and_ungroup_keep_the_level_universe_and_the_unseen_policy():
    rng = np.random.default_rng(20261004)
    area = rng.choice(["A", "B", "C", "D"], 150)
    y = 0.5 + 0.1 * (area == "B") + rng.normal(0.0, 0.05, 150)
    X = pd.DataFrame({"area": area})
    declared = ["A", "B", "C", "D", "E"]
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"area": Categorical(base="first", levels=declared, unseen="base")},
    )
    with pytest.warns(UserWarning, match="pinned to base"):
        model.fit(X, y)
    term = _term(model, "area")
    collapsed, _ = collapsed_feature_spec(model, term, _at(term, "B", "C"), X=X)
    ungrouped, _ = ungrouped_feature_spec(
        model, term, _at(term, "B", "C"), X=X, draft_spec=collapsed
    )
    for spec in (collapsed, ungrouped):
        assert (spec._declared_levels, spec.unseen) == (declared, "base")


def test_a_collapse_on_a_frame_bound_universe_declares_the_labels_its_grouping_maps():
    # bind_levels binds the frame's labels, A, B and C; the grouping also maps
    # D, which the frame lacks, and the bound term scores D through its group.
    # The rebuilt term declares its universe, and a declaration names every
    # label its grouping maps, so D is declared too and still scores as CD.
    rng = np.random.default_rng(20261006)
    brand = rng.choice(["A", "B", "C"], 150)
    y = 0.5 + 0.1 * (brand == "C") + rng.normal(0.0, 0.05, 150)
    X = pd.DataFrame({"brand": brand})
    grouping = collapse_levels(brand, groups={"CD": ["C", "D"]}, order=["A", "B", "C", "D"])
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"brand": Categorical(base="A", grouping=grouping)},
    ).bind_levels(X)
    model.fit(X, y)
    session = EditorSession.from_model(model, terms=["brand"])

    session.stage_structural("collapse", "brand", {"levels": ["A", "B"]})
    session.refit_pending(method="fit")

    assert session.model._specs["brand"]._declared_levels == ["A", "B", "C", "D"]
    d, c = session.model.predict(pd.DataFrame({"brand": ["D", "C"]}))
    assert d == c


def test_a_collapse_of_the_bound_reference_without_keeping_it_refits():
    # bind_levels pins the most-exposed level, A, as the reference. Collapsing
    # A and B without keeping the reference leaves the rebuilt term's base
    # "most_exposed", which resolves again on the groups: the old binding's A
    # is no longer a level. The binding of the term no change touched stays.
    weights = np.tile([4.0, 2.0, 1.0, 1.0], 30)
    X = pd.DataFrame(
        {"brand": np.tile(["A", "B", "C", "D"], 30), "area": np.repeat(["X", "Y"], 60)}
    )
    y = np.tile([1.0, 2.0, 4.0, 3.0], 30) + 0.5 * (X["area"] == "Y")
    model = SuperGLM(
        family="gaussian",
        selection_penalty=0.0,
        features={"brand": Categorical(), "area": Categorical()},
    ).bind_levels(X, sample_weight=weights)
    model.fit(X, y, sample_weight=weights)
    assert model._specs["brand"]._base_level == "A"
    session = EditorSession.from_model(model, terms=["brand"])

    session.stage_structural("collapse", "brand", {"levels": ["A", "B"]}, keep_reference=False)
    session.refit_pending(method="fit")

    fitted = session.model._specs["brand"]
    assert (fitted._levels, fitted._base_level) == (["A+B", "C", "D"], "A+B")
    assert [name for name, _binding in session.model._level_bindings] == ["area"]


def test_load_names_the_structural_steps_the_edit_file_did_not_restore(book, tmp_path):
    model, _, _ = book
    session = _session(model)
    # An edit before the Refit is carried over it as a step of its own. The
    # carried curve is a curve edit, which the file holds, so it is not named.
    session.select_indices("area", [2])
    session.shift("area", 0.05)
    session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.refit_pending(method="fit")
    assert [step.operation for step in session.structure_history] == [
        "refit_pending",
        "carry_edits",
    ]
    session.select_indices("area", [1])
    session.shift("area", 0.1)
    session.stage_structural("shape", "age", {"lo": 30.0, "hi": 45.0, "degree": 1})
    path = tmp_path / "session.json"
    session.save(path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = EditorSession.load(path, model=session.model)

    assert [str(w.message) for w in caught if "edit file" in str(w.message)] == [
        "The edit file holds curve edits only, so these changes were not restored: "
        "collapse B10 + B11 in brand; Line 30–45 in age (waiting). Pass the model they "
        "produced to load, or make them again."
    ]
    assert (loaded.pending, loaded.structure_history) == ([], [])
    assert [record.operation for record in loaded.history] == ["shift"]
    # Both area edits are back: the carried one and the one made after the Refit.
    restored = loaded.terms["area"]
    assert np.array_equal(restored.edited_log_effect, session.terms["area"].edited_log_effect)
    moved = restored.edited_log_effect != restored.original_log_effect
    assert moved[[1, 2]].all()


def test_load_does_not_name_what_a_revert_to_the_original_model_undid(book, tmp_path):
    """A revert puts the opened model back in force; load against it restores the session.

    The collapse, the New levels choice made on it and the revert itself
    change nothing the opened model lacks, so the warning names only the
    waiting change made since.
    """
    model, _, _ = book
    session = _session(model)
    session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.refit_pending(method="fit")
    group = next(label for label in session.model._specs["brand"]._levels if "+" in label)
    session.set_unseen("brand", group)
    session.revert_to_reference_model()
    assert session.model is model
    session.select_indices("area", [1])
    session.shift("area", 0.1)
    session.stage_structural("shape", "age", {"lo": 30.0, "hi": 45.0, "degree": 1})
    path = tmp_path / "session.json"
    session.save(path)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        loaded = EditorSession.load(path, model=model)

    assert [str(w.message) for w in caught if "edit file" in str(w.message)] == [
        "The edit file holds curve edits only, so these changes were not restored: "
        "Line 30–45 in age (waiting). Pass the model they produced to load, or make them again."
    ]
    restored = loaded.terms["area"]
    assert np.array_equal(restored.edited_log_effect, session.terms["area"].edited_log_effect)


@functools.cache
def _legacy_declared_grouping_model():
    """A model as superglm 0.36.1 left it: levels=A, B, C while its grouping also maps D.

    Construction refuses that declaration now. A model pickled before then
    keeps it, fits rows holding D as the group Other and scores D there, so
    the term is built as that older constructor left it.
    """
    rng = np.random.default_rng(2)
    n = 300
    X = pd.DataFrame({"t": rng.choice(list("ABC"), n), "age": rng.uniform(18.0, 80.0, n)})
    y = rng.poisson(np.exp(-1.0 + 0.2 * (X["t"] == "B"))).astype(np.float64)
    legacy = Categorical(base="A", levels=list("ABC"))
    legacy._grouping = collapse_levels(list("ABCD"), groups={"Other": ["C", "D"]})
    model = SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        features={"t": legacy, "age": Spline(kind="bs", n_knots=5)},
    ).fit(X, y)
    return model, X, y


@pytest.mark.parametrize(
    ("operation", "params", "levels"),
    [
        ("set_reference", {"level": "B"}, ["A", "B", "Other"]),
        ("collapse", {"levels": ["A", "B"]}, ["A+B", "Other"]),
    ],
)
def test_a_term_declared_before_the_grouping_check_can_still_be_restructured(
    operation, params, levels
):
    model, X, y = _legacy_declared_grouping_model()
    session = EditorSession.from_model(model, terms=["t", "age"], train_data=(X, y))

    session.stage_structural(operation, "t", params)
    session.refit_pending(method="fit")

    spec = session.model._specs["t"]
    assert spec._levels == levels
    # D is declared now, as the older term accepted it, and still scores as Other.
    assert [str(level) for level in spec._declared_levels] == ["A", "B", "C", "D"]
    d, c = session.model.predict(pd.DataFrame({"t": ["D", "C"], "age": [40.0, 40.0]}))
    assert d == c


def test_ungrouping_to_no_groups_gives_an_integer_reference_its_native_type():
    rng = np.random.default_rng(20261005)
    code = rng.choice([1, 2, 3, 10], 150)
    y = 0.5 + 0.1 * (code == 2) - 0.1 * (code == 10) + rng.normal(0.0, 0.05, 150)
    X = pd.DataFrame({"code": code})
    model = SuperGLM(
        family="gaussian", selection_penalty=0.0, features={"code": Categorical(base=3)}
    )
    model.fit(X, y)
    term = _term(model, "code")
    collapsed, _ = collapsed_feature_spec(model, term, _at(term, "1", "2"), X=X)
    # A grouped design speaks the grouping's labels, which are text.
    assert collapsed.base == "3"
    ungrouped, _ = ungrouped_feature_spec(
        model, term, _at(term, "1", "2"), X=X, draft_spec=collapsed
    )
    assert ungrouped._grouping is None
    assert type(ungrouped.base) is int and ungrouped.base == 3
    refit = clone_with_replaced_features(model, {"code": ungrouped})
    fit_refit_model(model, refit, method="fit", X=X, y=y)
    assert refit._specs["code"]._base_level == 3
    # The draft itself is never fitted: the clone fitted a copy.
    assert ungrouped._levels == []


def test_two_waiting_shapes_on_one_spline_compose_on_the_fitted_knots(book):
    model, X, _ = book
    fitted = model._specs["age"]
    first, _ = shaped_feature_spec(model, "age", lo=30.0, hi=45.0, degree=1, X=X)
    second, step = shaped_feature_spec(
        model, "age", lo=60.0, hi=70.0, degree=0, X=X, draft_spec=first
    )
    assert [(r.lo, r.hi, r.degree) for r in second.polynomial_ranges] == [
        (30.0, 45.0, 1),
        (60.0, 70.0, 0),
    ]
    np.testing.assert_array_equal(second._explicit_knots, fitted.fitted_base_knots)
    assert second._explicit_boundary == fitted.fitted_boundary
    assert step["label"] == "Flat 60–70 in age"
    # A third is painted over the waiting Line, which keeps the part outside it.
    third, step = shaped_feature_spec(
        model, "age", lo=40.0, hi=50.0, degree=0, X=X, draft_spec=second
    )
    assert [(r.lo, r.hi, r.degree) for r in third.polynomial_ranges] == [
        (30.0, 40.0, 1),
        (40.0, 50.0, 0),
        (60.0, 70.0, 0),
    ]
    assert step["label"] == "Flat 40–50 in age (trims Line 30–45 to 30–40)"


def test_step_ids_are_seven_hex_digits_unique_in_the_process():
    ids = [new_step_id() for _ in range(10_000)]
    assert len(set(ids)) == len(ids)
    assert all(re.fullmatch(r"[0-9a-f]{7}", step_id) for step_id in ids)


def test_the_session_stages_through_the_staging_module(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    calls: list[tuple] = []
    monkeypatch.setattr(
        staging_module, "stage_structural", lambda *args, **kwargs: calls.append(args)
    )
    session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    assert calls == [(session, "collapse", "brand", {"levels": ["B10", "B11"]})]


def test_staging_waits_without_fitting_or_moving_the_model_revision(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    fits = _count_fits(monkeypatch)
    revision, epoch = session.model_revision, session.edit_epoch
    curves = {name: term.edited_log_effect.copy() for name, term in session.terms.items()}

    staged = session.stage_structural("collapse", "brand", {"levels": ["B11", "B10"]})

    assert fits == [] and session.model is model
    assert (session.model_revision, session.edit_epoch) == (revision, epoch)
    for name, curve in curves.items():
        np.testing.assert_array_equal(session.terms[name].edited_log_effect, curve)
    assert session.pending == [staged]
    assert (staged.operation, staged.term, staged.label) == (
        "collapse",
        "brand",
        "collapse B10 + B11 in brand",
    )
    python = term_block("brand", staged.draft_spec)
    assert staged.params == {"levels": ["B10", "B11"], "group_label": "B10+B11", "python": python}
    assert staged.history_position == 0 and re.fullmatch(r"[0-9a-f]{7}", staged.step_id)
    assert session.draft_spec("brand") is staged.draft_spec
    assert session.draft_spec("area") is model._specs["area"]
    assert undo_redo_payload(session) == {"undo": staged.label, "redo": None}


@pytest.mark.parametrize(
    ("operation", "term", "params", "error", "message"),
    [
        (
            "shape",
            "age",
            {"lo": 33.0, "hi": 33.0, "degree": 1},
            EditorValueError,
            "Select at least two points to shape a range.",
        ),
        (
            "collapse",
            "brand",
            {"levels": ["B10", "B99"]},
            EditorKeyError,
            "Unknown level(s) for term 'brand': ['B99']",
        ),
        ("set_reference", "brand", {}, EditorValueError, "Missing required field: level."),
        ("merge", "brand", {}, EditorValueError, "Unknown structural change: 'merge'"),
    ],
)
def test_a_change_the_builder_refuses_is_refused_at_staging(
    book, operation, term, params, error, message
):
    model, _, _ = book
    session = _session(model)
    with pytest.raises(error) as caught:
        session.stage_structural(operation, term, params)
    assert caught.value.public_message == message
    assert session.pending == []


def test_undo_and_redo_follow_time_across_edits_and_waiting_changes(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    fits = _count_fits(monkeypatch)
    session.select_indices("age", [10, 11])
    session.shift("age", 0.1)
    staged = session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.select_levels("area", ["C"])
    session.shift("area", -0.1)
    age_edit, area_edit = session.history
    assert undo_redo_payload(session) == {"undo": "shift area", "redo": None}

    session.undo()
    assert [record.step_id for record in session.history] == [age_edit.step_id]
    assert session.pending == [staged]
    assert undo_redo_payload(session) == {"undo": staged.label, "redo": "shift area"}
    revision = session.model_revision
    session.undo()
    # A waiting change undone moves nothing: no fit, and no new model revision.
    assert session.pending == [] and session.pending_redo == [staged]
    assert session.model_revision == revision
    session.undo()
    assert session.history == [] and session.edited_terms() == []
    assert undo_redo_payload(session) == {"undo": None, "redo": "shift age"}

    session.redo()
    assert session.edited_terms() == ["age"] and session.pending == []
    revision = session.model_revision
    session.redo()
    assert session.pending == [staged] and session.model_revision == revision
    session.redo()
    assert [record.step_id for record in session.history] == [
        age_edit.step_id,
        area_edit.step_id,
    ]
    assert session.model is model and fits == []


def test_a_new_action_ends_the_future_of_an_undone_waiting_change(book):
    model, _, _ = book
    session = _session(model)
    session.select_levels("area", ["C"])
    session.shift("area", 0.1)
    session.undo()
    staged = session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    # Staging is a new action: the undone edit's future is gone.
    assert session.redo_stack == []
    session.undo()
    assert session.pending_redo == [staged]
    session.select_levels("area", ["C"])
    session.shift("area", 0.1)
    assert session.pending_redo == []
    session.redo()
    assert session.pending == []


def test_a_reset_keeps_a_waiting_change_in_its_place_among_the_edits(book):
    model, _, _ = book
    session = _session(model)
    session.select_indices("age", [10])
    session.shift("age", 0.1)
    staged = session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.select_levels("area", ["C"])
    session.shift("area", -0.1)
    session.clear_selection("age")
    session.reset("age")

    [area_edit] = session.history
    assert session.pending[0].step_id == staged.step_id
    assert session.pending[0].history_position == 0
    # The area edit came after the waiting collapse, so Undo takes it first.
    assert session.undo_target() is area_edit
    session.undo()
    assert session.undo_target().step_id == staged.step_id


def test_notes_survive_undo_and_redo_and_travel_in_the_history_records(book):
    model, _, _ = book
    session = _session(model)
    session.select_levels("area", ["C"])
    session.shift("area", 0.1)
    [edit] = session.history
    staged = session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.set_step_note(staged.step_id, "  One dealer network  ")
    session.set_step_note(edit.step_id, "Area C rated by hand")
    session.undo().undo().redo().redo()
    assert session.step_notes == {
        staged.step_id: "One dealer network",
        edit.step_id: "Area C rated by hand",
    }

    session.set_step_note(edit.step_id, "")
    records = session.editor_history_records()
    assert [(r["id"], r["operation"], r["status"], r["note"]) for r in records] == [
        (edit.step_id, "shift", "edit", None),
        (staged.step_id, "collapse", "waiting", "One dealer network"),
    ]
    assert (records[1]["message"], records[1]["term"]) == (staged.label, "brand")
    assert records[1]["predictor"] is None
    assert datetime.fromisoformat(records[0]["time"]).tzinfo == UTC
    with pytest.raises(EditorKeyError) as caught:
        session.set_step_note("not-an-id", "x")
    assert caught.value.public_message == "Unknown history entry."


def test_revert_sets_the_waiting_changes_aside_and_undo_brings_them_back(book):
    model, _, _ = book
    session = _session(model)
    staged = session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.revert_to_reference_model()
    assert session.pending == []
    session.undo()
    assert session.pending == [staged] and session.model is model


def test_re_profiling_waits_until_nothing_is_waiting(book):
    model, _, _ = book
    session = _session(model)
    session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    with pytest.raises(EditorValueError) as caught:
        session.reprofile_distribution("tweedie_p")
    assert caught.value.public_message == "Refit or undo the waiting changes before re-profiling."


def test_a_term_undo_keeps_a_waiting_change_in_its_place_among_the_edits(book):
    model, _, _ = book
    session = _session(model)
    session.select_indices("age", [10])
    session.shift("age", 0.1)
    staged = session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.select_levels("area", ["C"])
    session.shift("area", -0.1)
    session.undo("age")

    [area_edit] = session.history
    assert session.pending[0].history_position == 0
    # The area edit came after the waiting collapse, so Undo takes it first.
    assert session.undo_target() is area_edit
    # Redo puts the age edit back last, after both.
    session.redo()
    done, _ = session.timeline_items()
    assert [item.step_id for item, _ in done] == [
        staged.step_id,
        area_edit.step_id,
        session.history[-1].step_id,
    ]
    assert session.history[-1].term == "age"


def test_waiting_changes_on_two_terms_refit_in_one_fit_and_one_clone(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    fits = _count_fits(monkeypatch)
    clones: list[list[str]] = []
    clone = session_module.clone_with_replaced_features

    def spied(source, replacements, **kwargs):
        clones.append(sorted(replacements))
        return clone(source, replacements, **kwargs)

    monkeypatch.setattr(session_module, "clone_with_replaced_features", spied)
    session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.stage_structural("set_reference", "brand", {"level": "B10+B11"})
    session.stage_structural("shape", "age", {"lo": 30.0, "hi": 45.0, "degree": 1})

    step = session.refit_pending(method="fit")

    assert len(fits) == 1 and clones == [["age", "brand"]]
    brand = session.model._specs["brand"]
    assert brand._base_level == "B10+B11"
    assert brand._grouping.group_to_originals["B10+B11"] == ["B10", "B11"]
    ranges = session.model._specs["age"].polynomial_ranges
    assert [(r.lo, r.hi, r.degree) for r in ranges] == [(30.0, 45.0, 1)]
    assert (step.operation, step.label, step.term) == ("refit_pending", "Refit · 3 changes", None)
    assert [change.operation for change in step.changes] == ["collapse", "set_reference", "shape"]
    assert session.pending == [] and session.structure_history == [step]


def test_collapse_then_partial_ungroup_keeps_the_reference_in_the_majority_group(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    fits = _count_fits(monkeypatch)
    session.stage_structural("collapse", "brand", {"levels": ["B1", "B10", "B11"]})
    session.stage_structural("ungroup", "brand", {"levels": ["B11"]})
    session.refit_pending(method="fit")
    spec = session.model._specs["brand"]
    assert len(fits) == 1
    assert spec._grouping.group_to_originals["B1+B10"] == ["B1", "B10"]
    assert spec._base_level == "B1+B10"


def test_a_refused_refit_leaves_the_waiting_changes_and_the_model(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    with pytest.raises(EditorValueError) as caught:
        session.refit_pending()
    assert caught.value.public_message == "No changes are waiting for a refit."
    staged = session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    revision = session.model_revision

    def refused(*args, **kwargs):
        raise ValueError("the solver refused")

    monkeypatch.setattr(session_module, "fit_refit_model", refused)
    with pytest.raises(EditorValueError) as caught:
        session.refit_pending(method="fit")
    assert caught.value.public_message == (
        "The refit was refused. Undo the last waiting change and try again."
    )
    assert str(caught.value.__cause__) == "the solver refused"
    assert session.pending == [staged] and session.model is model
    assert session.model_revision == revision and session.structure_history == []


def test_undo_of_a_refit_brings_its_changes_back_waiting_and_redo_fits_nothing(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    fits = _count_fits(monkeypatch)
    first = session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    second = session.stage_structural("shape", "age", {"lo": 30.0, "hi": 45.0, "degree": 1})
    session.refit_pending(method="fit")
    refit = session.model

    session.undo()
    assert session.model is model
    assert [step.step_id for step in session.pending] == [first.step_id, second.step_id]
    assert undo_redo_payload(session) == {"undo": second.label, "redo": "Refit · 2 changes"}
    session.redo()
    assert session.model is refit and session.pending == []
    assert len(fits) == 1


def test_hand_edits_on_terms_the_refit_left_alone_are_carried_over(book):
    model, _, _ = book
    session = _session(model)
    session.select_indices("age", [20, 21, 22])
    session.shift("age", 0.2)
    session.select_levels("area", ["C"])
    session.shift("area", -0.1)
    session.select_levels("brand", ["B2"])
    session.shift("brand", 0.05)
    held = {name: session.terms[name].edited_log_effect.copy() for name in ("area", "age")}
    session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})

    refit_step = session.refit_pending(method="fit")
    refit = session.model

    carried = session.structure_history[-1]
    assert session.structure_history == [refit_step, carried]
    assert (carried.operation, carried.label) == (
        "carry_edits",
        "Hand edits carried over: area, age",
    )
    assert session.edited_terms() == ["area", "age"]
    # Shown natively, the carried curve is the edited one, bit for bit.
    for name, curve in held.items():
        np.testing.assert_array_equal(session.terms[name].edited_log_effect, curve)
    # brand was restructured: its edit is dropped here and comes back with the refit's Undo.
    brand = session.terms["brand"]
    np.testing.assert_array_equal(brand.edited_log_effect, brand.original_log_effect)

    session.undo()
    assert session.model is refit and session.edited_terms() == []
    session.undo()
    assert session.model is model and session.edited_terms() == ["brand", "area", "age"]
    assert [step.operation for step in session.pending] == ["collapse"]


def test_a_mean_centred_carry_keeps_the_curve_the_model_scores(book):
    model, _, _ = book
    session = EditorSession.from_model(model, terms=["brand", "age"], centering="mean")
    session.select_indices("age", [20, 21, 22])
    session.shift("age", 0.2)
    before = session.terms["age"]
    held = native_log_effect_values(before)
    shift_before = before.metadata["native_original_log_effect"] - before.original_log_effect
    session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.refit_pending(method="fit")

    term = session.terms["age"]
    native = np.asarray(term.metadata["native_original_log_effect"])
    # The carried display is held - (native - display): one rounding each for the
    # shift and the subtraction, two more reading the curve back. Each acts on a
    # value no larger than M = |held| + |native| + |display| to first order, so
    # 4uM bounds the difference; 8uM leaves room for the second-order terms.
    u = np.finfo(np.float64).eps / 2
    bound = 8 * u * (np.abs(held) + np.abs(native) + np.abs(term.original_log_effect))
    assert np.all(np.abs(native_log_effect_values(term) - held) <= bound)
    # Copying the displayed values instead would miss by the refit's change in
    # centring constant, which is far outside that bound.
    assert np.max(np.abs((native - term.original_log_effect) - shift_before)) > bound.max()


def test_a_change_refitted_at_once_is_its_own_step_under_its_own_id(book):
    model, _, _ = book
    session = _session(model)
    session.select_levels("brand", ["B10", "B11"])
    session.replace_with_collapsed_levels("brand", method="fit")
    [step] = session.structure_history
    [change] = step.changes
    assert (step.operation, step.label, step.step_id) == (
        "collapse_levels",
        change.label,
        change.step_id,
    )
    assert session.model._editor_step["label"] == "collapse B10 + B11 in brand"
    done, _ = session.timeline_items()
    assert [item for item, _status in done] == [step]
    session.undo()
    assert session.model is model and session.pending == []


_AT_ONCE = {
    "collapse": lambda session: session.select_levels(
        "brand", ["B10", "B11"]
    ).replace_with_collapsed_levels("brand", method="fit"),
    "set_reference": lambda session: session.replace_with_reference_level(
        "brand", "B2", method="fit"
    ),
    "shape": lambda session: session.replace_with_shaped_range(
        "age", lo=30.0, hi=45.0, degree=1, method="fit"
    ),
    "ungroup": lambda session: session.select_levels(
        "brand", ["B10", "B11"]
    ).replace_with_ungrouped_levels("brand", method="fit"),
}


@pytest.mark.parametrize("operation", list(_AT_ONCE))
def test_a_change_refitted_at_once_carries_the_hand_edits_inside_its_one_step(
    book, monkeypatch, operation
):
    model, _, _ = book
    session = _session(model)
    if operation == "ungroup":
        # The ungroup then reuses the fit from before this collapse.
        _AT_ONCE["collapse"](session)
    session.select_levels("area", ["C"])
    session.shift("area", 0.1)
    held = session.terms["area"].edited_log_effect.copy()
    before_model, before_history = session.model, [id(r) for r in session.history]
    before_steps = [id(step) for step in session.structure_history]
    before_done = [id(item) for item, _ in session.timeline_items()[0]]
    fits = _count_fits(monkeypatch)

    _AT_ONCE[operation](session)
    refit = session.model

    # One step and one timeline entry: the change itself, with area's edit
    # carried over inside it (area kept its grid).
    [step] = session.structure_history[len(before_steps) :]
    assert step.operation == staging_module._REFIT_AT_ONCE[operation]
    assert [id(item) for item, _ in session.timeline_items()[0]] == [*before_done, id(step)]
    assert session.edited_terms() == ["area"]
    np.testing.assert_array_equal(session.terms["area"].edited_log_effect, held)

    # One Undo goes straight back to before the change.
    session.undo()
    assert session.model is before_model
    assert [id(step) for step in session.structure_history] == before_steps
    assert [id(r) for r in session.history] == before_history
    # One Redo puts the change back, the carried edit with it, without fitting.
    session.redo()
    assert session.model is refit and session.edited_terms() == ["area"]
    np.testing.assert_array_equal(session.terms["area"].edited_log_effect, held)
    assert len(fits) == (0 if operation == "ungroup" else 1)


def test_the_ungroup_shortcut_waits_for_nothing_else_to_be_waiting(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    session.select_levels("brand", ["B10", "B11"])
    session.replace_with_collapsed_levels("brand", method="fit")
    staged = session.stage_structural("shape", "age", {"lo": 30.0, "hi": 45.0, "degree": 1})
    fits = _count_fits(monkeypatch)

    session.select_levels("brand", ["B10", "B11"])
    session.replace_with_ungrouped_levels("brand", method="fit")

    # The fit from before the collapse lacks the waiting shape, so it cannot be reused.
    assert len(fits) == 1 and session.model is not model
    assert session.model._specs["brand"]._grouping is None
    ranges = session.model._specs["age"].polynomial_ranges
    assert [(r.lo, r.hi, r.degree) for r in ranges] == [(30.0, 45.0, 1)]
    assert session.structure_history[-1].label == "Refit · 2 changes"
    # Undo takes the whole call back: the shape waits again, the ungroup is gone.
    session.undo()
    assert [step.step_id for step in session.pending] == [staged.step_id]


@pytest.mark.parametrize(
    ("also", "read", "expected"),
    [
        (
            ("shape", "age", {"lo": 30.0, "hi": 45.0, "degree": 1}),
            lambda fitted: [(r.lo, r.hi, r.degree) for r in fitted._specs["age"].polynomial_ranges],
            [(30.0, 45.0, 1)],
        ),
        (
            ("set_reference", "brand", {"level": "B2"}),
            lambda fitted: fitted._specs["brand"]._base_level,
            "B2",
        ),
    ],
)
def test_the_ungroup_shortcut_does_not_undo_the_rest_of_a_refit(
    book, monkeypatch, also, read, expected
):
    model, _, _ = book
    session = _session(model)
    session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.stage_structural(*also)
    session.refit_pending(method="fit")
    fits = _count_fits(monkeypatch)

    session.select_levels("brand", ["B10", "B11"])
    session.replace_with_ungrouped_levels("brand", method="fit")

    # The fit from before the Refit lacks its other change, so the ungroup refits.
    assert len(fits) == 1 and session.model is not model
    assert session.model._specs["brand"]._grouping is None
    assert read(session.model) == expected


def test_the_ungroup_shortcut_keeps_a_new_levels_choice_made_after_the_collapse(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    session.select_levels("brand", ["B10", "B11"])
    session.replace_with_collapsed_levels("brand", method="fit")
    session.set_unseen("area", "base")
    fits = _count_fits(monkeypatch)

    session.select_levels("brand", ["B10", "B11"])
    session.replace_with_ungrouped_levels("brand", method="fit")

    # The fit from before the collapse lacks the choice, so the ungroup refits
    # and the choice History lists as done stays in force.
    assert len(fits) == 1 and session.model is not model
    assert session.model._specs["brand"]._grouping is None
    assert session.model._specs["area"].unseen == "base"
    new_area = pd.DataFrame({"brand": ["B1"], "area": ["Z"], "age": [40.0]})
    with pytest.warns(UserWarning):
        assert np.isfinite(session.to_model().predict(new_area)).all()


@pytest.mark.parametrize(("keep", "reused", "base"), [(True, False, "C"), (False, True, "B")])
def test_the_ungroup_shortcut_reuses_the_earlier_fit_only_where_it_has_the_requested_reference(
    monkeypatch, keep, reused, base
):
    # B is the most exposed level and the reference. Collapsing C and D without
    # keeping the reference makes C+D, more exposed still, the reference.
    # Ungrouping them while keeping that reference gives C, so the fit from
    # before the collapse, on B, is not the result. Without keeping it the
    # ungroup hands "most_exposed" on, which resolves to B again.
    X = pd.DataFrame({"cat": np.tile(list("ABCDE"), 30)})
    y = np.tile([1.0, 2.0, 4.0, 8.0, 3.0], 30)
    w = np.tile([1.0, 4.0, 3.0, 2.0, 1.0], 30)

    def declared(reference="most_exposed"):
        return SuperGLM(
            family="gaussian",
            selection_penalty=10.0,
            features={"cat": Categorical(base=reference)},
        ).fit(X, y, sample_weight=w)

    model = declared()
    session = EditorSession.from_model(model, terms=["cat"])
    session.select_levels("cat", ["C", "D"])
    session.replace_with_collapsed_levels("cat", keep_reference=False, method="fit")
    assert session.model._specs["cat"]._base_level == "C+D"
    fits = _count_fits(monkeypatch)

    session.select_levels("cat", ["C", "D"])
    session.replace_with_ungrouped_levels("cat", keep_reference=keep, method="fit")

    assert (session.model is model, len(fits)) == (reused, 0 if reused else 1)
    assert session.model._specs["cat"]._base_level == base
    probe = pd.DataFrame({"cat": list("ABCDE")})
    np.testing.assert_array_equal(session.model.predict(probe), declared(base).predict(probe))


@pytest.mark.parametrize(
    ("levels", "collapsed", "label"),
    [(["A", "first", "z", "zz"], ["A", "zz"], "new"), (["A", "B", "first"], ["A", "B"], "zz")],
    ids=["Sol", "Claude"],
)
def test_the_ungroup_shortcut_keeps_a_reference_level_named_like_a_policy(
    monkeypatch, levels, collapsed, label
):
    """base="first" resolves to A; the collapse, not keeping it, makes the level "first" the reference.

    Ungrouping while keeping that reference keeps the level "first". The
    shortcut read it as the policy the fit before the collapse was given
    and put that fit, on A, back in force: under selection_penalty=10 that
    moved the first case's predictions by up to 0.61.
    """
    X = pd.DataFrame({"x": np.tile(levels, 30)})
    y = np.tile(2.0 ** np.arange(len(levels)), 30)
    model = SuperGLM(
        family="gaussian", selection_penalty=10.0, features={"x": Categorical(base="first")}
    ).fit(X, y)
    assert model._specs["x"]._base_level == "A"
    session = EditorSession.from_model(model, terms=["x"])
    session.select_levels("x", collapsed)
    session.replace_with_collapsed_levels(
        "x", group_label=label, keep_reference=False, method="fit"
    )
    assert session.model._specs["x"]._base_level == "first"
    fits = _count_fits(monkeypatch)

    session.select_levels("x", collapsed)
    session.replace_with_ungrouped_levels("x", keep_reference=True, method="fit")

    assert (session.model is model, len(fits)) == (False, 1)
    assert session.model._specs["x"]._base_level == "first"


@pytest.mark.parametrize("given", ["rows", "method"])
def test_the_ungroup_shortcut_refits_on_the_rows_and_with_the_method_the_call_gives(
    book, monkeypatch, given
):
    """The ungroup is given the first 600 rows, or fit_reml where the earlier fit used fit.

    The fit from before the collapse, on all 900 rows with fit, has the
    ungroup's structure, so it was reused all the same: the rows or the
    method the call gave were dropped without a sign.
    """
    model, X, y = book
    session = _session(model)
    session.select_levels("brand", ["B10", "B11"])
    session.replace_with_collapsed_levels("brand", method="fit")
    fits = _count_fits(monkeypatch)
    refit = {"method": "fit", "X": X.iloc[:240], "y": y[:240]}
    if given == "method":
        refit = {"method": "fit_reml"}

    session.select_levels("brand", ["B10", "B11"])
    session.replace_with_ungrouped_levels("brand", **refit)

    assert len(fits) == 1 and session.model is not model
    assert session.model._specs["brand"]._grouping is None
    if given == "rows":
        np.testing.assert_array_equal(session.model._fit_y_ref, y[:240])
    else:
        assert session.model._last_fit_meta["method"] == "fit_reml"


def test_the_ungroup_shortcut_refuses_to_remove_the_group_new_levels_go_to(book):
    model, _, _ = book
    session = _session(model)
    session.select_levels("brand", ["B10", "B11"])
    session.replace_with_collapsed_levels("brand", method="fit")
    session.set_unseen("brand", "B10+B11")
    before = session.model

    session.select_levels("brand", ["B10", "B11"])
    with pytest.raises(EditorValueError, match="New levels of 'brand' go to the group 'B10\\+B11'"):
        session.replace_with_ungrouped_levels("brand", method="fit")
    assert session.model is before and session.model._specs["brand"].unseen == "B10+B11"


def test_widget_http_stage_waits_without_fitting_and_says_what_waits(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    fits = _count_fits(monkeypatch)
    revision = session.model_revision
    widget = session.widget()
    try:
        _post_json(
            f"{widget.url}/stage",
            {
                "operation": "collapse",
                "term": "brand",
                "params": {"levels": ["B10", "B11"]},
                "keep_reference": True,
            },
        )
        _post_json(
            f"{widget.url}/stage",
            {"operation": "set_reference", "term": "area", "params": {"level": "B"}},
        )
        payload = _post_json(
            f"{widget.url}/stage",
            {
                "operation": "shape",
                "term": "age",
                "params": {"lo": 30.0, "hi": 45.0, "degree": 1},
                "level_display": "grouped",
            },
        )
    finally:
        widget.close()

    assert fits == [] and session.model is model
    assert set(payload) == {"state", "summary", "timing"}
    assert payload["timing"]["operation"] == "stage"
    state = payload["state"]
    assert state["model_revision"] == revision
    collapse = session.pending[0]
    assert state["pending"][0] == {
        "id": collapse.step_id,
        "operation": "collapse",
        "term": "brand",
        "label": "collapse B10 + B11 in brand",
        "params": {
            "group_label": "B10+B11",
            "levels": ["B10", "B11"],
            "python": term_block("brand", collapse.draft_spec),
        },
        "note": None,
        "time": collapse.created_at,
    }
    assert [entry["term"] for entry in state["pending"]] == ["brand", "area", "age"]
    terms = state["terms"]
    assert terms["brand"]["pending"] == {
        "groups": {"B10+B11": ["B10", "B11"]},
        "ranges": [],
        "reference": None,
        "specials": None,
        "knots": None,
        "basis": None,
    }
    assert terms["area"]["pending"] == {
        "groups": None,
        "ranges": [],
        "reference": "B",
        "specials": None,
        "knots": None,
        "basis": None,
    }
    assert terms["age"]["pending"] == {
        "groups": None,
        "ranges": [{"lo": 30.0, "hi": 45.0, "degree": 1, "label": "Line", "join": "tangent"}],
        "reference": None,
        "specials": None,
        "knots": None,
        # A shaped range makes the P-spline a B-spline at the Refit.
        "basis": {"kind": "bs", "select": False},
    }
    assert state["undo_redo"]["undo"] == "Line 30–45 in age"
    assert [(entry["kind"], entry.get("status")) for entry in state["timeline"]] == [
        ("pending", "waiting"),
        ("pending", "waiting"),
        ("pending", "waiting"),
        ("marker", None),
    ]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            {"operation": "shape", "term": "age", "params": {"lo": 33.0, "hi": 33.0, "degree": 1}},
            "Select at least two points to shape a range.",
        ),
        (
            {"operation": "collapse", "term": "brand", "params": ["B10"]},
            "params must be an object.",
        ),
        (
            {"operation": "collapse", "term": "brand", "params": {"levels": "B10"}},
            "levels must be a list of level labels.",
        ),
        (
            {"operation": "merge", "term": "brand", "params": {}},
            "Unknown structural change: 'merge'",
        ),
        (
            {
                "operation": "collapse",
                "term": "brand",
                "params": {"levels": ["B10", "B11"]},
                "keep_reference": "yes",
            },
            "keep_reference must be true or false.",
        ),
    ],
)
def test_widget_http_stage_refuses_with_intentional_messages(book, body, message):
    model, _, _ = book
    session = _session(model)
    widget = session.widget()
    try:
        assert _refused(f"{widget.url}/stage", body) == message
    finally:
        widget.close()
    assert session.pending == []


def test_widget_http_refit_pending_applies_every_waiting_change_in_one_step(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    fits = _count_fits(monkeypatch)
    monkeypatch.setattr(widget_module, "_REFIT_ANSWER_S", 60.0)
    widget = session.widget()
    try:
        _post_json(
            f"{widget.url}/stage",
            {"operation": "collapse", "term": "brand", "params": {"levels": ["B10", "B11"]}},
        )
        _post_json(
            f"{widget.url}/stage",
            {"operation": "shape", "term": "age", "params": {"lo": 30.0, "hi": 45.0, "degree": 1}},
        )
        payload = _post_json(f"{widget.url}/refit_pending", {"level_display": "expanded"})
    finally:
        widget.close()

    assert len(fits) == 1
    assert payload["timing"]["operation"] == "refit_pending"
    state = payload["state"]
    assert state["pending"] == []
    assert [(e["kind"], e.get("label"), e.get("status")) for e in state["timeline"]] == [
        ("pending", "collapse B10 + B11 in brand", "applied"),
        ("pending", "Line 30–45 in age", "applied"),
        ("structural", "Refit · 2 changes", "applied"),
        ("marker", None, None),
    ]
    assert state["undo_redo"] == {"undo": "Refit · 2 changes", "redo": None}


def test_widget_http_stage_with_refit_stages_and_refits_in_one_step(book, monkeypatch):
    """Settings' "Refit after every structural change" sends /stage with ``refit``."""
    model, _, _ = book
    session = _session(model)
    fits = _count_fits(monkeypatch)
    widget = session.widget()
    try:
        payload = _post_json(
            f"{widget.url}/stage",
            {
                "operation": "collapse",
                "term": "brand",
                "params": {"levels": ["B10", "B11"]},
                "refit": True,
            },
        )
        refusal = _refused(
            f"{widget.url}/stage",
            {"operation": "collapse", "term": "brand", "params": {"levels": ["B1"]}, "refit": 1},
        )
    finally:
        widget.close()

    assert len(fits) == 1
    assert payload["timing"]["operation"] == "collapse_levels"
    state = payload["state"]
    assert state["pending"] == []
    assert [e["kind"] for e in state["timeline"]] == ["structural", "marker"]
    assert state["undo_redo"]["undo"] is not None
    assert session.model is not model
    grouping = session.model.features["brand"]._grouping
    assert grouping.original_to_group["B10"] == grouping.original_to_group["B11"]
    assert refusal == "refit must be true or false."


def test_widget_http_stage_with_refit_ungroup_puts_the_pre_collapse_fit_back(book, monkeypatch):
    """A refit-at-once Ungroup of the only collapse reuses the opened fit, as the session does."""
    model, _, _ = book
    session = _session(model)
    fits = _count_fits(monkeypatch)
    body = {"term": "brand", "params": {"levels": ["B10", "B11"]}, "refit": True}
    widget = session.widget()
    try:
        _post_json(f"{widget.url}/stage", {"operation": "collapse", **body})
        collapsed = len(fits)
        payload = _post_json(f"{widget.url}/stage", {"operation": "ungroup", **body})
    finally:
        widget.close()

    assert collapsed == 1
    assert len(fits) == collapsed
    assert session.model is model
    assert payload["timing"]["operation"] == "ungroup_levels"
    assert [step.operation for step in session.structure_history] == [
        "collapse_levels",
        "ungroup_levels",
    ]


def test_widget_http_refit_pending_answers_a_refusal_with_the_fixed_sentence(book, monkeypatch):
    model, _, _ = book
    session = _session(model)
    widget = session.widget()
    errors = [RuntimeError("not a refusal"), ValueError("solver failed")]

    def refused(*args, **kwargs):
        raise errors.pop()

    try:
        _post_json(
            f"{widget.url}/stage",
            {"operation": "collapse", "term": "brand", "params": {"levels": ["B10", "B11"]}},
        )
        monkeypatch.setattr(session_module, "fit_refit_model", refused)
        monkeypatch.setattr(widget_module, "_REFIT_ANSWER_S", 60.0)
        assert _refused(f"{widget.url}/refit_pending", {}) == (
            "The refit was refused. Undo the last waiting change and try again."
        )
        with pytest.raises(urllib.error.HTTPError, match="500"):
            _post_json(f"{widget.url}/refit_pending", {})
    finally:
        widget.close()
    assert len(session.pending) == 1 and session.model is model


def test_widget_http_note_is_written_on_its_entry_and_unknown_ids_are_refused(book):
    model, _, _ = book
    session = _session(model)
    widget = session.widget()
    try:
        _post_json(
            f"{widget.url}/stage",
            {"operation": "collapse", "term": "brand", "params": {"levels": ["B10", "B11"]}},
        )
        step_id = session.pending[0].step_id
        payload = _post_json(f"{widget.url}/note", {"id": step_id, "note": "Thin exposure"})
        assert payload["ok"] is True
        entry, _marker = payload["state"]["timeline"]
        assert (entry["id"], entry["note"]) == (step_id, "Thin exposure")
        assert payload["state"]["pending"][0]["note"] == "Thin exposure"
        assert _refused(f"{widget.url}/note", {"id": "not-an-id", "note": "x"}) == (
            "Unknown history entry."
        )
        assert _refused(f"{widget.url}/note", {"id": step_id, "note": 5}) == "note must be text."
    finally:
        widget.close()


def test_timeline_entries_carry_their_id_time_note_and_status(book):
    model, _, _ = book
    session = _session(model)
    session.select_levels("area", ["C"])
    session.shift("area", 0.1)
    staged = session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.set_step_note(staged.step_id, "One dealer network")
    refit = session.refit_pending(method="fit")
    carry = session.structure_history[-1]
    session.undo()

    [edit] = refit.state.history
    timeline = timeline_payload(session)
    assert [(e["kind"], e.get("id"), e.get("status"), e.get("redo")) for e in timeline] == [
        ("edit", edit.step_id, "edit", False),
        ("pending", staged.step_id, "applied", False),
        ("structural", refit.step_id, "applied", False),
        ("marker", None, None, None),
        ("structural", carry.step_id, "applied", True),
    ]
    assert (timeline[1]["note"], timeline[1]["time"]) == ("One dealer network", staged.created_at)
    assert timeline[3] == {"kind": "marker"}


def test_an_edit_on_a_selection_carries_the_stretch_of_axis_it_changed(book):
    model, _, _ = book
    session = _session(model)
    age = session.terms["age"]
    session.select_indices("age", [43, 40, 41])
    session.smooth("age", 0.5)
    session.select_levels("area", ["D", "B"])
    session.shift("area", 0.1)
    controls = session.control_points("age")
    session.move_control_point("age", 1, float(controls["log_effect"][1]) + 0.1)

    smooth, shift, handle = session.history
    # Its first and last point by axis position, as a shaped range names its
    # edges: an x on a numeric axis, a level on a categorical one.
    assert (smooth.params["lo"], smooth.params["hi"]) == (age.x[40], age.x[43])
    assert (shift.params["lo"], shift.params["hi"]) == ("B", "D")
    # A handle moves the whole curve, so it names no stretch of it.
    assert "lo" not in handle.params and "hi" not in handle.params
    # History reads them from the timeline, which writes floats to 12 decimals.
    edits = [entry["params"] for entry in timeline_payload(session) if entry["kind"] == "edit"]
    assert [(params.get("lo"), params.get("hi")) for params in edits] == [
        (round(float(age.x[40]), 12), round(float(age.x[43]), 12)),
        ("B", "D"),
        (None, None),
    ]


def test_an_edit_on_levels_with_gaps_names_them_and_a_stretch_does_not(book):
    model, _, _ = book
    session = _session(model)
    levels = session.terms["brand"].levels
    session.select_levels("brand", [levels[3], levels[0]])
    session.shift("brand", -0.1)
    session.select_levels("brand", [levels[1], levels[2]])
    session.shift("brand", 0.1)

    gaps, stretch = session.history
    # Levels with others between them are no stretch of the axis: History
    # names them, in axis order, beside the ends it records for every edit.
    assert gaps.params["levels"] == [levels[0], levels[3]]
    assert (gaps.params["lo"], gaps.params["hi"]) == (levels[0], levels[3])
    assert "levels" not in stretch.params
    edits = [entry["params"] for entry in timeline_payload(session) if entry["kind"] == "edit"]
    assert [params.get("levels") for params in edits] == [[levels[0], levels[3]], None]


def test_exported_models_carry_the_history_and_the_session_models_are_left_alone(book, tmp_path):
    model, _, _ = book
    session = _session(model)
    session.select_levels("area", ["C"])
    session.shift("area", 0.1)
    staged = session.stage_structural("collapse", "brand", {"levels": ["B10", "B11"]})
    session.set_step_note(staged.step_id, "B10 and B11 share one dealer network")
    session.refit_pending(method="fit")
    session.stage_structural("set_reference", "area", {"level": "B"})
    expected = session.editor_history_records()

    widget = session.widget()
    try:
        downloaded = joblib.load(io.BytesIO(widget._export_bytes("joblib").data))
    finally:
        widget.close()
    saved = joblib.load(session.save_model(tmp_path / "edited.joblib"))

    for exported in (downloaded, saved):
        assert exported._editor_history == expected
    assert [(record["operation"], record["status"]) for record in expected] == [
        ("shift", "edit"),
        ("collapse", "applied"),
        ("refit_pending", "applied"),
        ("carry_edits", "applied"),
        ("set_reference", "waiting"),
    ]
    assert expected[1]["id"] == staged.step_id
    assert expected[1]["note"] == "B10 and B11 share one dealer network"
    # The export copies; the in-force and the cached edited model are untouched.
    assert session._materialized_edit_model is not None
    assert not hasattr(session.model, "_editor_history")
    assert not hasattr(session._materialized_edit_model, "_editor_history")


def test_a_flat_range_over_the_whole_axis_is_refused_when_staged(book):
    """The fit would refuse it; the refusal comes with the change, in its own sentence."""
    model, _, _ = book
    session = _session(model)
    with pytest.raises(EditorValueError) as refused:
        session.stage_structural("shape", "age", {"lo": 0.0, "hi": 100.0, "degree": 0})
    assert refused.value.public_message == (
        "A Flat range over the whole axis would set this term to 1 at every value: the intercept "
        "already carries any constant, so the term would have no effect left. To take the term "
        "out of the model, remove it in code; here, leave part of the axis free or choose a Line."
    )
    assert session.pending == []


def test_a_refit_a_waiting_change_cannot_fit_names_that_change(book):
    """Refit data with no rows inside a shaped range: the refusal says which change and why."""
    model, X, y = book
    session = _session(model)
    session.stage_structural("shape", "age", {"lo": 30.0, "hi": 45.0, "degree": 1})
    outside = (X["age"] < 30.0) | (X["age"] > 45.0)
    with pytest.raises(EditorValueError) as refused:
        session.refit_pending(X=X[outside], y=y[outside])
    assert refused.value.public_message == (
        "The refit was refused: That range cannot be shaped. Choose a range with more distinct "
        "values, or a lower degree. Undo that change and try again."
    )
    assert len(session.pending) == 1 and session.model is model
