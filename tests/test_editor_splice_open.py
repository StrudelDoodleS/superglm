"""Opening a fitted Splice in the editor as its pieces, and materialising its edits (stage 5b, T3).

Every reference is read from the splice's own pieces or rebuilt with SciPy and NumPy; the
pieces' rows are derived from the amounts, the counts and the threshold, never from the
splice's record.
"""

from __future__ import annotations

import copy
import re
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

from superglm.distributional.splice_law import SplicedFit
from superglm.editor.apply import apply_edits_to_model_copy_with_data, model_for_split_scoring
from superglm.editor.cv import _fit_in_force, _fit_serial, _same_fit
from superglm.editor.display import (
    directed_operation,
    display_for,
    fold_chart_display,
    shown_raising,
    term_y_label,
)
from superglm.editor.errors import EditorKeyError, EditorValueError
from superglm.editor.splice import open as splice_open
from superglm.editor.splice.apply import splice_with_edits
from superglm.editor.splice.open import open_splice_pieces
from superglm.editor.splice.view import SpliceModelView, global_key, is_splice, piece_key
from tests._splice_editor_cases import U, book, compact_case
from tests._splice_editor_cases import compact_layer_case as layer_case
from tests._splice_editor_cases import compact_split_case as split_case

CASES = {"split": split_case, "layer": layer_case}


def _open(case, terms=None, **kwargs):
    kwargs.setdefault("train_data", case.train_data)
    kwargs.setdefault("with_se", False)
    kwargs.setdefault("n_points", 50)
    return open_splice_pieces(case.splice, terms, **kwargs)


def _rows(case, piece: str) -> np.ndarray:
    """The rows a piece was fitted on, derived from the amounts and counts."""
    kept = case.counts > 0
    above = kept & (case.y > U)
    method = case.splice.method
    if piece == "body":
        return np.flatnonzero(kept & ~above) if method == "split" else np.flatnonzero(kept)
    return np.flatnonzero(above if piece == "tail" else kept)


# --------------------------------------------------------------------------- keys and terms


def test_keys_name_the_piece_and_its_own_key():
    assert piece_key("body.mean:age") == ("body", "mean:age")
    assert piece_key("tail.scale:group") == ("tail", "scale:group")
    assert piece_key("exceedance:region") == ("exceedance", "region")
    assert piece_key("body.mean:age:spread") == ("body", "mean:age:spread")
    for piece, local in (("body", "scale:group"), ("exceedance", "age"), ("tail", "scale:age")):
        assert piece_key(global_key(piece, local)) == (piece, local)
    for bad in ("mean:age", "body:age", "exceedance.mean:age", "tail.scale", "age", 3):
        with pytest.raises(EditorKeyError, match="is not a splice term key"):
            piece_key(bad)


@pytest.mark.parametrize("method", ["split", "layer"])
def test_terms_open_by_piece_then_parameter_in_each_pieces_order(method):
    """A1 and A2: the body's parameters, the chance above (split only) and the tail's scale,
    each in its own model's term order; the tail's shape opens nothing."""
    case = CASES[method]()
    splice = case.splice
    view, _, pieces = _open(case)
    expected = {
        "body": [
            f"{parameter}:{term}"
            for parameter in splice.body_.parameter_names_
            for term in _feature_order(splice.body_, parameter)
        ],
        "tail": [f"scale:{term}" for term in _feature_order(splice.tail_, "scale")],
    }
    if splice.exceedance_ is not None:
        expected["exceedance"] = list(splice.exceedance_._feature_order)
    assert list(pieces) == [p for p in ("body", "exceedance", "tail") if p in expected]
    assert {piece: list(session.terms) for piece, session in pieces.items()} == expected
    mockup = ["body.mean:age", "body.mean:group", "body.scale:group"]
    if method == "split":
        mockup += ["exceedance:age", "exceedance:group", "exceedance:region"]
    mockup += ["tail.scale:age", "tail.scale:group"]
    opened = [global_key(p, local) for p, session in pieces.items() for local in session.terms]
    assert opened == mockup
    assert view.pieces == tuple(pieces)
    assert ("exceedance" in pieces) is (splice.exceedance_ is not None)


def _feature_order(lss, parameter: str) -> list[str]:
    from superglm.distributional.terms import _compiled_predictor

    return list(_compiled_predictor(lss._require_fitted(), parameter).compiled.feature_order)


def test_terms_asked_for_by_column_or_key():
    case = split_case()
    _, _, pieces = _open(case, terms=["group", "exceedance:age"])
    assert {p: list(s.terms) for p, s in pieces.items()} == {
        "body": ["mean:group", "scale:group"],
        "exceedance": ["age", "group"],
        "tail": ["scale:group"],
    }


def test_the_tail_shape_opens_no_term():
    """A10: a tail shape that varies with a column is not opened, by column or by key."""
    case = compact_case("tail_shape")
    view, _, pieces = _open(case)
    assert "tail.shape:group" in view._specs
    assert not any(key.startswith("shape:") for key in pieces["tail"].terms)
    _, _, by_column = _open(case, terms=["group"])
    assert list(by_column["tail"].terms) == ["scale:group"]
    sentence = splice_open.SHAPE_READ_ONLY.format(name="tail.shape:group")
    with pytest.raises(EditorValueError, match=re.escape(sentence)):
        _open(case, terms=["tail.shape:group"])


@pytest.mark.parametrize("method", ["split", "layer"])
def test_each_pieces_terms_are_its_own_curves_and_rows(method):
    """Each piece's curves are that piece's own term effects on the rows it was fitted on, and
    a level's weight is its summed counts there: the split body only below the threshold."""
    case = CASES[method]()
    splice = case.splice
    _, _, pieces = _open(case)
    models = {"body": splice.body_, "tail": splice.tail_}
    for piece, session in pieces.items():
        rows = _rows(case, piece)
        frame = case.X.iloc[rows].reset_index(drop=True)
        for local, term in session.terms.items():
            points = term.metadata["n_points"]
            if piece == "exceedance":
                inference = splice.exceedance_.term_inference(
                    local, n_points=points, centering="native"
                )
                effect, column = inference.log_relativity, local
            else:
                parameter, column = local.split(":")
                inference = models[piece].term_inference(
                    parameter, column, X_train=frame, n_points=points, simultaneous=False
                )
                effect = inference.effect
            np.testing.assert_allclose(term.original_log_effect, effect, rtol=1e-12, atol=1e-14)
            if term.levels is not None:
                values = case.X[column].astype(str).to_numpy()[rows]
                counts = case.counts[rows]
                expected = [counts[values == level].sum() for level in term.levels]
                np.testing.assert_array_equal(term.weights, expected)


@pytest.mark.parametrize("method", ["split", "layer"])
def test_each_piece_trains_on_its_rows_and_its_own_response(method):
    """The body on the amounts at or below the threshold (split) or every amount capped there
    (layer), the tail on the excess above it, the chance above on whether an amount lies above
    it; rows of zero count are none of them. Amounts exactly at the threshold are the body's."""
    case = CASES[method]()
    view, _, _ = _open(case)
    assert np.any(case.y == U) and np.any((case.counts == 0) & (case.y > U))
    responses = {
        "body": case.y if method == "split" else np.minimum(case.y, U),
        "tail": case.y - U,
        "exceedance": (case.y > U).astype(float),
    }
    for piece in view.pieces:
        rows = _rows(case, piece)
        split = view.piece_train(piece)
        np.testing.assert_array_equal(split.y, responses[piece][rows])
        np.testing.assert_array_equal(split.sample_weight, case.counts[rows])
        assert split.X.reset_index(drop=True).equals(case.X.iloc[rows].reset_index(drop=True))
    if method == "split":
        exceedance = case.splice.exceedance_
        np.testing.assert_array_equal(view.piece_train("exceedance").y, exceedance._fit_y_ref)


# --------------------------------------------------------------------------- refusals (A3)


def _refused(case, sentence, error=EditorValueError, **kwargs):
    with pytest.raises(error, match=re.escape(sentence)):
        _open(case, **kwargs)


def test_an_unfitted_splice_is_refused():
    import superglm as sg

    splice = sg.Splice(sg.GammaLS(), threshold=U)
    X, y, counts = book()
    with pytest.raises(RuntimeError, match=re.escape(splice_open.UNFITTED)):
        open_splice_pieces(splice, None, train_data=(X, y, counts))


def test_a_piece_refitted_outside_the_splice_is_refused_in_the_librarys_words():
    case = copy.deepcopy(layer_case())
    body = case.splice.body_
    rows = _rows(case, "body")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        body.fit(case.X.iloc[rows], np.minimum(case.y[rows], U), lambdas=1.0)
    with pytest.raises(ValueError) as library:
        case.splice.predict(case.X)
    with pytest.raises(EditorValueError) as opened:
        _open(case)
    assert "body was refitted outside the splice" in str(library.value)
    assert str(opened.value) == str(library.value)


def test_censored_rows_are_refused():
    _refused(compact_case("censored"), splice_open.CENSORED.format(n=5))


def test_a_column_not_named_by_a_string_is_refused():
    import superglm as sg

    X, y, counts = book(400)
    X = X.rename(columns={"group": 7})
    splice = sg.Splice(sg.GammaLS(), threshold=U, terms=[sg.cat(7)], method="layer")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.fit(X, y, counts)
    with pytest.raises(EditorValueError, match=re.escape(splice_open.UNNAMED.format(column=7))):
        open_splice_pieces(splice, None, train_data=(X, y, counts))


@pytest.mark.pins_behaviour
def test_opening_arguments_the_editor_does_not_take_are_refused():
    """Pins splice opening refusals for missing ``train_data`` and non-native centring."""
    case = split_case()
    _refused(case, splice_open.NEEDS_ROWS, train_data=None)
    _refused(case, splice_open.NATIVE_ONLY, centering="mean")


def test_offsets_the_splice_needs_are_refused_in_the_librarys_words():
    case = compact_case("offset")
    _refused(case, "offsets needs body.mean", train_data=(case.X, case.y, case.counts))


def test_rows_that_are_not_the_fits_are_refused():
    """Forced events: one row short; other counts; a shuffle among the counted rows, which
    moves which rows lie above the threshold; a shuffle among the rows above it, which moves
    the tail's amounts only; one region swapped, a column only the chance above reads."""
    case = split_case()
    X, y, counts = case.X, case.y, case.counts
    _refused(
        case,
        splice_open.OTHER_ROW_COUNT.format(given=len(y) - 1, fitted=len(y)),
        train_data=(X.iloc[:-1], y[:-1], counts[:-1]),
    )
    _refused(case, splice_open.OTHER_COUNTS, train_data=(X, y))
    rng = np.random.default_rng(3)
    counted = np.flatnonzero(counts > 0)
    order = np.arange(len(y))
    order[counted] = rng.permutation(counted)
    _refused(
        case,
        splice_open.OTHER_ABOVE.format(threshold=U),
        train_data=(X.iloc[order].reset_index(drop=True), y[order], counts[order]),
    )
    tail = _rows(case, "tail")
    order = np.arange(len(y))
    order[tail] = tail[::-1]
    _refused(
        case,
        splice_open.OTHER_PIECE_ROWS.format(piece="tail"),
        train_data=(X.iloc[order].reset_index(drop=True), y[order], counts[order]),
    )
    swapped = X.copy()
    first = counted[0]
    swapped.loc[first, "region"] = "R8" if swapped.loc[first, "region"] != "R8" else "R1"
    _refused(
        case,
        splice_open.OTHER_PIECE_ROWS.format(piece="chance above the threshold"),
        train_data=(swapped, y, counts),
    )


def test_terms_that_do_not_open_are_refused_by_name():
    case = split_case()
    for name in ("bogus", "body.mean:bogus", "exceedance:bogus"):
        _refused(case, splice_open.NOT_FOUND.format(name=name), EditorKeyError, terms=[name])
    interaction = compact_case("interaction")
    for name in ("body.mean:age:spread", "age:spread"):
        _refused(interaction, splice_open.INTERACTION.format(name=name), terms=[name])
    _, _, pieces = _open(interaction)
    assert list(pieces["body"].terms) == ["mean:age", "mean:spread"]


# --------------------------------------------------------------------------- edits (A6, A22)


def _edit(case):
    """Shift group B of the body mean by 0.1, group C of the tail scale by 0.15 and region R2
    of the chance above by 0.2; the terms the composite session would hold, by splice key."""
    view, _, pieces = _open(case)
    pieces["body"].select_levels("mean:group", ["B"]).shift("mean:group", 0.1)
    pieces["tail"].select_levels("scale:group", ["C"]).shift("scale:group", 0.15)
    if "exceedance" in pieces:
        pieces["exceedance"].select_levels("region", ["R2"]).shift("region", 0.2)
    terms = {
        global_key(piece, local): term
        for piece, session in pieces.items()
        for local, term in session.terms.items()
    }
    return view, terms


def _scipy_cdf(case, rows, amounts):
    """Each row's spliced cdf at ``amounts``, rebuilt with SciPy from the opened pieces' own
    parameters moved by the edits of ``_edit``."""
    splice, X = case.splice, case.X.iloc[rows]
    group = X["group"].astype(str).to_numpy()
    body = splice.body_.predict_parameters(X).to_numpy()
    mean = body[:, 0] * np.exp(0.1 * (group == "B"))
    k = 1.0 / body[:, 1] ** 2
    gamma = stats.gamma(k, scale=mean / k)
    tail = splice.tail_.predict_parameters(X).to_numpy()
    gpd = stats.genpareto(tail[:, 1], scale=tail[:, 0] * np.exp(0.15 * (group == "C")))
    if splice.method == "split":
        q0 = splice.exceedance_.predict(X)
        region = X["region"].astype(str).to_numpy()
        q = special.expit(special.logit(q0) + 0.2 * (region == "R2"))
        below = (1.0 - q) * gamma.cdf(np.minimum(amounts, U)) / gamma.cdf(U)
    else:
        q = gamma.sf(U)
        below = gamma.cdf(np.minimum(amounts, U))
    return below + q * gpd.cdf(np.maximum(amounts - U, 0.0)), q


@pytest.mark.parametrize("method", ["split", "layer"])
@pytest.mark.parametrize("statistics", [True, False])
def test_an_edit_changes_the_splice_as_the_same_edit_to_its_piece(method, statistics):
    """A6: the edited splice's law is the law of the opened pieces with those edits made by
    hand; the opened splice and its pieces still answer as before, bit for bit."""
    case = CASES[method]()
    splice = case.splice
    rows = np.arange(0, len(case.y), 15)
    X = case.X.iloc[rows]
    before = splice.predict(X)
    body_before = splice.body_.predict_parameters(X).to_numpy()
    view, terms = _edit(case)
    edited = splice_with_edits(view, terms, statistics=statistics)
    assert edited is not splice
    amounts = np.array([0.4 * U, U, 1.3 * U, 4.0 * U])
    expected, q = _scipy_cdf(case, rows, amounts[:, None])
    actual = np.stack([edited.predict_cdf(X, np.full(len(rows), a)) for a in amounts])
    np.testing.assert_allclose(actual, expected, rtol=1e-10)
    np.testing.assert_allclose(edited.predict_survival(X, np.full(len(rows), U)), q, rtol=1e-10)
    np.testing.assert_array_equal(splice.predict(X), before)
    np.testing.assert_array_equal(splice.body_.predict_parameters(X).to_numpy(), body_before)
    assert edited.body_ is not splice.body_ and edited.tail_ is not splice.tail_
    if statistics:
        assert edited.summary(X_train=case.X).fitted_share != splice.summary().fitted_share


def test_the_editor_writes_an_edited_splice_through_both_routes():
    """The editor's materialisation routes reach the splice: with statistics for the summary,
    and as a predictor for split scores, which are the same law."""
    case = split_case()
    view, terms = _edit(case)
    scored = apply_edits_to_model_copy_with_data(view, terms)
    predictor = model_for_split_scoring(view, terms)
    X = case.X.iloc[:300]
    np.testing.assert_array_equal(scored.predict(X), predictor.predict(X))
    tables = scored.summary(X_train=case.X).tables
    assert not isinstance(tables["exceedance"], str)


@pytest.mark.parametrize("method", ["split", "layer"])
def test_no_edit_answers_with_the_opened_splice(method):
    """A22: with no curve edited, every route gives the opened splice itself."""
    case = CASES[method]()
    view, _, pieces = _open(case)
    terms = {
        global_key(piece, local): term
        for piece, session in pieces.items()
        for local, term in session.terms.items()
    }
    assert splice_with_edits(view, {}, statistics=True) is case.splice
    assert splice_with_edits(view, terms, statistics=True) is case.splice
    assert apply_edits_to_model_copy_with_data(view, terms) is case.splice
    assert model_for_split_scoring(view, terms) is case.splice


def test_an_array_offset_reaches_its_piece_and_the_edited_law():
    """The body mean's array offset is the body's own offset on its rows, and the edited law
    reads it as the splice reads it."""
    case = compact_case("offset")
    splice, offsets = case.splice, case.offsets
    view, terms = _edit(case)
    rows = _rows(case, "body")
    split = view.piece_train("body")
    assert list(split.offset) == ["mean"]
    np.testing.assert_array_equal(split.offset["mean"], offsets["body.mean"][rows])
    edited = splice_with_edits(view, terms, statistics=True)
    law, opened = edited._law(case.X, offsets), splice._law(case.X, offsets)
    group = case.X["group"].astype(str).to_numpy()
    np.testing.assert_allclose(law[2][:, 0], opened[2][:, 0] * np.exp(0.1 * (group == "B")))
    np.testing.assert_array_equal(law[2][:, 1], opened[2][:, 1])


# --------------------------------------------------------------------------- display and fit


@pytest.mark.parametrize("method", ["split", "layer"])
def test_a_splice_term_is_shown_as_its_piece_shows_it(method):
    case = CASES[method]()
    view, _, pieces = _open(case)
    for piece, session in pieces.items():
        model = view.piece_model(piece)
        for local in session.terms:
            key = global_key(piece, local)
            assert display_for(view, key) == display_for(model, local)
            assert term_y_label(view, key) == term_y_label(model, local)
            assert shown_raising(view, key) == shown_raising(model, local)
            assert fold_chart_display(key, view) == fold_chart_display(local, model)
            assert directed_operation(view, key, "snap_highest") == directed_operation(
                model, local, "snap_highest"
            )
    if method == "split":
        shown = display_for(view, "exceedance:region")
        assert (shown.kind, shown.link) == ("relativity", "logit")
        assert term_y_label(view, "exceedance:region") == "relativity of the odds"
    with pytest.raises(EditorKeyError):
        display_for(view, "mean:group")


def test_a_generalized_gamma_body_opens():
    case = compact_case("gg_body")
    _, _, pieces = _open(case)
    assert list(pieces["body"].terms) == ["mean:age", "mean:group", "scale:group"]


def test_the_fit_in_force_is_the_splices_core_until_it_is_refitted():
    case = copy.deepcopy(layer_case())
    view, _, _ = _open(case)
    other, _, _ = _open(case)
    assert is_splice(view) and is_splice(case.splice) and not is_splice(case.splice.body_)
    core = _fit_in_force(view)
    assert core is view.fit_in_force is SplicedFit.of(case.splice)
    assert _same_fit(view, other) and _fit_serial(view) == _fit_serial(other)
    assert not _same_fit(view, SpliceModelView(split_case().splice, splits=_open(split_case())[1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        case.splice.fit(case.X, case.y, case.counts, lambdas=case.splice.lambdas_)
    assert _fit_in_force(view) is not core
    assert view.piece_model("body").lss is case.splice.body_


def test_the_reference_row_holds_every_column_at_its_centre():
    """Read over the rows of positive count alone: the case's rows of zero count would move
    the median age, the most frequent group and region, and the offset column's median."""
    case = compact_case("excluded_split")
    view, _, _ = _open(case)
    row = view.reference_row()
    kept = case.counts > 0
    X = case.X
    assert list(row.columns) == ["age", "group", "region", "shift"]
    for column in ("age", "shift"):
        assert row.loc[0, column] == np.median(X[column].to_numpy()[kept])
        assert not np.median(X[column].to_numpy()) == row.loc[0, column]
    for column in ("group", "region"):
        assert row.loc[0, column] == X[column][kept].value_counts().idxmax()
        assert X[column].value_counts().idxmax() != row.loc[0, column]


# --------------------------------------------------------------------------- rows as the fit read them


def test_an_offset_the_fit_did_not_have_is_refused():
    """An absent offset is zero on both sides: an offset of zeros where the fit had none
    opens, and any other is not the fit's, for the chance above as for the body."""
    case = split_case()
    X, y, counts = case.X, case.y, case.counts
    zeros, ones = np.zeros(len(y)), np.ones(len(y))
    view, _, _ = _open(case, train_data=(X, y, counts, {"exceedance": zeros}))
    np.testing.assert_array_equal(view.piece_train("exceedance").offset, zeros[counts > 0])
    _refused(
        case,
        splice_open.OTHER_PIECE_ROWS.format(piece="chance above the threshold"),
        train_data=(X, y, counts, {"exceedance": ones}),
    )
    _refused(
        case,
        splice_open.OTHER_PIECE_ROWS.format(piece="body"),
        train_data=(X, y, counts, {"body.mean": ones}),
    )


@pytest.mark.parametrize("kind", ["excluded_split", "excluded_layer"])
def test_rows_of_zero_count_are_never_read(kind):
    """The fit drops the rows of zero count before it reads an amount or an offset, so opening
    does too: their amounts read "not recorded" and the chance above's offset column is
    missing there. Each piece's rows, response and offset are still the fit's."""
    case = compact_case(kind)
    view, _, _ = _open(case)
    kept = case.counts > 0
    y = np.where(kept, case.y, 0.0).astype(np.float64)
    responses = {
        "body": y if case.splice.method == "split" else np.minimum(y, U),
        "tail": y - U,
        "exceedance": (y > U).astype(float),
    }
    above = kept & (y > U)
    masks = {
        "body": kept & ~above if case.splice.method == "split" else kept,
        "tail": above,
        "exceedance": kept,
    }
    for piece in view.pieces:
        rows = np.flatnonzero(masks[piece])
        split = view.piece_train(piece)
        np.testing.assert_array_equal(split.y, responses[piece][rows])
        np.testing.assert_array_equal(split.sample_weight, case.counts[rows])
    if case.splice.method == "split":
        shift = case.X["shift"].to_numpy()[kept]
        np.testing.assert_array_equal(view.piece_train("exceedance").offset, shift)
        # The chance above's offset is its column; a second one is refused in the library's words.
        _refused(
            case,
            "train_data offsets: offset for 'exceedance' duplicates its declared column sources",
            train_data=(case.X, case.y, case.counts, {"exceedance": np.zeros(len(y))}),
        )
    unread = case.y.copy()
    unread[np.flatnonzero(kept)[0]] = "not recorded"
    _refused(case, splice_open.OTHER_AMOUNTS, train_data=(case.X, unread, case.counts))
    # Amounts in whatever form the fit reads: a list whose rows of zero count hold an empty
    # list opens on the same pieces; a Series labelled in another order than X is refused in
    # the fit's own words.
    ragged = [amount if count > 0 else [] for amount, count in zip(case.y, case.counts)]
    opened, _, _ = _open(case, train_data=(case.X, ragged, case.counts))
    for piece in view.pieces:
        np.testing.assert_array_equal(opened.piece_train(piece).y, view.piece_train(piece).y)
    reversed_labels = pd.Series(case.y, index=case.X.index[::-1])
    with pytest.raises(ValueError) as fitted:
        copy.deepcopy(case.splice).fit(case.X, reversed_labels, case.counts)
    _refused(case, str(fitted.value), train_data=(case.X, reversed_labels, case.counts))


def test_a_term_on_the_chance_aboves_own_offset_opens_and_edits():
    """SuperGLM builds the column of a term on its own offset (``OFFSET``) from the offset, so
    the chance above's rows carry it: its term weighs the rows by their offset, an edit is
    written through both routes, and another offset is not the fit's."""
    import superglm as sg
    from superglm.editor.terms import term_weights_from_data

    case = compact_case("offset_term")
    shift, counts = case.offsets["exceedance"], case.counts
    view, _, pieces = _open(case)
    session = pieces["exceedance"]
    assert list(session.terms) == [sg.OFFSET, "region"]
    kept = counts > 0
    term = session.terms[sg.OFFSET]
    frame = pd.DataFrame({sg.OFFSET: shift[kept]})
    expected = term_weights_from_data(frame, counts[kept], sg.OFFSET, term)
    np.testing.assert_array_equal(term.weights, expected)
    assert not np.array_equal(term.weights, np.ones(term.size))
    session.select_levels("region", ["R2"]).shift("region", 0.2)
    edit = {"exceedance:region": session.terms["region"]}
    region = case.X["region"].astype(str).to_numpy() == "R2"
    opened = case.splice.predict_survival(case.X, U, offsets=case.offsets)
    for statistics in (True, False):
        edited = splice_with_edits(view, edit, statistics=statistics)
        q = edited.predict_survival(case.X, U, offsets=case.offsets)
        moved = special.logit(q) - special.logit(opened)
        np.testing.assert_allclose(moved[region], 0.2, rtol=1e-9)
        np.testing.assert_allclose(moved[~region], 0.0, atol=1e-9)
    _refused(
        case,
        splice_open.OTHER_PIECE_ROWS.format(piece="chance above the threshold"),
        train_data=(case.X, case.y, counts, {"exceedance": 2 * shift}),
    )


def test_the_columns_the_fitted_chance_above_reads_are_checked_and_held():
    """Under the spline shorthand SuperGLM reads every column of X: a changed column it found
    for itself is not the fit's, and the reference row holds it so the splice can predict."""
    case = compact_case("auto_columns")
    assert "region" in case.splice.exceedance_._feature_order
    view, _, _ = _open(case)
    row = view.reference_row()
    assert set(row.columns) == {"age", "group", "region"}
    assert np.all(np.isfinite(case.splice.predict(row)))
    changed = case.X.copy()
    changed.loc[case.counts > 0, "region"] = "R1"
    _refused(
        case,
        splice_open.OTHER_PIECE_ROWS.format(piece="chance above the threshold"),
        train_data=(changed, case.y, case.counts),
    )
    _refused(
        case,
        splice_open.MISSING_COLUMN.format(column="region", piece="chance above the threshold"),
        terms=[],
        train_data=(case.X.drop(columns="region"), case.y, case.counts),
    )


def test_offsets_not_keyed_as_the_splice_takes_them_are_refused_in_its_words():
    case = split_case()
    names = "body.mean, body.scale, tail.scale, tail.shape and exceedance"
    X, y, counts = case.X, case.y, case.counts
    for offsets, given in (
        (np.zeros(len(y)), "an array"),
        ([[0.0], []], "an array"),
        ({"mean": np.zeros(len(y))}, "the name 'mean', which is not one of them"),
    ):
        sentence = splice_open.OFFSETS_BY_NAME.format(names=names, split="train", given=given)
        assert "SuperLSS" not in sentence
        _refused(case, sentence, train_data=(X, y, counts, offsets))


def test_an_offset_summed_from_mixed_sources_opens_within_its_rounding():
    """The fit sums the chance above's sources in declared order, opening the column and then
    the arrays' replacement: the two differ in the last bit and the frame the splice was
    fitted on opens. An offset off by more than that rounding on one row is refused."""
    case = compact_case("mixed_offsets")
    replacement = case.offsets["exceedance"]
    kept = case.counts > 0
    supplied = case.X["shift"].to_numpy()[kept] + replacement[kept]
    fitted = case.splice.exceedance_._fit_offset
    assert not np.array_equal(supplied, fitted)  # the event is forced, not hoped for
    view, _, _ = _open(case)
    np.testing.assert_allclose(view.piece_train("exceedance").offset, fitted, rtol=0, atol=1e-15)
    off = replacement.copy()
    off[np.flatnonzero(kept)[0]] += 1e-9
    _refused(
        case,
        splice_open.OTHER_PIECE_ROWS.format(piece="chance above the threshold"),
        train_data=(case.X, case.y, case.counts, {"exceedance": off}),
    )


def test_a_chance_above_that_kept_no_rows_opens_and_says_so():
    """A chance above fitted with retain_fit_state=False kept nothing to compare the rows
    with: opening goes ahead and says so, as a warning and as the piece session's notice. A
    chance above that kept its rows opens without it."""
    case = compact_case("code_compact")
    sentence = splice_open.UNCHECKED_EXCEEDANCE_ROWS
    with pytest.warns(UserWarning, match=re.escape(sentence)):
        _, _, pieces = _open(case)
    assert pieces["exceedance"]._notice == sentence
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _, _, pieces = _open(split_case())
    assert all(sentence not in str(warning.message) for warning in caught)
    assert pieces["exceedance"]._notice is None


def test_the_reference_row_holds_a_category_only_the_chance_above_reads_at_a_fitted_level():
    """An integer-coded category read by the chance above alone is held at its most common
    fitted level on the rows of positive count, never at a median between levels, and the
    splice predicts on the row."""
    case = compact_case("code_compact")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        view, _, _ = _open(case)
    row = view.reference_row()
    counted = case.X["code"].to_numpy()[case.counts > 0]
    assert np.median(counted) not in set(counted)  # the median is no level: the event is forced
    assert row.loc[0, "code"] == pd.Series(counted).value_counts().idxmax() == 1
    assert np.all(np.isfinite(case.splice.predict(row)))


def test_a_series_offset_opens_on_a_frame_with_its_index_reset():
    """A chance-above offset fitted as a labelled Series, opened on the same rows in the same
    order with the index reset and the offset given by position: the offset matches exactly,
    so it opens, as prediction accepts it. Demonstration: at 8162fbb72 the rounding allowance
    was read first, shaped the Series against the reset index and raised a raw ValueError."""
    import superglm as sg

    X, y, counts = book(300)
    X.index += 100
    fitted = pd.Series(np.linspace(-0.2, 0.2, len(X)), index=X.index)
    splice = sg.Splice(sg.GammaLS(), threshold=U, terms=[sg.cat("group")], exceedance_offset=fitted)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.fit(X, y, counts)
    offsets = {"exceedance": fitted.to_numpy()}
    view, _, _ = open_splice_pieces(
        splice, None, train_data=(X.reset_index(drop=True), y, counts, offsets), with_se=False
    )
    np.testing.assert_array_equal(
        view.piece_train("exceedance").offset, splice.exceedance_._fit_offset
    )
