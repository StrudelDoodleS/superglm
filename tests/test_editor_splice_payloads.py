"""A splice session's payloads, widget routes and reports (stage 5b plan §6.1, §6.2; A4, A5,
A8, A9, A11, A16, A17, A23, A25, A26).

Simulated data only (``tests/_splice_editor_cases.py``). Every reference is computed here from
the fitted pieces or the public library API: SciPy for the shares, ``threshold_stability`` for
the tail shape, ``Splice.scores`` with NumPy means for Validation.
"""

from __future__ import annotations

import ast
import io
import json
import re
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import joblib
import numpy as np
import pytest
from scipy import special, stats

import superglm as sg
import superglm.editor as ed
from superglm.distributional.results.fit import WallDecision
from superglm.editor.checks import CHECK_REPORTS, GRAPH_ARGUMENTS, GRAPH_FACETS
from superglm.editor.cv import NO_CV
from superglm.editor.diagnose import fit_trace
from superglm.editor.errors import EditorValueError
from superglm.editor.server import create_editor_app
from superglm.editor.splice.availability import (
    SESSION_TOOLS,
    SPLICE_UNAVAILABLE,
    STRUCTURAL,
    TERM_TOOLS,
)
from superglm.editor.splice.rows import AMOUNTS, COUNTS, MISSING_INPUT, NOT_NUMBERS
from superglm.editor.widget import EditorWidget
from tests._splice_editor_cases import book, build_case, layer_case, split_case

U = 10_000.0
# Each part's name at the threshold of the cases, which have no unit, and the line under it.
PARTS = {
    "body": ("Values up to 10,000", "How large ordinary values are · Gamma"),
    "exceedance": ("Chance of passing 10,000", "How often values go above · odds"),
    "tail": ("Values above 10,000", "How far values go above · generalised Pareto"),
}
ROOT = Path(__file__).resolve().parents[1]
SPLICE_PACKAGE = ROOT / "src" / "superglm" / "editor" / "splice"
NEUTRAL_COPY = ROOT / "tests" / "editor_frontend" / "neutral_copy.js"


def _session(case, **kwargs):
    return ed.edit(case.splice, train_data=case.train_data, **kwargs)


@pytest.fixture
def widget_of():
    opened: list[EditorWidget] = []

    def open_widget(session) -> EditorWidget:
        widget = _quiet_widget(session)
        opened.append(widget)
        return widget

    yield open_widget
    for widget in opened:
        widget.close()


def _quiet_widget(session) -> EditorWidget:
    return EditorWidget(session)


def _select_all(session, key: str) -> None:
    session.select_indices(key, np.arange(session.terms[key].size))


def _positive(case):
    return case.counts > 0


# --------------------------------------------------------------------------- A4: the card


def _observed_share(case) -> float:
    keep = _positive(case)
    w = case.counts[keep]
    return float(np.sum(w * (case.y[keep] > U)) / np.sum(w))


def _gamma_chance(mean, cv) -> np.ndarray:
    """P(Y > u) under a gamma of mean ``mean`` and coefficient of variation ``cv``."""
    shape = 1.0 / np.asarray(cv) ** 2
    return stats.gamma.sf(U, shape, scale=np.asarray(mean) / shape)


def _fitted_chance(case, *, mean_factor: float = 1.0, logit_shift: float = 0.0) -> np.ndarray:
    """q per row of positive count, read from the pieces: the chance above's mean (split), or
    the body's gamma survival at u (layer), with the edit moved by hand."""
    X = case.X[_positive(case)]
    if case.splice.method == "split":
        q = np.asarray(case.splice.exceedance_.predict(X), dtype=np.float64)
        return special.expit(special.logit(q) + logit_shift)
    body = case.splice.body_.predict_parameters(X)
    return _gamma_chance(mean_factor * body["mean"].to_numpy(), body["scale"].to_numpy())


def _weighted(case, values) -> float:
    w = case.counts[_positive(case)]
    return float(np.sum(w * values) / np.sum(w))


@pytest.mark.parametrize("case", [split_case, layer_case], ids=["split", "layer"])
def test_the_state_carries_the_threshold_card(case, widget_of):
    case = case()
    splice = widget_of(_session(case))._state()["splice"]
    assert splice["threshold"] == U
    assert splice["method"] == case.splice.method
    assert splice["unit"] is None
    assert splice["observed_share"] == pytest.approx(_observed_share(case), rel=1e-12)
    assert splice["fitted_share"] == pytest.approx(_weighted(case, _fitted_chance(case)), rel=1e-9)
    split = case.splice.method == "split"
    assert splice["share_source"] == ("exceedance" if split else "body")
    assert [piece["piece"] for piece in splice["pieces"]] == (
        ["body", "exceedance", "tail"] if split else ["body", "tail"]
    )
    # The tail shape and its band at u, as threshold_stability refits them there.
    table = sg.threshold_stability(
        case.X, case.y, thresholds=[U], tail=case.splice, sample_weight=case.counts
    ).table
    row = table.loc[table["threshold"] == U].iloc[0]
    shape = splice["tail_shape"]
    assert shape["level"] == 0.95
    assert shape["varies"] == []
    for field, column in (("value", "shape"), ("lower", "shape_lower"), ("upper", "shape_upper")):
        assert shape[field] == pytest.approx(row[column], rel=1e-8)


def test_a_shape_read_by_a_level_the_tail_never_saw_is_read_over_every_row(widget_of):
    """The tail-shape card averages across all rows when a trained level has no tail rows.

    If this fails, the summary card excludes rows from body-only levels instead of evaluating them
    at the tail's reference level. Mutation check: on ``617a73092`` the card averages over only
    the 300 rows at levels seen by the tail.
    """
    import pandas as pd

    rng = np.random.default_rng(869)
    group = np.repeat(["body-only", "both-1", "both-2"], [300, 150, 150])
    X = pd.DataFrame({"group": group})
    y = np.minimum(rng.gamma(3.0, 25.0, size=len(X)), 220.0)
    above = (group != "body-only") & (rng.random(len(X)) < 0.3)
    y[above] = 250.0 + rng.pareto(5.0, size=above.sum()) * 1000.0
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    splice = sg.Splice.from_models(
        body=sg.SuperLSS(body, body.mean(sg.cat("group")), body.scale()),
        tail=sg.SuperLSS(tail, tail.scale(), tail.shape(sg.cat("group"))),
        exceedance=sg.SuperGLM(family="binomial", terms=[sg.cat("group")]),
        threshold=250.0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        splice.fit(X, y)
    shape = widget_of(ed.edit(splice, train_data=(X, y), with_se=False))._state()["splice"][
        "tail_shape"
    ]
    named = X.astype({"group": "category"})
    row = sg.threshold_stability(named, y, thresholds=[250.0], tail=splice).table.iloc[0]
    assert shape["varies"] == ["group"]
    assert shape["scope"] is None
    for field, column in (("value", "shape"), ("lower", "shape_lower"), ("upper", "shape_upper")):
        assert shape[field] == pytest.approx(row[column], rel=1e-8)


def test_a_shape_that_varies_is_its_mean_over_the_rows_and_names_its_columns(widget_of):
    case = build_case("tail_shape")
    shape = widget_of(_session(case))._state()["splice"]["tail_shape"]
    table = sg.threshold_stability(
        case.X, case.y, thresholds=[U], tail=case.splice, sample_weight=case.counts
    ).table
    row = table.iloc[0]
    assert shape["varies"] == ["group"]
    assert shape["value"] == pytest.approx(row["shape"], rel=1e-8)
    assert [shape["lower"], shape["upper"]] == pytest.approx(
        [row["shape_lower"], row["shape_upper"]], rel=1e-8
    )


def _splice_of_tail_shapes(shapes, family, *, max_reml_iter=None):
    """A fitted split splice with one group of rows per entry of ``shapes``, each group's excesses
    over ``U`` at the plotting positions of a generalized Pareto of that shape; the tail's shape
    reads ``group`` when there are several. With ``max_reml_iter`` the tail's scale also reads a
    smooth of noise, whose smoothing search stops at that many iterations."""
    import pandas as pd

    n = 1_000
    p = (np.arange(n) + 0.5) / n
    below = U * p
    y = np.concatenate(
        [np.r_[below, U + stats.genpareto.ppf(p, xi, scale=5_000.0)] for xi in shapes]
    )
    X = pd.DataFrame(
        {
            "group": np.repeat([f"g{i}" for i in range(len(shapes))], 2 * n),
            "side": np.tile(["p", "q"], n * len(shapes)),
            "z": np.random.default_rng(0).uniform(size=len(y)),
        }
    )
    body = sg.GammaLS()
    terms = [sg.cat("group")] if len(shapes) > 1 else []
    scale = [] if max_reml_iter is None else [sg.s("z")]
    splice = sg.Splice.from_models(
        body=sg.SuperLSS(body, body.mean(), body.scale()),
        tail=sg.SuperLSS(family, family.scale(*scale), family.shape(*terms)),
        exceedance=sg.SuperGLM(family="binomial", terms=[sg.cat("side")]),
        threshold=U,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if max_reml_iter is None:
            splice.fit(X, y)
        else:
            splice.fit_reml(X, y, max_reml_iter=max_reml_iter)
    return splice, X, y


@pytest.mark.parametrize(
    ("shapes", "limits", "side", "limit"),
    [
        pytest.param(
            (-0.3,), (0.0, 1.0), "lower", "At its lower limit 0, so no band is given.", id="lower"
        ),
        pytest.param(
            (1.5,), (0.0, 1.0), "upper", "At its upper limit 1, so no band is given.", id="upper"
        ),
        pytest.param(
            (0.05,),
            (0.2, 0.8),
            "lower",
            "At its lower limit 0.2, so no band is given.",
            id="own-lower",
        ),
        pytest.param(
            (0.7,),
            (0.1, 0.4),
            "upper",
            "At its upper limit 0.4, so no band is given.",
            id="own-upper",
        ),
        pytest.param(
            (1.5,),
            (0.0, 0.9999999),
            "upper",
            "At its upper limit 0.9999999, so no band is given.",
            id="upper-just-below-one",
        ),
        pytest.param(
            (-0.3, -0.2),
            (0.0, 1.0),
            "lower",
            "At its lower limit 0, so no band is given.",
            id="varies-every-row-lower",
        ),
        pytest.param(
            (-0.3, 1.8),
            (0.0, 1.0),
            "both",
            "At its lower limit 0 or its upper limit 1 on every row above the threshold, so no "
            "band is given.",
            id="varies-every-row-both",
        ),
        pytest.param(
            (-0.3, 0.4),
            (0.0, 1.0),
            "lower",
            "At its lower limit 0 on 1,000 of the 2,000 rows above the threshold. "
            "The band may be unreliable.",
            id="varies-some-rows",
        ),
        # Within a hundredth of the limit and shown as 0.00, but held there by the data.
        pytest.param((0.004,), (0.0, 1.0), None, None, id="near"),
        pytest.param((0.3,), (0.0, 1.0), None, None, id="inside"),
    ],
)
def test_a_tail_shape_at_a_limit_says_so_in_place_of_a_band(shapes, limits, side, limit, widget_of):
    """A shape the data push to a limit of its range has no Wald band: on the link's scale it
    fills the range or, with rows at both limits, shrinks to a point. The card and the Summary
    tab name the limit instead, by the fit's own record of its rows, and keep the band where
    some rows hold the shape inside. ``threshold_stability`` still reports its interval."""
    family = sg.GeneralizedParetoLSS(shape_lower=limits[0], shape_upper=limits[1])
    splice, X, y = _splice_of_tail_shapes(shapes, family)
    widget = widget_of(ed.edit(splice, train_data=(X, y), with_se=False))
    shape = widget._state()["splice"]["tail_shape"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        row = sg.threshold_stability(X, y, thresholds=[U], tail=splice).table.iloc[0]
    assert row["wall"] == side
    if shapes == (0.004,):  # the fit looked at these rows, near the limit, and cleared them
        assert splice.tail_.result_.wall is not None and f"{row['shape']:.2f}" == "0.00"
    assert shape["value"] == pytest.approx(row["shape"], rel=1e-6)
    ends = [row["shape_lower"], row["shape_upper"]]
    assert np.all(np.isfinite(ends))
    withheld = limit is not None and limit.endswith("no band is given.")
    assert [shape["lower"], shape["upper"]] == (
        [None, None] if withheld else pytest.approx(ends, rel=1e-6)
    )
    assert shape["limit"] == limit
    assert widget._summary("in_force")["tail_shape"] == shape


@pytest.mark.parametrize(
    ("shapes", "where"),
    [
        ((-0.3,), "its lower limit 0"),
        ((-0.3, 0.4), "its lower limit 0 on 1,000 of the 2,000 rows above the threshold"),
    ],
    ids=["every-row", "some-rows"],
)
def test_a_shape_at_a_limit_has_no_band_when_the_smoothing_search_stopped_early(
    shapes, where, widget_of
):
    """The coefficients settle at the strengths where the search stopped, so the fit's record of
    its rows is settled while the Summary tab calls the tail not converged. The card must follow
    the Summary: it says so and gives no band."""
    splice, X, y = _splice_of_tail_shapes(shapes, sg.GeneralizedParetoLSS(), max_reml_iter=7)
    result = splice.tail_.result_
    assert result.wall.settled and not result.converged
    widget = widget_of(ed.edit(splice, train_data=(X, y), with_se=False))
    summary = widget._summary("in_force")
    assert [p["converged"] for p in summary["pieces"] if p["piece"] == "tail"] == [False]
    shape = summary["tail_shape"]
    assert (
        shape["limit"]
        == f"At {where}. The fit above the threshold did not converge, so no band is given."
    )
    assert [shape["lower"], shape["upper"]] == [None, None]


def test_an_early_stop_away_from_a_shape_limit_keeps_the_band(widget_of):
    """An unfinished smoothing search alone must not trigger the limit warning."""
    splice, X, y = _splice_of_tail_shapes((0.3,), sg.GeneralizedParetoLSS(), max_reml_iter=1)
    result = splice.tail_.result_
    assert not result.converged
    assert result.wall is None or result.wall.side is None
    widget = widget_of(ed.edit(splice, train_data=(X, y), with_se=False))
    shape = widget._summary("in_force")["tail_shape"]
    assert shape["limit"] is None
    assert shape["lower"] < shape["value"] < shape["upper"]
    assert widget._state()["splice"]["tail_shape"] == shape


@pytest.mark.parametrize(
    ("wall", "sentence", "banded"),
    [
        (None, None, True),
        (WallDecision((0, 0), (0, 0), 970), None, True),
        (WallDecision((0, 0), (970, 0), 970), "At its lower limit 0, so no band is given.", False),
        (
            WallDecision((0, 900), (0, 70), 970),
            "At its upper limit 0.5, so no band is given.",
            False,
        ),
        (
            WallDecision((0, 0), (0, 3), 970),
            "At its upper limit 0.5 on 3 of the 970 rows above the threshold. "
            "The band may be unreliable.",
            True,
        ),
        (
            WallDecision((970, 0), (0, 0), 970, settled=False),
            "Near its lower limit 0. The fit above the threshold did not converge, so no band is given.",
            False,
        ),
        (
            WallDecision((0, 12), (0, 0), 970, settled=False),
            "Near its upper limit 0.5 on 12 of the 970 rows above the threshold. "
            "The fit above the threshold did not converge, so no band is given.",
            False,
        ),
        (
            WallDecision((0, 0), (0, 970), 970, settled=False),
            "Near its upper limit 0.5. The fit above the threshold did not converge, so no band is given.",
            False,
        ),
    ],
)
def test_the_limit_sentence_follows_the_fits_record_of_its_rows(wall, sentence, banded):
    """Rows clipped at a limit count with those pressed against it, and a fit that stopped
    before converging is never said to have reached one."""
    from superglm.editor.splice.summary import shape_limit

    converged = wall is None or wall.settled
    assert shape_limit(wall, 0.0, 0.5, converged=converged) == (sentence, banded)


# --------------------------------------------------------------------------- A5: the share in force


def test_a_layer_body_edit_moves_the_share_in_force(widget_of):
    case = layer_case()
    session = _session(case)
    widget = widget_of(session)
    _select_all(session, "body.mean:group")
    session.shift("body.mean:group", float(np.log(1.1)))
    summary = widget._summary("in_force")
    expected = _weighted(case, _fitted_chance(case, mean_factor=1.1))
    assert summary["in_force_share"] == pytest.approx(expected, rel=1e-9)
    assert summary["fitted_share"] == pytest.approx(_weighted(case, _fitted_chance(case)), rel=1e-9)
    assert summary["in_force_share"] > summary["fitted_share"]
    # The opened fit's share, asked as the original, is the record's.
    assert widget._summary("original")["in_force_share"] == summary["fitted_share"]


def test_a_split_share_moves_with_the_chance_above_only(widget_of):
    case = split_case()
    session = _session(case)
    widget = widget_of(session)
    fitted = widget._summary("in_force")["fitted_share"]
    _select_all(session, "body.mean:group")
    session.shift("body.mean:group", 0.3)
    assert widget._summary("in_force")["in_force_share"] == pytest.approx(fitted, rel=1e-12)
    _select_all(session, "exceedance:group")
    session.shift("exceedance:group", 0.25)
    expected = _weighted(case, _fitted_chance(case, logit_shift=0.25))
    assert widget._summary("in_force")["in_force_share"] == pytest.approx(expected, rel=1e-9)


# --------------------------------------------------------------------------- A11: the Summary tab


@pytest.mark.parametrize("case", [split_case, layer_case], ids=["split", "layer"])
def test_the_summary_tab_shows_the_splice_and_its_pieces(case, widget_of):
    case = case()
    widget = widget_of(_session(case))
    payload = widget._summary("in_force")
    method = case.splice.method
    assert payload["kind"] == "splice"
    assert payload["header"] == f"Splice · Gamma up to 10,000 · generalised Pareto above · {method}"
    assert payload["rows"] == int(np.count_nonzero(_positive(case)))
    library = case.splice.summary()
    assert payload["observed_share"] == library.observed_share
    assert payload["fitted_share"] == library.fitted_share
    assert payload["tail_shape"] == widget._state()["splice"]["tail_shape"]
    pieces = library.pieces
    order = ["body", "exceedance", "tail"] if method == "split" else ["body", "tail"]
    assert [row["piece"] for row in payload["pieces"]] == order
    assert sorted(order) == sorted(pieces.index)
    assert [row["label"] for row in payload["pieces"]] == [PARTS[p][0] for p in order]
    assert [row["rows"] for row in payload["pieces"]] == [pieces.loc[p, "rows"] for p in order]
    assert [row["converged"] for row in payload["pieces"]] == [
        bool(pieces.loc[p, "converged"]) for p in order
    ]
    terms = {row["piece"]: row["terms"] for row in payload["pieces"]}
    assert terms["body"] == "Mean: age, group · CV: group"
    assert terms["tail"] == "Scale: age, group · Shape: one value"
    if method == "split":
        assert terms["exceedance"] == "age, group, region"
    assert set(payload) >= {"model_revision", "request_sequence", "in_force"}
    assert payload["in_force"] == widget._state()["in_force"]


# --------------------------------------------------------------------------- §6.1: the terms


def test_the_parts_are_named_by_the_threshold_and_its_unit(widget_of):
    """Splice headings and summary payloads would show stale or mismatched part names if they did
    not follow the model's threshold, unit and method."""
    split = widget_of(_session(split_case(), amount_unit="€"))
    names = {
        "body": "Values up to €10,000",
        "exceedance": "Chance of passing €10,000",
        "tail": "Values above €10,000",
    }
    terms = split._state()["terms"].values()
    assert {term["piece"]: term["piece_label"] for term in terms} == names
    summary = split._summary("in_force")
    assert {row["piece"]: row["label"] for row in summary["pieces"]} == names
    assert summary["header"] == "Splice · Gamma up to €10,000 · generalised Pareto above · split"
    headings = split._state()["splice"]["pieces"]
    assert [(h["piece"], h["label"], h["note"]) for h in headings] == [
        (piece, names[piece], PARTS[piece][1]) for piece in names
    ]

    # Another threshold, a log-normal below it, no unit and no chance part.
    X, y, counts = book()
    family = sg.LogNormalLS()
    other = sg.Splice(family, family.mean(sg.cat("group")), threshold=8_000.5, method="layer")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        other.fit_reml(X, y, counts)
    layer = widget_of(ed.edit(other, train_data=(X, y, counts)))._state()["splice"]["pieces"]
    assert [(h["piece"], h["label"], h["note"]) for h in layer] == [
        ("body", "Values up to 8,000.5", "How large ordinary values are · Log-normal"),
        ("tail", "Values above 8,000.5", PARTS["tail"][1]),
    ]


def test_each_term_names_its_piece_and_switches_off_the_tools_that_refit(widget_of):
    session = _session(split_case())
    terms = widget_of(session)._state()["terms"]
    assert list(terms) == list(session.terms)
    expected = {
        "body.mean:age": ("body", *PARTS["body"], "Mean", "relativity"),
        "body.scale:group": ("body", *PARTS["body"], "CV", "relativity of the CV"),
        "exceedance:region": (
            "exceedance",
            *PARTS["exceedance"],
            None,
            "relativity of the odds",
        ),
        "tail.scale:age": ("tail", *PARTS["tail"], "Scale", None),
    }
    for key, (piece, label, note, parameter_label, y_label) in expected.items():
        term = terms[key]
        assert (term["piece"], term["piece_label"], term["piece_note"]) == (piece, label, note)
        assert term["parameter"] == key.partition(":")[0]
        assert term["parameter_label"] == parameter_label
        if y_label is not None:
            assert term["y_label"] == y_label
        column = key.partition(":")[2]
        assert term["term_label"] == term["title"] == term["x_label"] == column
        assert term["unavailable"] == {tool: STRUCTURAL for tool in TERM_TOOLS}
        assert term["knots"]["available"] is False and term["knots"]["reason"] == STRUCTURAL
        assert term["shape"]["available"] is False and term["shape"]["reason"] == STRUCTURAL
        assert term["pending"] is None and term["unseen"] is None
        assert term["unsmoothed"] is False
        assert "display" in term
    assert terms["exceedance:region"]["display"] == {"kind": "relativity", "link": "logit"}
    assert terms["exceedance:region"]["parameter_role"] == "average"


def test_a_term_shows_its_pieces_curve(widget_of):
    session = _session(layer_case())
    terms = widget_of(session)._state()["terms"]
    piece = session.pieces["body"]
    own = piece.terms["mean:group"]
    shown = terms["body.mean:group"]
    np.testing.assert_array_equal(shown["y"], np.exp(own.edited_log_effect))
    assert shown["levels"] == own.levels


# --------------------------------------------------------------------------- A8: the timeline


def test_history_entries_name_their_piece_and_predictor(widget_of):
    session = _session(split_case())
    widget = widget_of(session)
    for key in ("body.scale:group", "exceedance:group", "tail.scale:group"):
        _select_all(session, key)
        session.shift(key, 0.1)
    session.revert_to_reference_model()
    timeline = widget._state()["timeline"]
    entries = [entry for entry in timeline if entry["kind"] != "marker"]
    fields = [
        (e["term"], e["piece"], e["piece_label"], e["predictor"], e["predictor_label"])
        for e in entries
    ]
    assert fields == [
        ("body.scale:group", "body", PARTS["body"][0], "body.scale", "CV"),
        ("exceedance:group", "exceedance", PARTS["exceedance"][0], "exceedance", None),
        ("tail.scale:group", "tail", PARTS["tail"][0], "tail.scale", "Scale"),
        (None, None, None, None, None),
    ]
    assert entries[0]["term_label"] == "group"


# --------------------------------------------------------------------------- A9: tools off


def test_the_session_lists_every_tool_it_does_not_offer(widget_of):
    state = widget_of(_session(layer_case()))._state()
    assert state["unavailable"] == {tool: SPLICE_UNAVAILABLE[tool] for tool in SESSION_TOOLS}
    assert len(SESSION_TOOLS) == 13
    assert "cv" not in state["unavailable"]
    assert "summary" not in state["unavailable"]
    assert state["response_kind"] == "amount"


_REFUSED_ROUTES = {
    "export_xlsx": lambda w: w._export_bytes("xlsx"),
    "export_structure": lambda w: w._export_bytes("structure"),
    "export_final": lambda w: w._export_bytes("final"),
    "export_report": lambda w: w._export_bytes("report"),
    "rating_table": lambda w: w._rating_table("body.mean:age"),
    "final_fit": lambda w: w._job_start("final_fit"),
    "refit_offset": lambda w: w._refit_offset(),
    "profile_distribution": lambda w: w._start_profile_distribution_job("scale"),
    "structural": lambda w: w._stage("collapse", "body.mean:group", {}),
    "refit": lambda w: w._refit_pending(),
    "unseen": lambda w: w._set_unseen("body.mean:group", "base"),
    "free_levels": lambda w: w._free_level_comparison("body.mean:group"),
    "unsmoothed": lambda w: w._unsmoothed_line("body.mean:age"),
}


@pytest.mark.parametrize("tool", sorted(_REFUSED_ROUTES))
def test_each_route_of_a_tool_off_refuses_in_its_sentence(tool, widget_of):
    widget = widget_of(_session(layer_case()))
    with pytest.raises(EditorValueError) as refused:
        _REFUSED_ROUTES[tool](widget)
    assert refused.value.public_message == SPLICE_UNAVAILABLE[tool]


def test_metrics_answer_calmly_in_their_sentence(widget_of):
    widget = widget_of(_session(layer_case()))
    payload = widget._metrics("deviance")
    assert payload["available"] is False
    assert payload["error"] == SPLICE_UNAVAILABLE["metrics"]


# --------------------------------------------------------------------------- A16: Validation


def _validation_split():
    X, y, counts = book(n=1_200, seed=7)
    return X, y, counts


def _count_means(splice, X, y, counts) -> dict[str, float]:
    table = splice.scores(X, y, sample_weight=counts)
    keep = counts > 0
    w = counts[keep]
    mean = np.asarray(splice.predict(X))[keep]
    return {
        "log_score": float(np.sum(table["log"].to_numpy()[keep]) / np.sum(w)),
        "crps": float(np.sum(table["crps"].to_numpy()[keep]) / np.sum(w)),
        "actual_expected": float(np.sum(w * y[keep]) / np.sum(w * mean)),
    }


@pytest.mark.parametrize("case", [split_case, layer_case], ids=["split", "layer"])
def test_validation_scores_each_split_by_the_whole_law(case, widget_of):
    case = case()
    held = _validation_split()
    session = _session(case, validation_data=held)
    widget = widget_of(session)
    report = widget._report("validation")
    assert report["metric_labels"] == {
        "log_score": "Log score",
        "crps": "CRPS",
        "actual_expected": "Actual / expected",
    }
    splits = {split["name"]: split for split in report["splits"]}
    for name, (X, y, counts) in (("train", case.train_data), ("validation", held)):
        expected = _count_means(case.splice, X, y, counts)
        got = splits[name]["metrics"]["original"]
        for metric, value in expected.items():
            assert got[metric] == pytest.approx(value, rel=1e-12), (name, metric)
    # After an edit, the edited splice scores the held-out rows, paired against the fit.
    key = "body.mean:group"
    _select_all(session, key)
    session.shift(key, 0.2)
    edited = session.to_model()
    report = widget._report("validation")
    validation = next(split for split in report["splits"] if split["name"] == "validation")
    expected = _count_means(edited, *held)
    for metric, value in expected.items():
        assert validation["metrics"]["edited"][metric] == pytest.approx(value, rel=1e-10)
    paired = validation["metrics"]["paired"]
    direct = sg.compare(edited, case.splice, held[0], held[1], which="log", sample_weight=held[2])
    assert paired["log_score"]["difference"] == pytest.approx(
        direct.overall["mean_diff"], rel=1e-10
    )


def _splits(widget) -> dict[str, dict]:
    return {split["name"]: split for split in widget._report("validation")["splits"]}


@pytest.mark.parametrize("case", [split_case, layer_case], ids=["split", "layer"])
def test_counts_that_are_not_whole_refuse_that_split_alone(case, widget_of):
    case = case()
    X, y, counts = _validation_split()
    counts = counts.copy()
    counts[np.flatnonzero(counts > 0)[0]] = 0.5
    session = _session(case, validation_data=_validation_split(), test_data=(X, y, counts))
    splits = _splits(widget_of(session))
    assert splits["test"]["error"] == COUNTS.format(split="Test")
    for name in ("train", "validation"):
        assert "error" not in splits[name], name
        assert np.isfinite(splits[name]["metrics"]["original"]["log_score"]), name


def _short_split():
    """A held-out split of fewer rows than the export's check reads (512), so it reads all."""
    return book(n=400, seed=7)


def _unseen_on_a_row_of_count_zero():
    """``_short_split`` with one row of count zero moved to a level no piece saw."""
    X, y, counts = _short_split()
    X = X.copy()
    X["group"] = X["group"].cat.add_categories("never-seen")
    X.loc[X.index[np.flatnonzero(counts == 0)[0]], "group"] = "never-seen"
    return X, y, counts


@pytest.mark.parametrize("case", [split_case, layer_case], ids=["split", "layer"])
def test_a_row_of_count_zero_is_never_predicted(case, widget_of):
    """Validation and the export's check read the rows ``Splice.scores`` reads: a row of
    count zero is left out, so a level no piece saw there changes nothing."""
    case = case()
    clean = _short_split()
    session = _session(case, validation_data=_unseen_on_a_row_of_count_zero())
    widget = widget_of(session)
    got = _splits(widget)["validation"]["metrics"]["original"]
    for metric, value in _count_means(case.splice, *clean).items():
        assert got[metric] == pytest.approx(value, rel=1e-12), metric
    key = "body.mean:group"
    _select_all(session, key)
    session.shift(key, 0.2)
    edited = session.to_model()
    validation = _splits(widget)["validation"]["metrics"]
    for metric, value in _count_means(edited, *clean).items():
        assert validation["edited"][metric] == pytest.approx(value, rel=1e-10), metric
    direct = sg.compare(edited, case.splice, *clean[:2], which="log", sample_weight=clean[2])
    assert validation["paired"]["log_score"]["difference"] == pytest.approx(
        direct.overall["mean_diff"], rel=1e-10
    )
    loaded = joblib.load(io.BytesIO(widget._export_bytes("joblib").data))
    np.testing.assert_array_equal(loaded.predict(case.X), edited.predict(case.X))


def test_a_split_the_pieces_cannot_read_refuses_in_the_editors_own_sentences(widget_of):
    """An amount that is not positive gets the rows' sentence, and a split missing a column
    the editor's sentence: never the library's error."""
    X, y, counts = _validation_split()
    y = y.copy()
    y[np.flatnonzero(counts > 0)[0]] = 0.0
    session = _session(
        split_case(),
        validation_data=(X.drop(columns="age"), *_validation_split()[1:]),
        test_data=(X, y, counts),
    )
    splits = _splits(widget_of(session))
    assert splits["test"]["error"] == AMOUNTS.format(split="Test", rows=1)
    assert splits["validation"]["error"] == MISSING_INPUT.format(
        split="Validation", column="age", piece="values up to the threshold"
    )
    assert _banned_in(splits["test"]["error"] + splits["validation"]["error"]) == []


@pytest.mark.parametrize("case", [split_case, layer_case], ids=["split", "layer"])
def test_an_amount_that_is_not_a_number_is_read_only_on_counted_rows(case, widget_of):
    """Text on a row of count zero is never read, as ``Splice.scores`` never reads it: the
    split scores as its counted rows do. On a counted row it refuses that split alone."""
    case = case()
    X, y, counts = _short_split()
    unused, unread = y.astype(object), y.astype(object)
    unused[np.flatnonzero(counts == 0)[0]] = "not recorded"
    unread[np.flatnonzero(counts > 0)[0]] = "not recorded"
    session = _session(case, validation_data=(X, unused, counts), test_data=(X, unread, counts))
    splits = _splits(widget_of(session))
    for metric, value in _count_means(case.splice, X, y, counts).items():
        assert splits["validation"]["metrics"]["original"][metric] == pytest.approx(
            value, rel=1e-12
        ), metric
    assert splits["test"]["error"] == NOT_NUMBERS.format(split="Test")
    assert np.isfinite(splits["train"]["metrics"]["original"]["log_score"])


# --------------------------------------------------------------------------- A17: the reports


def test_cross_validation_asks_for_a_result_and_final_fit_is_not_offered(widget_of):
    widget = widget_of(_session(split_case()))
    cv = widget._report("cv")
    assert cv["note"] == NO_CV
    assert cv["results"] == [] and cv["metrics"] == []
    assert cv["run_cv"] == {"available": False, "reason": NO_CV, "note": None}
    assert cv["final_fit"]["reason"] == SPLICE_UNAVAILABLE["final_fit"]
    final = widget._report("final")
    assert final["available"] is False
    assert final["note"] == final["error"] == SPLICE_UNAVAILABLE["final_fit"]


@pytest.mark.parametrize("case", [split_case, layer_case], ids=["split", "layer"])
def test_the_smoothing_search_shows_each_pieces_trace(case, widget_of):
    case = case()
    session = _session(case)
    payload = widget_of(session)._report("diagnose")
    pieces = ["body", "exceedance", "tail"] if case.splice.method == "split" else ["body", "tail"]
    assert [fit["id"] for fit in payload["fits"]] == pieces
    assert [fit["label"] for fit in payload["fits"]] == [PARTS[p][0] for p in pieces]
    for fit, piece in zip(payload["fits"], pieces, strict=True):
        own = fit_trace(session.model.piece_model(piece), fit_id=piece, label="")
        prefix = f"{piece}." if piece != "exceedance" else "exceedance:"
        assert fit["terms"] == {f"{prefix}{local}": cell for local, cell in own["terms"].items()}
        assert fit["path"] == own["path"]
    assert all(term["name"] in session.terms for term in payload["terms"])


# --------------------------------------------------------------------------- A23: export


def test_the_exported_splice_round_trips_with_its_history(widget_of):
    case = split_case()
    session = _session(case)
    widget = widget_of(session)
    for key in ("body.mean:group", "exceedance:region"):
        _select_all(session, key)
        session.shift(key, 0.15)
    exported = widget._export_bytes("joblib")
    loaded = joblib.load(io.BytesIO(exported.data))
    np.testing.assert_array_equal(loaded.predict(case.X), session.to_model().predict(case.X))
    assert loaded._editor_history == session.editor_history_records()
    assert [entry["predictor"] for entry in loaded._editor_history] == [
        "body.mean",
        "exceedance",
    ]
    # The opened splice is untouched.
    assert not hasattr(case.splice, "_editor_history")


def test_a_splice_with_no_edit_exports_as_fitted(widget_of):
    case = layer_case()
    widget = widget_of(_session(case))
    loaded = joblib.load(io.BytesIO(widget._export_bytes("joblib").data))
    assert type(loaded) is type(case.splice)
    np.testing.assert_array_equal(loaded.predict(case.X), case.splice.predict(case.X))
    assert loaded._editor_history == []
    assert not hasattr(case.splice, "_editor_history")


# --------------------------------------------------------------------------- notices


def test_a_piece_sessions_notice_reaches_the_page_once(widget_of):
    session = _session(layer_case())
    widget = widget_of(session)
    session.pieces["tail"]._notice = "The tail piece says this."
    session.pieces["body"]._notice = "The body piece says that."
    assert widget._state()["notice"] == "The body piece says that. The tail piece says this."
    assert widget._state()["notice"] is None


# --------------------------------------------------------------------------- A25: neutral words


def _banned_words() -> list[str]:
    listed = re.search(
        r"BANNED_WORDS = Object\.freeze\(\[(.*?)\]\)", NEUTRAL_COPY.read_text(), re.S
    )
    assert listed is not None
    return [*re.findall(r'"([^"]+)"', listed.group(1)), "price", "priced", "charged"]


def _banned_in(text: str) -> list[str]:
    found = []
    for word in _banned_words():
        stem = re.escape(word).replace(r"\ ", r"\s+")
        plural = f"(?:{stem}|{stem[:-1]}ies)" if word.endswith("y") else f"{stem}(?:s|es)?"
        if re.search(rf"\b{plural}\b", text, re.I):
            found.append(word)
    return found


def _module_strings(path: Path) -> list[str]:
    """Every sentence of a module: its string constants of more than one word, docstrings
    aside. A one-word string is a value the code reads, such as a weight semantics."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docstrings = {
        id(node.body[0].value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef)
        and node.body
        and isinstance(node.body[0], ast.Expr)
        and isinstance(node.body[0].value, ast.Constant)
    }
    return [
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and " " in node.value.strip()
        and id(node) not in docstrings
    ]


def test_every_sentence_of_the_splice_package_is_neutral():
    found = {
        path.name: words
        for path in sorted(SPLICE_PACKAGE.glob("*.py"))
        for text in _module_strings(path)
        if (words := _banned_in(text))
    }
    assert found == {}


def _labels(payload) -> list[str]:
    if isinstance(payload, dict):
        return [s for value in payload.values() for s in _labels(value)]
    if isinstance(payload, list):
        return [s for value in payload for s in _labels(value)]
    return [payload] if isinstance(payload, str) else []


@pytest.mark.parametrize("case", [split_case, layer_case], ids=["split", "layer"])
def test_every_label_the_payloads_send_is_neutral(case, widget_of):
    session = _session(case())
    widget = widget_of(session)
    _select_all(session, "body.mean:group")
    session.shift("body.mean:group", 0.1)
    payloads = [
        widget._state(),
        widget._summary("in_force"),
        widget._report("cv"),
        widget._report("final"),
        widget._report("diagnose"),
        widget._report("validation"),
        widget._metrics("deviance"),
        widget._distribution("body.mean:group"),
        widget._risk([{}], layer={"attachment": 20_000.0, "end": 50_000.0}),
    ]
    words = {text: _banned_in(text) for p in payloads for text in _labels(p) if _banned_in(text)}
    assert words == {}


# --------------------------------------------------------------------------- A26: every route


class _Answer:
    def __init__(self, status_code: int, body):
        self.status_code = status_code
        self._body = body

    def json(self):
        return self._body


class _Client:
    """Requests to the widget's own local server, with its token (``test_editor_security``)."""

    def __init__(self, widget):
        self.widget = widget

    def _send(self, path: str, payload) -> _Answer:
        request = urllib.request.Request(
            f"{self.widget.url}{path}",
            data=None if payload is None else json.dumps(payload).encode(),
            headers={
                "X-SuperGLM-Editor-Token": self.widget._token,
                "Content-Type": "application/json",
            },
        )
        try:
            response = urllib.request.urlopen(request, timeout=120)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            body = response.read()
            kind = response.headers.get("Content-Type") or ""
            return _Answer(response.code, json.loads(body) if "json" in kind else body)

    def post(self, path: str, json=None) -> _Answer:  # noqa: A002 - the request's body
        return self._send(path, {} if json is None else json)

    def get(self, path: str) -> _Answer:
        return self._send(path, None)


def _client(widget) -> _Client:
    return _Client(widget)


def _requests(key: str) -> dict[str, tuple[str, str, dict | None]]:
    """A request to each route, by route path as the app declares it: the method, the path
    asked (a dynamic route's filled in) and the body, for a splice term ``key``."""
    gets = {
        "/": ("/", None),
        "/assets/{asset_path:path}": ("/assets/main.js", None),
        "/favicon.ico": ("/favicon.ico", None),
        "/state": ("/state", None),
        "/download_export": ("/download_export?format=joblib", None),
        "/profile_distribution/status/{job_id}": ("/profile_distribution/status/none", None),
    }
    posts = {
        "/term": ("post", {"term": key}),
        "/select": ("post", {"term": key, "indices": [0]}),
        "/op": ("post", {"operation": "shift_up", "term": key}),
        "/drag": ("post", {"term": key, "indices": [0], "delta": 0.05}),
        "/control": ("post", {"term": "body.mean:age", "handle_index": 0, "value": 1.02}),
        "/control_count": ("post", {"term": "body.mean:age", "count": 6}),
        "/metrics": ("post", {"metric": "deviance"}),
        "/summary": ("post", {"source": "in_force"}),
        "/report": ("post", {"report": "validation"}),
        "/export_file": ("post", {"format": "xlsx", "directory": "."}),
        "/rule_cost": ("post", {"term": key, "index": 0}),
        "/free_levels": ("post", {"term": key}),
        "/unsmoothed": ("post", {"term": "body.mean:age"}),
        "/rating_table": ("post", {"term": key}),
        "/distribution": ("post", {"feature": key}),
        "/risk": ("post", {"risks": [{}], "layer": {"attachment": 20_000, "end": 50_000}}),
        "/risk_row": ("post", {"index": 0}),
        "/save_directory": ("post", {"path": str(ROOT)}),
        "/refit_offset": ("post", {}),
        "/profile_distribution/start": ("post", {"parameter": "scale"}),
        "/job_start": ("post", {"kind": "final_fit"}),
        "/job_status": ("post", {"job_id": "none"}),
        "/job_cancel": ("post", {"job_id": "none"}),
        "/reorder_levels": ("post", {"term": key, "target_index": 0}),
        "/revert_to_original": ("post", {}),
        "/stage": ("post", {"operation": "collapse", "term": key, "params": {}}),
        "/refit_pending": ("post", {}),
        "/set_unseen": ("post", {"term": key, "unseen": "base"}),
        "/note": ("post", {"id": "0000000", "note": "x"}),
    }
    return {
        **{route: ("GET", path, body) for route, (path, body) in gets.items()},
        **{route: ("POST", route, body) for route, (_, body) in posts.items()},
    }


#: The status each route answers on a splice: 200 where the tool is offered (or answers
#: calmly in its sentence), 400 where a splice refuses it in its sentence, and 400, the
#: editor's answer for every model, where the request names a job or step that does not exist.
_ROUTE_STATUS = {
    "/": 200,
    "/assets/{asset_path:path}": 200,
    "/favicon.ico": 204,
    "/state": 200,
    "/download_export": 200,
    "/profile_distribution/status/{job_id}": 400,
    "/term": 200,
    "/select": 200,
    "/op": 200,
    "/drag": 200,
    "/control": 200,
    "/control_count": 200,
    "/metrics": 200,
    "/summary": 200,
    "/report": 200,
    "/export_file": 400,
    "/rule_cost": 400,
    "/free_levels": 400,
    "/unsmoothed": 400,
    "/rating_table": 400,
    "/distribution": 200,
    "/risk": 200,
    "/risk_row": 200,
    "/save_directory": 200,
    "/refit_offset": 400,
    "/profile_distribution/start": 400,
    "/job_start": 400,
    "/job_status": 400,
    "/job_cancel": 400,
    "/reorder_levels": 200,
    "/revert_to_original": 200,
    "/stage": 400,
    "/refit_pending": 400,
    "/set_unseen": 400,
    "/note": 400,
}


#: The tool whose sentence each refusing route answers with on a splice.
_ROUTE_REFUSAL = {
    "/export_file": "export_xlsx",
    "/rule_cost": "refit",
    "/free_levels": "free_levels",
    "/unsmoothed": "unsmoothed",
    "/rating_table": "rating_table",
    "/refit_offset": "refit_offset",
    "/profile_distribution/start": "profile_distribution",
    "/job_start": "final_fit",
    "/stage": "structural",
    "/refit_pending": "refit",
    "/set_unseen": "unseen",
}


def test_every_route_answers_on_a_splice_offered_or_refused():
    session = _session(split_case())
    widget = _quiet_widget(session)
    try:
        client = _client(widget)
        app = create_editor_app(widget)
        routes = {
            route.path
            for route in app.routes
            if {"GET", "POST"} & set(getattr(route, "methods", ()) or ())
        }
        requests = _requests("body.mean:group")
        # Opening a directory starts the desktop's file browser, which a test must not do, and
        # reads no model: it is the one route left out.
        assert routes - {"/open_directory"} == set(requests), "a route without a request here"
        assert set(_ROUTE_STATUS) == set(requests)
        answers = {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for route, (method, path, body) in requests.items():
                answers[route] = (
                    client.get(path) if method == "GET" else client.post(path, json=body)
                )
        statuses = {route: answer.status_code for route, answer in answers.items()}
        assert statuses == _ROUTE_STATUS
        refused = {path: r.json()["error"] for path, r in answers.items() if r.status_code == 400}
        # A request naming a job or entry that does not exist gets the editor's answer for
        # every model; every other refusal is its tool's own splice sentence.
        unknown = {"/profile_distribution/status/{job_id}", "/job_status", "/job_cancel", "/note"}
        sentences = set(SPLICE_UNAVAILABLE.values())
        assert not {refused[path] for path in unknown} & sentences
        assert {path: refused[path] for path in set(refused) - unknown} == {
            path: SPLICE_UNAVAILABLE[tool] for path, tool in _ROUTE_REFUSAL.items()
        }
        assert answers["/state"].json()["splice"]["method"] == "split"
        assert answers["/summary"].json()["kind"] == "splice"
    finally:
        widget.close()


def _report_names() -> list[str]:
    """Every name ``/report`` answers: the four pages, the default checks, the graphs a user
    adds and their facets."""
    return sorted(
        {"validation", "cv", "final", "diagnose", *CHECK_REPORTS, *GRAPH_ARGUMENTS, *GRAPH_FACETS}
    )


def _report_inputs(report: str) -> list[str] | None:
    """The arguments a graph (or a facet, its graph's) reads, as many as it takes."""
    kind, count, _ = GRAPH_ARGUMENTS.get(GRAPH_FACETS.get(report, report), ("none", 0, 0))
    if kind == "columns":
        return ["age", "group"][:count]
    if kind == "threshold":
        return [str(U)]
    return [] if kind == "split" else None


def _assert_report_answers(report: str, response) -> None:
    """One ``/report`` answer on a splice without an edit."""
    assert response.status_code == 200, (report, response.json())
    body = response.json()
    assert body["report"] == report
    # Only the Final fit page answers in its sentence; every other report has a body.
    error = SPLICE_UNAVAILABLE["final_fit"] if report == "final" else None
    assert body.get("error") == error, body
    if report == "validation":
        assert [split["name"] for split in body["splits"]] == ["train", "validation"]
        for split in body["splits"]:
            assert np.isfinite(split["metrics"]["original"]["log_score"]), split["name"]
    elif report == "cv":
        assert body["run_cv"]["reason"] == NO_CV
    elif report == "diagnose":
        assert len(body["fits"]) == 2 and body["terms"]
    elif report in CHECK_REPORTS or report in GRAPH_ARGUMENTS or report in GRAPH_FACETS:
        check = body["models"]["edited"]
        # With no edit there is nothing to compare; every other check draws its cells.
        if report in {"check_compare", "check_compare_threshold"}:
            assert check["available"] is False and check["reason"], check
        else:
            assert check["available"] is True and check["cells"], report


def test_every_report_answers_on_a_splice():
    session = _session(layer_case(), validation_data=_validation_split())
    widget = _quiet_widget(session)
    try:
        client = _client(widget)
        for report in _report_names():
            inputs = _report_inputs(report)
            response = client.post("/report", json={"report": report, "inputs": inputs})
            _assert_report_answers(report, response)
    finally:
        widget.close()


@pytest.mark.parametrize(
    ("kind", "sentence"), [("cv", NO_CV), ("final_fit", SPLICE_UNAVAILABLE["final_fit"])]
)
def test_run_cv_asks_for_a_result_and_final_fit_is_refused_on_a_splice(kind, sentence):
    widget = _quiet_widget(_session(layer_case()))
    try:
        response = _client(widget).post("/job_start", json={"kind": kind})
        assert response.status_code == 400
        assert response.json()["error"] == sentence
    finally:
        widget.close()
