"""What a user reads about a rule that reaches its term's interactions (``.with_interactions``).

Every surface that names a term's rule says which interactions the rule holds
with the term, and every such interaction says whose rule holds it. The models
here have two terms that each reach, and one interaction both of them hold.
"""

from __future__ import annotations

import html
import pickle
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional.predictor import ShapeConstraintIgnoredWarning
from superglm.features.interaction import (
    CategoricalInteraction,
    NumericCategorical,
    SplineCategorical,
)

C = sg.Constraint.fit


def _frame(n=400, seed=0):
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "a": rng.uniform(0, 10, n),
            "b": rng.uniform(0, 5, n),
            "r": rng.choice(["N", "S", "E"], n, p=[0.5, 0.25, 0.25]),
        }
    )
    slope = np.where(df["r"] == "S", -0.15, 0.10) - 0.03 * df["b"]
    return df, rng, -1 + slope * df["a"] + np.where(df["r"] == "E", 0.5, 0.0)


def _terms(on_a, on_r=None, **spline):
    """A curve ``a``, a curve ``b`` and a factor ``r``, with ``a:b`` and a curve of ``a`` per level."""
    shape = spline or {"k": 8}
    return [
        sg.s("a", kind="ps", constraint=on_a, **shape),
        sg.s("b", kind="ps", k=7),
        sg.cat("r", base="N", constraint=on_r),
        sg.ti("a", "b"),
        sg.interaction(SplineCategorical("a", "r")),
    ]


def _glm(on_a, on_r=None, **spline):
    df, rng, eta = _frame()
    y = rng.poisson(np.exp(eta)).astype(float)
    model = sg.SuperGLM(
        family="poisson",
        selection_penalty=0.0,
        spline_penalty=1.0,
        terms=_terms(on_a, on_r, **spline),
    )
    return model.fit(df, y), df, y


def _path(on_a, on_r=None, **spline):
    df, rng, eta = _frame()
    y = rng.poisson(np.exp(eta)).astype(float)
    model = sg.SuperGLM(family="poisson", terms=_terms(on_a, on_r, **spline))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model.fit_path(df, y, n_lambda=4)
    said = [str(w.message) for w in caught if issubclass(w.category, ShapeConstraintIgnoredWarning)]
    return model, said


def _uncounted(text: str) -> str:
    """Strip binding checkpoint counts from ``text`` so rule-reach wording can be checked independently."""
    return re.sub(r"\d+ of (\d+ checkpoints) bind", r"\1", text)


def _rule_lines(summary) -> list[str]:
    """Return rule lines from ``summary`` (from ``mono=`` onward, unwrapped) with binding counts stripped."""
    rules: list[str] = []
    wrapped = False
    for line in str(summary).splitlines():
        text = line.strip("║")
        if "mono=" in text:
            rules.append(text[text.index("mono=") :].strip())
        elif wrapped and text.startswith(" " * 5) and text.strip():
            rules[-1] += f" {text.strip()}"
        wrapped = "mono=" in text or (wrapped and text.startswith(" " * 5))
    return [_uncounted(rule) for rule in rules]


@pytest.fixture(scope="module")
def two_owners():
    return _glm(C.increasing.with_interactions, C.cap(0.8, 1.25).with_interactions)


@pytest.fixture(scope="module")
def two_owners_path():
    return _path(C.increasing.with_interactions, C.cap(0.8, 1.25).with_interactions)


# Seven rows hold ``a`` increasing on its eight coefficients. ``a:b`` is read at ``b``'s seven
# coefficients and ``a:r`` at the base level and its two others, so the rows are stated on the
# term alone and at 7 x 3 combinations. ``r``'s cap is two rows for each of its two levels,
# stated on the factor alone and along ``a``'s curve at 18 coefficients: those on its five knot
# intervals inside the range, each cut in three, the fewest parts that make 12.
_ON_A = "increasing.with_interactions together with a:b and a:r (qp, 154 checkpoints)"
_ON_R = "cap(0.8, 1.25).with_interactions together with a:r (qp, 76 checkpoints)"
_HELD_AB = "held with a: increasing"
_HELD_AR = "held with a: increasing; held with r: cap(0.8, 1.25)"


@pytest.mark.pins_behaviour
def test_the_summary_says_what_each_rule_reaches_and_whose_rule_holds_each_interaction(two_owners):
    """Pins rule-reach wording across text, HTML and reloaded summaries (ignoring binding checkpoint counts)."""
    model, _, _ = two_owners
    summary = model.summary()
    assert _rule_lines(summary) == [f"mono={text}" for text in (_ON_A, _ON_R, _HELD_AB, _HELD_AR)]
    page = _uncounted(html.unescape(summary._repr_html_()))
    for text in (_ON_A, _ON_R, _HELD_AB, _HELD_AR):
        assert page.count(f"mono={text}<") == 1
    reloaded = pickle.loads(pickle.dumps(model))
    assert _rule_lines(reloaded.summary()) == _rule_lines(summary)


def test_a_reaching_rules_line_stays_inside_the_summarys_box(two_owners, two_owners_path):
    """Naming the interactions makes the line long: it wraps, where the box's border would be pushed out."""
    model, _, _ = two_owners
    path, _ = two_owners_path
    for fitted in (model, path):
        boxed = [line for line in str(fitted.summary()).splitlines() if line[:1] in "╔╠╟║╚"]
        assert len({len(line) for line in boxed}) == 1


def test_the_checkpoints_printed_are_the_rows_the_fit_held(two_owners):
    model, _, _ = two_owners
    rows = {g.feature_name: g.constraints for g in model._groups if g.constraints is not None}
    assert {name: held.n_constraints for name, held in rows.items()} == {"a": 154, "r": 76}
    assert [name for name, _ in rows["a"].linked] == ["a:b", "a:r[E]", "a:r[S]"]


def test_the_summary_dictionary_carries_the_reach(two_owners):
    model, _, _ = two_owners
    assert model.summary().to_dict()["rule_reach"] == {
        "terms": {
            "a": {
                "rules": "increasing.with_interactions",
                "interactions": ["a:b", "a:r"],
                "checkpoints": 154,
                "enforced": True,
            },
            "r": {
                "rules": "cap(0.8, 1.25).with_interactions",
                "interactions": ["a:r"],
                "checkpoints": 76,
                "enforced": True,
            },
        },
        "interactions": {
            "a:b": {"a": "increasing"},
            "a:r": {"a": "increasing", "r": "cap(0.8, 1.25)"},
        },
    }


def test_a_hand_edited_models_summaries_name_no_rule(two_owners):
    """A SuperGLM hand edit is not held to the rules, so the edited model's summaries claim none."""
    from superglm.editor import EditorSession

    model, df, y = two_owners
    session = EditorSession.from_model(model, terms=["a"])
    curve = session.terms["a"].edited_log_effect
    session.set_values("a", np.arange(curve.size), -curve)
    edited = session.to_model()
    saved = pickle.loads(pickle.dumps(edited))
    for summary in (
        edited.summary(),
        edited.metrics(df, y).summary(),
        saved.metrics(df, y).summary(),
    ):
        assert _rule_lines(summary) == []
        assert "held with" not in summary._repr_html_()
        assert "rule_reach" not in summary.to_dict()


def test_the_metrics_coefficient_table_carries_the_reach(two_owners):
    model, df, y = two_owners
    summary = model.metrics(df, y).summary()
    assert _rule_lines(summary) == [f"mono={text}" for text in (_ON_A, _ON_R, _HELD_AB, _HELD_AR)]
    assert summary.to_dict()["rule_reach"] == model.summary().to_dict()["rule_reach"]


def test_term_inference_names_the_reach(two_owners):
    model, _, _ = two_owners
    on_a, on_r = model.term_inference("a"), model.term_inference("r")
    assert (on_a.monotone, on_a.monotone_reaches) == (
        "increasing.with_interactions",
        ("a:b", "a:r"),
    )
    assert (on_r.monotone, on_r.monotone_reaches) == ("cap(0.8, 1.25).with_interactions", ("a:r",))
    assert model.term_inference("b").monotone_reaches == ()
    assert model.term_inference("a:b").monotone == _HELD_AB
    assert model.term_inference("a:r").monotone == _HELD_AR


def test_the_editors_payload_lists_what_a_rule_reaches(two_owners):
    from superglm.editor import EditorSession
    from superglm.editor.payloads import session_payload

    model, _, _ = two_owners
    payload = session_payload(EditorSession.from_model(model, terms=["a", "b", "r"]))
    held = {"fit": True, "kept": False}
    on_ab = {"text": _HELD_AB, **held, "from": ["a"]}
    on_ar = {"text": _HELD_AR, **held, "from": ["a", "r"]}
    assert payload["a"]["rules"] == {
        "text": "increasing.with_interactions",
        **held,
        "reaches": {"a:b": on_ab, "a:r": on_ar},
    }
    assert payload["r"]["rules"] == {
        "text": "cap(0.8, 1.25).with_interactions",
        **held,
        "reaches": {"a:r": on_ar},
    }
    assert payload["b"]["rules"] is None


def test_a_path_fit_marks_the_term_and_its_interactions_as_not_enforced(two_owners_path):
    """A path holds no rule rows, on the term or on what its rules reach, and says so on each."""
    model, said = two_owners_path
    assert said == [
        "fit_path() ignores the fit-time shape rules on 'a' (increasing.with_interactions, "
        "together with a:b and a:r), 'r' (cap(0.8, 1.25).with_interactions, together with a:r) "
        "and fits these terms unconstrained: the path sweeps a selection penalty, which no "
        "constrained solver takes. Refit with fit() or fit_reml() to enforce them"
    ]
    off = "(not enforced: fit_path)"
    assert _rule_lines(model.summary()) == [
        f"mono=increasing.with_interactions together with a:b and a:r {off}",
        f"mono=cap(0.8, 1.25).with_interactions together with a:r {off}",
        f"mono={_HELD_AB} {off}",
        f"mono={_HELD_AR} {off}",
    ]
    assert model.term_inference("a").monotone == f"increasing.with_interactions {off}"
    assert model.term_inference("a").monotone_reaches == ("a:b", "a:r")
    assert model.term_inference("a:b").monotone == f"{_HELD_AB} {off}"
    recorded = model.summary().to_dict()["rule_reach"]["terms"]
    assert {name: (r["checkpoints"], r["enforced"]) for name, r in recorded.items()} == {
        "a": (0, False),
        "r": (0, False),
    }
    # The path's own surface is the rule the lines describe: the prediction along ``a`` falls.
    grid = pd.DataFrame({"a": np.linspace(0, 10, 201), "b": 5.0, "r": "S"})
    assert np.diff(np.log(model.predict(grid))).min() < -1e-4


_KNOTS = {"knots": [2.0, 4.0, 6.0, 8.0], "boundary": (0.0, 10.0)}


def _spread_on_the_stretch(model) -> float:
    """How far the log prediction moves over ``a`` in [4, 6], at the worst of nine settings."""
    worst = 0.0
    for b in (0.0, 2.5, 5.0):
        for level in ("N", "S", "E"):
            grid = pd.DataFrame({"a": np.linspace(4, 6, 41), "b": b, "r": level})
            worst = max(worst, float(np.ptp(np.log(model.predict(grid)))))
    return worst


def test_a_reach_that_is_only_a_flat_stretch_has_no_checkpoints_and_holds_on_a_path_too():
    """A flat stretch is in the bases of the term and of its interactions: no rows, on any fit."""
    rule = C.flat.within(4, 6).with_interactions
    lines = [
        "mono=flat.within(4, 6).with_interactions together with a:b and a:r",
        "mono=held with a: flat.within(4, 6)",
        "mono=held with a: flat.within(4, 6)",
    ]
    model, _, _ = _glm(rule, **_KNOTS)
    path, said = _path(rule, **_KNOTS)
    assert said == []
    for fitted in (model, path):
        assert _rule_lines(fitted.summary()) == lines
        assert fitted.summary().to_dict()["rule_reach"]["terms"]["a"] == {
            "rules": "flat.within(4, 6).with_interactions",
            "interactions": ["a:b", "a:r"],
            "checkpoints": 0,
            "enforced": True,
        }
    assert _spread_on_the_stretch(model) < 1e-9
    assert path.term_inference("a:b").monotone == "held with a: flat.within(4, 6)"
    assert _spread_on_the_stretch(path) < 1e-9


def test_a_path_fit_says_which_part_of_a_mixed_reach_still_holds():
    """On a path the row rule is not enforced and the flat stretch is, in the interactions too."""
    rule = (C.increasing.below(4) & C.flat.within(4, 6)).with_interactions
    written = "increasing.below(4).with_interactions & flat.within(4, 6).with_interactions"
    off = "(not enforced: fit_path; a flat stretch still holds)"
    model, said = _path(rule, **_KNOTS)
    assert said == [
        "fit_path() ignores the fit-time shape rules on 'a' (increasing.below(4)"
        ".with_interactions, together with a:b and a:r) and fits these terms unconstrained: the "
        "path sweeps a selection penalty, which no constrained solver takes; a flat stretch is "
        "part of the basis and still holds. Refit with fit() or fit_reml() to enforce them"
    ]
    held = "held with a: increasing.below(4) & flat.within(4, 6)"
    assert _rule_lines(model.summary()) == [
        f"mono={written} together with a:b and a:r {off}",
        f"mono={held} {off}",
        f"mono={held} {off}",
    ]
    assert _spread_on_the_stretch(model) < 1e-9


def test_a_path_fit_marks_an_interaction_one_owner_holds_by_rows_and_the_other_by_its_basis():
    """The mark stands at the end of both clauses, so it says which of the two still holds."""
    model, _ = _path(
        C.flat.within(4, 6).with_interactions, C.cap(0.8, 1.25).with_interactions, **_KNOTS
    )
    held = "held with a: flat.within(4, 6)"
    both = f"{held}; held with r: cap(0.8, 1.25)"
    off = "(not enforced: fit_path; a flat stretch still holds)"
    assert _rule_lines(model.summary())[-2:] == [f"mono={held}", f"mono={both} {off}"]
    assert model.term_inference("a:b").monotone == held
    assert model.term_inference("a:r").monotone == f"{both} {off}"


_NO_BILINEAR = (
    "held with a: flat.within(4, 6); no bilinear part: the flat stretch of a leaves no line to "
    "form it"
)


def _split_tensor():
    """A flat stretch on ``a`` that reaches a tensor split into a bilinear part and the rest."""
    return [
        sg.s("a", kind="ps", constraint=C.flat.within(4, 6).with_interactions, **_KNOTS),
        sg.s("b", kind="ps", k=6),
        sg.ti("a", "b", decompose=True),
    ]


def test_the_summary_says_why_a_split_tensor_has_no_bilinear_part():
    df, rng, eta = _frame()
    y = rng.poisson(np.exp(eta)).astype(float)
    model = sg.SuperGLM(
        family="poisson", selection_penalty=0.0, spline_penalty=1.0, terms=_split_tensor()
    )
    with pytest.warns(UserWarning, match="has no 'a:b:bilinear' group"):
        model.fit(df, y)
    assert _rule_lines(model.summary())[-1] == f"mono={_NO_BILINEAR}"
    assert model.term_inference("a:b").monotone == _NO_BILINEAR


@pytest.mark.filterwarnings("ignore:.*inside its training range")
def test_a_columns_label_need_not_be_a_string():
    """A column labelled 1 reads as ``1`` wherever a reach is printed."""
    df, rng, eta = _frame()
    df = df.rename(columns={"a": 1})
    y = rng.poisson(np.exp(eta)).astype(float)
    rule = C.flat.within(4, 6).with_interactions
    terms = [
        sg.s(1, kind="ps", constraint=rule, **_KNOTS),
        sg.s("b", kind="ps", k=6),
        sg.ti(1, "b", decompose=True),
    ]
    held = (
        "held with 1: flat.within(4, 6); no bilinear part: the flat stretch of 1 leaves no line "
        "to form it"
    )
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, terms=terms)
    with pytest.warns(UserWarning, match="the flat stretch of 1 is held in this interaction"):
        model.fit(df, y)
    said = "mono=flat.within(4, 6).with_interactions together with 1:b"
    for summary in (model.summary(), model.metrics(df, y).summary()):
        assert _rule_lines(summary) == [said, f"mono={held}"]
    assert model.term_inference("1:b").monotone == held


def test_an_ordered_term_and_interactions_shown_as_level_rows_read_the_same_way():
    """An ordered term's line, and one line for a table of cells and for a slope per level."""
    rng = np.random.default_rng(3)
    n, bands = 800, [f"B{i}" for i in range(6)]
    df = pd.DataFrame(
        {
            "band": rng.choice(bands, n),
            "r": rng.choice(["N", "S", "E"], n, p=[0.5, 0.25, 0.25]),
            "q": rng.choice(["u", "v"], n),
            "x": rng.uniform(1, 2, n),
        }
    )
    position = df["band"].map(bands.index).to_numpy()
    eta = -1 + np.where(df["r"] == "S", -0.1, 0.08) * position + 0.3 * (df["r"] == "E")
    y = rng.poisson(np.exp(eta)).astype(float)
    curve = sg.Spline(kind="ps", k=5, constraint=C.increasing.with_interactions)
    ordered = sg.OrderedCategorical(
        values={band: float(i) for i, band in enumerate(bands)}, base="B0", basis=curve
    )
    terms = [
        sg.term("band", ordered),
        sg.cat("r", base="N", constraint=C.cap(0.8, 1.25).with_interactions),
        sg.cat("q"),
        sg.term("x", sg.Numeric()),
        sg.interaction(SplineCategorical("band", "r")),
        sg.interaction(CategoricalInteraction("r", "q")),
        sg.interaction(NumericCategorical("x", "r")),
    ]
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, spline_penalty=1.0, terms=terms)
    model.fit(df, y)
    assert _rule_lines(model.summary()) == [
        "mono=increasing.with_interactions together with band:r (qp, 12 checkpoints)",
        "mono=cap(0.8, 1.25).with_interactions together with band:r, r:q and x:r "
        "(qp, 100 checkpoints)",
        "mono=held with band: increasing; held with r: cap(0.8, 1.25)",
        "mono=held with r: cap(0.8, 1.25)",
        "mono=held with r: cap(0.8, 1.25)",
    ]
    assert model.term_inference("band").monotone_reaches == ("band:r",)
    assert model.term_inference("r:q").monotone == "held with r: cap(0.8, 1.25)"
    assert model.term_inference("x:r").monotone == "held with r: cap(0.8, 1.25)"


def test_a_reaching_rule_with_no_interaction_reads_as_the_rule_written():
    df, rng, eta = _frame()
    y = rng.poisson(np.exp(eta)).astype(float)
    terms = [sg.s("a", kind="ps", k=8, constraint=C.increasing.with_interactions), sg.cat("r")]
    model = sg.SuperGLM(family="poisson", selection_penalty=0.0, spline_penalty=1.0, terms=terms)
    model.fit(df, y)
    assert _rule_lines(model.summary()) == ["mono=increasing.with_interactions (qp, 7 checkpoints)"]
    assert "rule_reach" not in model.summary().to_dict()
    assert model.term_inference("a").monotone_reaches == ()


@pytest.mark.pins_behaviour
def test_rules_that_do_not_reach_read_as_they_did():
    """Pins every line of a model without the word: the rule, its engine and its checkpoints, nothing on an interaction."""
    model, _, _ = _glm(C.increasing, C.cap(0.8, 1.25))
    summary = model.summary()
    held = ["mono=increasing (qp, 7 checkpoints)", "mono=cap(0.8, 1.25) (qp, 4 checkpoints)"]
    assert _rule_lines(summary) == held
    assert sorted(summary.to_dict()) == [
        "deviance",
        "fit",
        "information_criteria",
        "level_universes",
        "standard_errors",
    ]
    assert model.term_inference("a").monotone == "increasing"
    assert getattr(model.term_inference("a:b"), "monotone", None) is None


# ── SuperLSS: the same, for each parameter ────────────────────────


def _lss_data(n=400):
    """A gamma response whose mean and coefficient of variation both fall with ``a`` at level S."""
    df, rng, _ = _frame(n)
    a = df["a"].to_numpy()
    at_s = (df["r"] == "S").to_numpy()
    mean = np.exp(0.5 + np.where(at_s, -0.04, 0.08) * a + np.where(df["r"] == "E", 0.4, 0.0))
    cv = np.exp(-1.0 + np.where(at_s, -0.12, 0.08) * (a - 5.0))
    return df, rng.gamma(1.0 / cv**2, mean * cv**2)


def _notes(model) -> dict[tuple[str, str], str]:
    table = model.summary()
    return {(row.parameter, row.term): row.note for row in table.itertuples()}


def _rule_findings(model) -> list[str]:
    return [f.headline for f in model.diagnose().findings if f.code == "shape.rule"]


@pytest.fixture(scope="module")
def two_parameters():
    """Two reaching terms on the mean, and one of the same name on the scale."""
    df, y = _lss_data()
    family = sg.GammaLS()
    mean = family.mean(*_terms(C.increasing.with_interactions, C.cap(0.8, 1.25).with_interactions))
    scale = family.scale(
        sg.s("a", kind="ps", k=7, constraint=C.increasing.with_interactions),
        sg.cat("r", base="N"),
        sg.interaction(SplineCategorical("a", "r")),
    )
    return sg.SuperLSS(family, mean, scale).fit_reml(df, y), df


def test_the_superlss_summary_states_the_reach_on_each_parameters_rows(two_parameters):
    """The note names the parameter's own interactions, and counts the rows the refit held."""
    model, _ = two_parameters
    notes = _notes(model)
    assert notes["mean", "a"] == (
        "increasing.with_interactions together with a:b and a:r (154 checkpoints)"
    )
    assert "cap(0.8, 1.25).with_interactions together with a:r (76 checkpoints)" in (
        notes["mean", "r"].split("; ")
    )
    assert notes["mean", "a:b"] == _HELD_AB
    assert notes["mean", "a:r[E]"] == notes["mean", "a:r[S]"] == _HELD_AR
    assert notes["scale", "a"] == "increasing.with_interactions together with a:r (18 checkpoints)"
    assert notes["scale", "a:r[E]"] == notes["scale", "a:r[S]"] == _HELD_AB
    assert notes["mean", "b"] == notes["scale", "r"] == notes["scale", "(intercept)"] == ""
    counted = {t.term: t.n_rows for t in model._model.fit_state.shape_fit.terms}
    assert counted == {"mean:a": 154, "mean:r": 76, "scale:a": 18}


def test_a_superlss_reach_that_is_only_a_flat_stretch_is_stated():
    """No rows, so no refit and no record: the summary and Diagnose still say what is held."""
    df, y = _lss_data()
    family = sg.GammaLS()
    rule = C.flat.within(4, 6).with_interactions
    mean = family.mean(
        sg.s("a", kind="ps", constraint=rule, **_KNOTS), sg.s("b", kind="ps", k=6), sg.ti("a", "b")
    )
    model = sg.SuperLSS(family, mean, family.scale()).fit(df, y, lambdas=1.0)
    assert model._model.fit_state.shape_fit is None
    notes = _notes(model)
    assert notes["mean", "a"] == "flat.within(4, 6).with_interactions together with a:b"
    assert notes["mean", "a:b"] == "held with a: flat.within(4, 6)"
    assert _rule_findings(model) == [
        "The rule 'flat.within(4, 6).with_interactions' on mean:a is part of the term's basis "
        "and of its interactions': the curve together with a:b is flat there at every value of "
        "the other inputs."
    ]
    spread = max(
        float(np.ptp(np.log(model.predict_parameters(grid)["mean"])))
        for grid in (
            pd.DataFrame({"a": np.linspace(4, 6, 41), "b": b, "r": "N"}) for b in (0.0, 2.5, 5.0)
        )
    )
    assert spread < 1e-9


def test_diagnose_calls_a_curve_flat_only_where_a_flat_stretch_makes_it_so():
    """A rule can have no rows without being flat: a natural spline with no interior knots is a line.

    A line is convex whatever its slope, so the rule needs no rows and no
    refit records it, and the curve still rises. A flat stretch on another
    term is the only one named.
    """
    df, y = _lss_data()
    family = sg.GammaLS()
    mean = family.mean(
        sg.s("a", kind="cr", n_knots=0, constraint=C.convex.with_interactions),
        sg.s("b", kind="ps", k=6, constraint=C.flat.above(2).with_interactions),
        sg.cat("r", base="N"),
        sg.interaction(SplineCategorical("a", "r")),
        sg.interaction(SplineCategorical("b", "r")),
    )
    lambdas = {f"mean:{x}{level}#wiggle": 1.0 for x in "ab" for level in ("", ":r[E]", ":r[S]")}
    model = sg.SuperLSS(family, mean, family.scale()).fit(df, y, lambdas=lambdas)
    assert model._model.fit_state.shape_fit is None
    ends = model.predict_parameters(pd.DataFrame({"a": [0.0, 10.0], "b": 1.0, "r": "N"}))["mean"]
    assert ends[1] > 1.5 * ends[0]
    assert _rule_findings(model) == [
        "The rule 'flat.above(2).with_interactions' on mean:b is part of the term's basis and of "
        "its interactions': the curve together with b:r is flat there at every value of the "
        "other inputs."
    ]


def test_the_superlss_summary_says_why_a_split_tensor_has_no_bilinear_part():
    df, y = _lss_data()
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(*_split_tensor()), family.scale())
    with pytest.warns(UserWarning, match="has no 'a:b:bilinear' group"):
        model.fit(df, y, lambdas=1.0)
    assert _notes(model)["mean", "a:b:wiggly"] == _NO_BILINEAR


def test_a_dropped_cap_is_named_on_no_surface_though_its_declaration_still_reaches():
    """What a rule reaches is read from the terms the fit was compiled from, never the declaration.

    On a link that adds, SuperLSS drops a cap from the term and from its
    interactions; the term's other rules still reach them.
    """
    from superglm.features.constraint import rules_of

    df, rng, _ = _frame(400)
    y = 2.0 + np.where(df["r"] == "S", -0.2, 0.15) * df["a"] + rng.normal(0, 0.5, len(df))
    family = sg.GaussianLS()
    cap = C.cap(0.8, 1.25)
    location = family.location(
        sg.s("a", kind="ps", k=8, constraint=(C.increasing & cap).with_interactions),
        sg.cat("r", base="N", constraint=cap.with_interactions),
        sg.interaction(SplineCategorical("a", "r")),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ShapeConstraintIgnoredWarning)
        model = sg.SuperLSS(family, location, family.scale()).fit(df, y, lambdas=1.0)
    declared = model._model.fit_state.predictor_templates[0].features
    assert rules_of(declared["a"]).describe().endswith("cap(0.8, 1.25).with_interactions")
    assert rules_of(declared["r"]).reaches_interactions
    notes = _notes(model)
    assert notes["location", "a"] == (
        "increasing.with_interactions together with a:r (21 checkpoints)"
    )
    assert notes["location", "r"] == ""
    assert notes["location", "a:r[E]"] == notes["location", "a:r[S]"] == _HELD_AB
    assert "cap" not in " ".join(notes.values())
    (only,) = _rule_findings(model)
    assert only.startswith("The rule 'increasing.with_interactions' on location:a ")


def test_a_refit_that_could_not_apply_the_rules_says_so_on_both_rows(monkeypatch):
    """Told apart from a fit that met the rules already: that one holds them and counts its rows."""
    from superglm.distributional.solver import shape

    def fitted(slope_at_s):
        df, rng, _ = _frame(1000)
        a = df["a"].to_numpy()
        cv = np.exp(-1.0 + np.where(df["r"] == "S", slope_at_s, 0.25) * (a - 5.0))
        y = rng.gamma(1.0 / cv**2, np.exp(0.5 + 0.05 * a) * cv**2)
        family = sg.GammaLS()
        scale = family.scale(
            sg.s("a", kind="ps", k=7, constraint=C.increasing.with_interactions),
            sg.cat("r", base="N"),
            sg.interaction(SplineCategorical("a", "r")),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return sg.SuperLSS(family, family.mean(), scale).fit_reml(df, y)

    met = fitted(0.25)
    assert not met._model.fit_state.shape_fit.unruled
    notes = _notes(met)
    assert notes["scale", "a"] == "increasing.with_interactions together with a:r (18 checkpoints)"
    assert notes["scale", "a:r[S]"] == _HELD_AB

    monkeypatch.setattr(shape, "_MAX_PROJECTIONS", 0)
    unmet = fitted(-0.12)
    assert unmet._model.fit_state.shape_fit.unruled
    notes = _notes(unmet)
    assert notes["scale", "a"].split("; ")[0] == (
        "increasing.with_interactions together with a:r (could not be applied)"
    )
    assert notes["scale", "a:r[S]"].split("; ")[0] == f"{_HELD_AB} (could not be applied)"
