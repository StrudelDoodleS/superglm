"""What a user reads of a change point: its sentences, the summary, the tables, the plots, a file."""

from __future__ import annotations

import json
import pickle
import re
import subprocess
import sys
import textwrap
from dataclasses import replace
from types import SimpleNamespace

import joblib
import numpy as np
import pytest

import superglm as sg
from superglm.distributional.predictor import ShapeConstraintIgnoredWarning
from superglm.editor import EditorSession
from superglm.editor.lss.rules import rule_payload
from superglm.features._change_point_rows import nesting
from superglm.features._change_point_text import figures_apart, wording
from superglm.features.change_point import BetterEnd, HeldLevel, Wording
from superglm.model import change_point_ops
from tests._change_point_fixtures import knee_book, turn_book

C = sg.Constraint.fit
LAST = "Standard errors take the position as given and do not account for the search."


def turn(p):
    return C.decreasing.below(p) & C.increasing.above(p)


def knee(p):
    return C.increasing.below(p) & C.flat.above(p)


# The sentences, each case of them, from a report made for it.


def report(candidates, position, near, **changes):
    n = len(candidates)
    made = {
        "point": sg.change_point(),
        "terms": ("DrivAge",),
        "rules": "decreasing.below(40.16) & increasing.above(40.16)",
        "candidates": tuple(candidates),
        "state": ("converged",) * n,
        "criterion": (1.0,) * n,
        "deviance": (100.0,) * n,
        "dispersion": 1.0,
        "scaled": True,
        "left_out": (),
        "combinations": n,
        "position": position,
        "chosen_by": "best_fit",
        "about_as_well": tuple(near),
        "located": len(near) < n,
        "figures": 4,
        "places": tuple(map(float, range(n))),
    }
    return sg.FoundChangePoint(**(made | changes))


KNOTS = np.linspace(23.55, 84.46, 12).tolist()
YEARS = [float(year) for year in range(1, 12)]
TENS = [float(x) for x in range(60, 150, 10)]
OTHER = {"others": {sg.change_point(): 7.0}}
LEVEL = Wording(None, "level", "allowed to keep rising", "above 10")
RISING = Wording(None, "rising", "with no rule there", "below 70")


def a_turn(at=3, near=(3, 4, 5), **changes):
    return report(KNOTS, KNOTS[at], [KNOTS[i] for i in near], **changes)


def a_knee(position=7.0, first=None, **changes):
    near = [year for year in YEARS if year >= (position if first is None else first)]
    made = {"terms": ("VehAge",), "chosen_by": "longest_stretch", "cost": 2.25, "wording": LEVEL}
    return report(YEARS, position, near, **(made | changes))


def one_sided(position=120.0, **changes):
    near = [x for x in TENS if x <= position]
    made = {"terms": ("BonusMalus",), "chosen_by": "longest_stretch", "cost": 1.9}
    return report(TENS, position, near, **(made | {"wording": RISING} | changes))


TURN = "Change point on DrivAge: 40.16, the position that fits best of the 12 searched, from 23.55 to 84.46. "
KNEE = (
    "Change point on VehAge: 7, of the 11 positions searched, from 1 to 11. 7 gives the longest level "
    "stretch within 3.84 of the best. "
)
RISE = (
    "Change point on BonusMalus: 120, of the 9 positions searched, from 60 to 140. 120 gives the longest "
    "rising stretch within 3.84 of the best. "
)
COSTS = "The level stretch costs 2.25, against the same curve allowed to keep rising. "
RISE_COSTS = "The rising stretch costs 1.9, against the same curve with no rule there. "
NEAR = "Positions that fit about as well (within 3.84): 40.16, 45.7, 51.24."
KNEE_NEAR = "Positions that fit about as well (within 3.84): 7, 8, 9, 10, 11."
RISE_NEAR = "Positions that fit about as well (within 3.84): 60, 70, 80, 90, 100, 110, 120."
BESIDE = "Positions that fit about as well (within 3.84), with the other change points at the positions found: "
NOTHING = "The curve has this shape without the rules, so they change nothing. "
POINT = sg.change_point()
BOTH_LEFT_OUT = (
    ({POINT: 1.5, sg.change_point(): 9.0}, "flat.above(1.5) holds it all flat; remove the term"),
    ({POINT: 7.0, sg.change_point(): 9.0}, "two flats overlap"),
)

CASES = {
    "a turn": (a_turn(), TURN + NEAR),
    "a turn not located": (
        a_turn(near=range(12)),
        "Change point on DrivAge: the data do not locate it. All 12 positions searched, from 23.55 to "
        "84.46, fit within 3.84 of the best. 40.16 is the position that fits best.",
    ),
    "a turn not located, beside another": (
        a_turn(near=range(12), **OTHER),
        "Change point on DrivAge: the data do not locate it. All 12 positions searched, from 23.55 to "
        "84.46, fit within 3.84 of the best, with the other change points at the positions found. 40.16 "
        "is the position that fits best.",
    ),
    "a turn at an end": (
        a_turn(0, (0, 1), at_end="lowest", range_end=True, throughout="rises"),
        "Change point on DrivAge: 23.55, the position that fits best of the 12 searched, from 23.55 to "
        "84.46. The data put the change point at the end of the range (23.55), so the curve rises "
        "throughout. Positions that fit about as well (within 3.84): 23.55, 29.09.",
    ),
    "a turn at an end, not located": (
        a_turn(11, range(12), at_end="highest", range_end=True, throughout="falls"),
        "Change point on DrivAge: the data do not locate it. All 12 positions searched, from 23.55 to "
        "84.46, fit within 3.84 of the best. 84.46 is the position that fits best. That is the end of "
        "the range, so the curve falls throughout.",
    ),
    "a change point at an end that leaves a rule on part of the range": (
        a_turn(0, (0,), at_end="lowest", range_end=True),
        "Change point on DrivAge: 23.55, the position that fits best of the 12 searched, from 23.55 to "
        "84.46. The data put the change point at the end of the range (23.55). Positions that fit about "
        "as well (within 3.84): 23.55.",
    ),
    "a turn kept from the end by within=": (
        a_turn(
            0, (0,), at_end="lowest", outside=((18.0,), ()), better_end=BetterEnd(18.0, 128.4, "rises")
        ),
        "Change point on DrivAge: 23.55, the position that fits best of the 12 searched, from 23.55 to "
        "84.46. It is the lowest position searched; widen within= to search further. The end of the range "
        "(18), which within= leaves out, fits better by 128 with a curve that rises throughout. Positions "
        "that fit about as well (within 3.84): 23.55.",
    ),
    "a turn at the end of within=": (
        a_turn(11, (10, 11), at_end="highest", outside=((), (90.0,))),
        "Change point on DrivAge: 84.46, the position that fits best of the 12 searched, from 23.55 to "
        "84.46. It is the highest position searched; widen within= to search further. Positions that "
        "fit about as well (within 3.84): 78.92, 84.46.",
    ),
    "a turn at the other end of within=": (
        a_turn(0, (0,), at_end="lowest", outside=((), (90.0,))),
        "Change point on DrivAge: 23.55, the position that fits best of the 12 searched, from 23.55 to "
        "84.46. It is the lowest position searched. Positions that fit about as well (within 3.84): "
        "23.55.",
    ),
    "a turn whose rules change nothing": (
        a_turn(changes_nothing=True),
        TURN + NOTHING + NEAR,
    ),
    "a tie": (
        a_turn(tied=tuple(KNOTS[3:6])),
        TURN + "40.16, 45.7 and 51.24 fit equally well, to the fit's tolerance; the lowest is used. " + NEAR,
    ),
    "a turn beside another": (a_turn(near=(3, 4), **OTHER), TURN + BESIDE + "40.16, 45.7."),
    "fits that failed or stopped short": (
        a_turn(
            near=(3, 4),
            state=("converged",) * 8 + ("not_converged",) + ("converged",) + ("failed",) * 2,
        ),
        TURN + "Positions that fit about as well (within 3.84): 40.16, 45.7. No fit could be obtained at "
        "78.92 and 84.46. The fit at 67.85 did not converge and counts at the value it reached.",
    ),
    "several fits that stopped short": (
        a_turn(state=("not_converged",) * 2 + ("converged",) * 10),
        TURN + NEAR + " The fits at 23.55 and 29.09 did not converge and count at the values they reached.",
    ),
    "a knee": (a_knee(), KNEE + COSTS + KNEE_NEAR),
    "a knee not located": (
        a_knee(1.0, cost=5e-15, at_end="lowest"),
        "Change point on VehAge: the data do not locate it. All 11 positions searched, from 1 to 11, fit "
        "within 3.84 of the best. 1 gives the longest level stretch within 3.84 of the best. It is the "
        "lowest position searched. The level stretch costs nothing, against the same curve allowed to keep "
        "rising.",
    ),
    "a knee no level stretch fits": (
        a_knee(11.0, cost=53.37, no_stretch=True, at_end="highest", range_end=True),
        "Change point on VehAge: 11, of the 11 positions searched, from 1 to 11. No level stretch is used: "
        "the shortest on offer, above 10, costs 53.4, more than the 3.84 allowed. Positions that fit about "
        "as well (within 3.84): 11.",
    ),
    "a knee with no level stretch fitted": (
        a_knee(11.0, cost=None, no_stretch=True, at_end="highest", range_end=True),
        "Change point on VehAge: 11, of the 11 positions searched, from 1 to 11. No level stretch is used. "
        "Positions that fit about as well (within 3.84): 11.",
    ),
    "a knee a better fit beside it leaves no stretch": (
        a_knee(11.0, cost=3.0, no_stretch=True, at_end="highest", range_end=True, **OTHER),
        "Change point on VehAge: 11, of the 11 positions searched, from 1 to 11. No level stretch is used: "
        "the shortest on offer, above 10, costs 3. " + BESIDE + "11.",
    ),
    "a knee kept from the end by within=": (
        a_knee(wording=LEVEL._replace(requirement="become level")),
        KNEE.replace("7 gives", "Among fits required to become level, 7 gives") + COSTS + KNEE_NEAR,
    ),
    "a knee whose rules change nothing": (
        a_knee(cost=0.0, changes_nothing=True),
        KNEE + NOTHING + COSTS.replace("2.25", "nothing") + KNEE_NEAR,
    ),
    "a knee beside another": (a_knee(**OTHER), KNEE + COSTS + BESIDE + "7, 8, 9, 10, 11."),
    "a knee of no known cost": (
        a_knee(cost=None),
        KNEE + "What the level stretch costs is not known: the same curve allowed to keep rising could not "
        "be fitted. " + KNEE_NEAR,
    ),
    "a dear knee": (a_knee(cost=12345.6), KNEE + COSTS.replace("2.25", "12300") + KNEE_NEAR),
    "a one-sided rule": (one_sided(), RISE + RISE_COSTS + RISE_NEAR),
    "a one-sided rule beside another": (
        one_sided(**OTHER),
        RISE + RISE_COSTS + BESIDE + "60, 70, 80, 90, 100, 110, 120.",
    ),
    "a level": (
        report(
            list("BCDE"), "C", "CD", terms=("band",), figures=None,
            held_level=HeldLevel(0.0, 2.0, "flat.below('C')", "the levels 'A' to 'D'", "it spans more"),
        ),
        "Change point on band: 'C', the position that fits best of the 4 searched, from 'B' to 'E'. "
        "Positions that fit about as well (within 3.84): 'C', 'D'. The curve is held level on the levels "
        "'A' to 'D', more than flat.below('C') says: it spans more.",
    ),
    "a wider level stretch": (
        a_turn(held_level=HeldLevel(18.0012, 34.6212, "flat.within(23.55, 34.62)", "", "the ends")),
        TURN + NEAR + " The curve is held level from 18 to 34.62, more than flat.within(23.55, 34.62) "
        "says: the ends.",
    ),
    "a position that could not be placed, and a combination": (
        a_knee(point=POINT, left_out=BOTH_LEFT_OUT, unplaced=((1.5, BOTH_LEFT_OUT[0][1]),)),
        KNEE + COSTS + KNEE_NEAR + " 1.5 could not be placed and was not searched: flat.above(1.5) holds "
        "it all flat. 1 combination of positions could not be placed and was not searched.",
    ),
    "positions that could not be placed": (
        a_turn(unplaced=((18.5, "the rules overlap on [18.5, 30]; move one"), (21.0, "the rules"))),
        TURN + NEAR + " 18.5 and 21 could not be placed and were not searched; at 18.5, the rules "
        "overlap on [18.5, 30].",
    ),
    "combinations that could not be placed": (
        a_knee(point=POINT, left_out=BOTH_LEFT_OUT),
        KNEE + COSTS + KNEE_NEAR + " 2 combinations of positions could not be placed and were not searched.",
    ),
    "no dispersion": (
        a_turn(scaled=False),
        TURN + NEAR + " The fit without these rules has no dispersion, so fits are compared unscaled.",
    ),
    "edited since": (
        a_turn(edited_after_fit=True),
        TURN + NEAR + " The search ran before the changes made after the fit.",
    ),
    "one position beside another": (
        report([40.16], 40.16, [40.16], located=True, **OTHER),
        "Change point on DrivAge: 40.16, the one position that can be placed with the other change points "
        "at the positions found. " + BESIDE + "40.16.",
    ),
    "two positions, neither located": (
        report([30.0, 40.0], 30.0, [30.0, 40.0]),
        "Change point on DrivAge: the data do not locate it. Both positions searched, from 30 to 40, fit "
        "within 3.84 of the best. 30 is the position that fits best.",
    ),
    "two terms": (
        a_turn(terms=("mean:DrivAge", "scale:DrivAge")),
        (TURN + NEAR).replace("on DrivAge", "on mean:DrivAge and scale:DrivAge"),
    ),
}  # fmt: skip
NONE_FITTED = {"position": None, "near": (), "located": None, "state": ("failed",) * 12}


@pytest.mark.parametrize("case", CASES)
def test_every_sentence(case):
    made, paragraph = CASES[case]
    assert " ".join(made.sentences) == f"{paragraph} {LAST}"


def test_a_search_that_did_not_fit_every_combination_says_so():
    """Verify that a partial change-point search reports how many of the total combinations were fitted."""
    said = "412 of the 2,184 combinations of positions were fitted"
    made = report(KNOTS, KNOTS[4], KNOTS[3:5], combinations=412, possible=2_184)
    none = report(KNOTS, **NONE_FITTED, combinations=412, possible=2_184)
    assert said in " ".join(made.sentences) and said in " ".join(none.sentences)
    assert (made.to_dict()["combinations"], made.to_dict()["possible"]) == (412, 2_184)
    every = report(KNOTS, KNOTS[4], KNOTS[3:5], combinations=144, possible=144)
    assert "combinations" not in " ".join(every.sentences)


@pytest.mark.parametrize(
    "combinations, tried",
    [(12, "12 searched, from 23.55 to 84.46"), (144, "144 combinations of positions searched")],
)
def test_the_sentences_when_no_position_could_be_fitted(combinations, tried):
    rules = "decreasing.below(change_point()) & increasing.above(change_point())"
    made = report(KNOTS, **NONE_FITTED, combinations=combinations, rules=rules)
    assert " ".join(made.sentences) == (
        "Change point on DrivAge: no position could be fitted. No fit could be obtained at any of the "
        f"{tried}, so this fit leaves out {rules}."
    )


@pytest.mark.parametrize(
    "rules, words",
    [
        (knee, ("become level", "level", "allowed to keep rising")),
        (lambda p: C.decreasing.above(p) & C.flat.below(p), ("start level", "level", "allowed to fall there")),
        (lambda p: C.increasing & C.flat.above(p), ("become level", "level", "allowed to keep rising")),
        (
            lambda p: C.concave & C.increasing.below(p) & C.flat.above(p),
            ("become level", "level", "allowed to keep rising and stay concave"),
        ),
        # 20 to the end holds the stretch from 40; 60 to the end does not
        (lambda p: C.increasing.above(20) & C.flat.above(p), ("become level", "level", "allowed to keep rising")),
        (lambda p: C.increasing.above(60) & C.flat.above(p), ("become level", "level", "with no rule there")),
        (lambda p: C.decreasing.within(p, 60) & C.flat.above(p), ("become level", "level", "with no rule there")),
        (lambda p: C.increasing.below(p), ("rise up to a point", "rising", "with no rule there")),
        (lambda p: C.decreasing.above(p), ("fall from a point on", "falling", "with no rule there")),
        (
            lambda p: C.increasing.below(p) & C.concave.below(p),
            ("rise and be concave up to a point", "rising and concave", "with no rule there"),
        ),
        (
            lambda p: C.increasing.above(p) & C.convex.within(p, 60),
            ("rise from a point on and be convex between two points", "rising and convex", "with no rule there"),
        ),
        (
            lambda p: C.convex.below(p) & C.increasing.below(p) & C.convex.above(p) & C.concave.above(60),
            ("be convex and rise up to a point", "convex and rising", "allowed to be convex there"),
        ),
    ],
)  # fmt: skip
def test_the_words_for_the_stronger_rule(rules, words):
    point = sg.change_point()
    declared = rules(point)
    if isinstance(declared, sg.ConstraintSpec):
        declared = declared & sg.ConstraintRules()
    term = SimpleNamespace(constraint_rules=declared)
    side = nesting([declared], point)
    made = wording(term, point, side, {point: 40.0})
    assert tuple(made)[:3] == words
    assert made.shortest == {"stronger_above": "above 40", "stronger_below": "below 40"}[side]


def test_the_words_at_each_end_of_a_level_middle():
    a, b = sg.change_point(), sg.change_point()
    rules = C.decreasing.below(a) & C.flat.within(a, b) & C.increasing.above(b)
    term, at = SimpleNamespace(constraint_rules=rules), {a: 30.0, b: 50.0}
    level, stretch = ("be level between two points", "level"), "from 30 to 50"
    assert wording(term, a, "stronger_above", at) == (*level, "allowed to keep falling", stretch)
    assert wording(term, b, "stronger_below", at) == (*level, "allowed to rise there", stretch)
    typed = SimpleNamespace(constraint_rules=C.decreasing.below(a) & C.flat.within(a, 60))
    assert wording(typed, a, "stronger_above", at).shortest == "from 30 to 60"


BANNED = re.compile(
    r"\b(confidence|interval|significant|95%|price|charge|test|reject|contradict|then|pair|valley"
    r"|peak|step|break|breakpoint|threshold|knot|plateau)",
    re.IGNORECASE,
)


def test_no_sentence_uses_a_word_that_was_ruled_out():
    assert BANNED.search("the 95% interval") and BANNED.search("a tested position")
    for made, _ in CASES.values():
        assert not BANNED.search(" ".join(made.sentences))


def test_positions_that_round_alike_are_printed_apart():
    assert figures_apart([40.16, 45.7, 51.24]) == 4
    assert figures_apart([40.1612, 40.1614]) == 6
    assert figures_apart([1.0, np.nextafter(1.0, 2.0)]) == 17
    made = report([40.1612, 40.1614], 40.1614, [40.1614], figures=6)
    assert "Change point on DrivAge: 40.1614, the position" in made.sentences[0]


# A fit's summary, tables and term inference.


def model(rules, z=None, *, kind="ps", n_knots=12, family="poisson", **kwargs):
    return sg.SuperGLM(
        family=family,
        selection_penalty=0.0,
        spline_penalty=5.0,
        features={
            "x": sg.Spline(kind=kind, n_knots=n_knots, constraint=rules),
            "z": sg.Spline(kind="ps", n_knots=8) if z is None else z,
        },
        **kwargs,
    )


def flat(text):
    return " ".join(str(text).split())


@pytest.mark.parametrize("method", ["fit", "fit_reml"])
def test_the_summary_says_where_the_change_point_landed(method):
    X, y, exposure = turn_book()
    point = sg.change_point()
    fitted = model(turn(point) & C.cap(0.2, 5))
    getattr(fitted, method)(X, y, offset=np.log(exposure))
    paragraph = " ".join(fitted.change_point(point).sentences)
    at = {"fit": "40.16", "fit_reml": "45.7"}[method]
    if method == "fit":
        searched = TURN.replace(
            "the 12 searched, from 23.55 to 84.46", "the 14 searched, from 18.01 to 90"
        )
        assert paragraph == f"{searched + NEAR} {LAST}".replace("DrivAge", "x")
    rules = f"decreasing.below({at}) & increasing.above({at}) & cap(0.2, 5)"
    for summary in (fitted.summary(), fitted.metrics(X, y, offset=np.log(exposure)).summary()):
        text, page = flat(summary), flat(summary._repr_html_())
        assert f"mono={rules} (qp, " in text and rules.replace("&", "&amp;") in page
        assert "change_point()" not in text and "change_point()" not in page
        assert text.count(paragraph) == page.count(paragraph) == 1
        assert paragraph not in str(summary)  # it is wrapped
        (found,) = summary.to_dict()["change_points"]
        assert found["sentences"] == list(fitted.change_point(point).sentences)
    inference = fitted.term_inference("x")
    assert inference.monotone == rules
    assert inference.change_points == fitted.change_points
    assert fitted.term_inference("z").change_points == ()


@pytest.mark.pins_behaviour
def test_a_model_without_a_change_point_reports_none():
    """A typed turn's summary, dictionary and plot data gain nothing."""
    X, y, exposure = turn_book(n=600)
    fitted = model(turn(45.0)).fit(X, y, offset=np.log(exposure))
    summary = fitted.summary()
    assert "change_points" not in summary.to_dict() and "hange point" not in str(summary)
    assert "change_points" not in fitted.plot_data("x")["terms"][0]


@pytest.mark.parametrize(
    "truth, within, said",
    [
        ("corner", None, r"to 12\. 8 gives the longest level stretch within 3\.84 of the best\."),
        ("rise", None, r"No level stretch is used: the shortest on offer, above 11, costs [\d.]+, more"),
        (
            "rise",
            (3, 8),
            r"Among fits required to become level, 7\.\d+ gives the longest level stretch within 3\.84 of "
            r"the best\. It is the highest position searched; widen within= to search further\. The level "
            r"stretch costs [\d.]+, against the same curve allowed to keep rising\.",
        ),
    ],
)  # fmt: skip
def test_a_knee_is_read_by_its_level_stretch_and_what_it_costs(truth, within, said):
    X, y, exposure = knee_book(truth=truth)
    point = sg.change_point(within=within)
    rules = C.increasing & C.flat.above(point)
    fitted = model(rules, sg.Numeric(), n_knots=11).fit(X, y, offset=np.log(exposure))
    assert re.search(said, flat(fitted.summary()))
    assert not BANNED.search(" ".join(fitted.change_point(point).sentences))


def test_the_end_of_within_is_not_the_end_of_the_input():
    X, y, exposure = turn_book(truth="rise")
    free, held = sg.change_point(), sg.change_point(within=(60, 80))
    widest, narrow = (
        model(turn(p)).fit(X, y, offset=np.log(exposure)).change_point(p) for p in (free, held)
    )
    assert widest.outside == ((), ()) and widest.position == widest.candidates[0] == X["x"].min()
    assert (
        "The data put the change point at the end of the range (18.01), so the curve rises throughout."
    ) in widest.sentences
    assert narrow.outside == (widest.candidates[:8], widest.candidates[-2:])
    assert narrow.position == narrow.candidates[0] == widest.candidates[8]
    assert not narrow.range_end
    assert (
        "It is the lowest position searched; widen within= to search further." in narrow.sentences
    )
    end = narrow.better_end
    assert end.position == widest.position and end.by > 3.84
    assert (
        f"The end of the range (18.01), which within= leaves out, fits better by {end.by:.3g} "
        "with a curve that rises throughout."
    ) in narrow.sentences
    assert widest.better_end is None
    nearer = sg.change_point(within=(40, 80))  # where the end is better by less than 3.84
    fitted = model(turn(nearer)).fit(X, y, offset=np.log(exposure))
    assert fitted.change_point(nearer).better_end is None


def test_two_change_points_in_one_term_are_read_apart():
    X, y, exposure = turn_book(n=1500)
    a, b = sg.change_point(), sg.change_point()
    rules = C.decreasing.below(a) & C.flat.within(a, b) & C.increasing.above(b)
    fitted = model(rules, kind="cr", n_knots=7).fit(X, y, offset=np.log(exposure))
    first, second = fitted.change_points
    assert first.at_end is None and second.at_end is None
    placed = "decreasing.below(36.04) & flat.within(36.04, 45.03) & increasing.above(45.03)"
    assert f"mono={placed} (qp, " in flat(fitted.summary())
    assert first.rules == "decreasing.below(36.04) & flat.within(36.04, 45.03)"
    assert second.rules == "flat.within(36.04, 45.03) & increasing.above(45.03)"
    (positions, why), = first.left_out  # fmt: skip
    assert positions == {a: pytest.approx(27.05, abs=0.01), b: pytest.approx(80.99, abs=0.01)}
    assert why.startswith("flat.within(27.05, 80.99) holds the curve flat")
    for found in (first, second):
        assert (
            "1 combination of positions could not be placed and was not searched."
            in found.sentences
        )


def test_a_position_refused_whatever_the_other_change_point_does_is_said_of_its_own():
    X, y, exposure = turn_book(n=600)
    a, b = sg.change_point(), sg.change_point()
    rules = C.decreasing.below(50) & C.increasing.above(a) & C.convex.below(b)
    fitted = model(rules, n_knots=4).fit(X, y, offset=np.log(exposure))
    first, second = fitted.change_points
    assert first.combinations == 3 * 6  # the top of the range and two knots, by every place of b
    assert [list(positions) for positions, _ in first.left_out] == [[a], [a]]
    assert [position for position, _ in first.unplaced] == pytest.approx([32.4, 46.8], abs=0.1)
    assert second.unplaced == () and "could not be placed" not in " ".join(second.sentences)
    assert "32.46 and 46.84 could not be placed and were not searched" in " ".join(first.sentences)


def test_a_level_stretch_wider_than_named_is_read():
    """20 is inside a knot span, and the curve is level on the whole of it."""
    X, y, exposure = turn_book(n=1500)
    point = sg.change_point()
    rules = C.flat.within(20, point) & C.increasing.above(point)
    found = model(rules, kind="cr", n_knots=7).fit(X, y, offset=np.log(exposure)).change_points[0]
    end = f"{found.position:.4g}"
    assert found.held_level.said == f"flat.within(20, {end})"
    assert f"The curve is held level from 18.06 to {end}, more than " in " ".join(found.sentences)


def test_next_to_the_other_change_point_is_no_end_of_the_search():
    """Either was searched further on, with the other moved to make room."""
    X, y, exposure = turn_book()
    a, b = sg.change_point(), sg.change_point()
    rules = C.decreasing.below(a) & C.flat.within(a, b) & C.increasing.above(b)
    fitted = model(rules, kind="cr", n_knots=7).fit(X, y, offset=np.log(exposure))
    first, second = fitted.change_points
    assert first.position == first.candidates[-1] and second.position == second.candidates[0]
    assert first.at_end is second.at_end is None
    assert not first.range_end and not second.range_end


def failing(monkeypatch, places):
    """Make the refits in ``places`` of the search end outside their rules."""
    real, seen = change_point_ops.fit_irls_direct, []

    def fit(*args, **kwargs):
        output = real(*args, **kwargs)
        if kwargs.get("compute_rank_info", True):
            return output  # the one that is published
        seen.append(None)
        if len(seen) - 1 not in places:
            return output
        return replace(output[0], converged=False, termination_reason="constraint_infeasible"), None

    monkeypatch.setattr(change_point_ops, "fit_irls_direct", fit)
    monkeypatch.setattr(change_point_ops._Refits, "stepped", lambda *_: None)


def test_one_position_left_by_the_other_is_not_one_the_data_fail_to_locate(monkeypatch):
    """All but the first of six combinations fail, which leaves the first point one position."""
    X, y, exposure = turn_book(n=600)
    a, b = sg.change_point(within=(29, 41)), sg.change_point(within=(29, 41))
    rules = C.decreasing.below(a) & C.increasing.within(a, b) & C.decreasing.above(b)
    failing(monkeypatch, range(1, 6))
    fitted = model(rules).fit(X, y, offset=np.log(exposure))
    first, second = fitted.change_points
    assert first.combinations == 6 and len(first.candidates) == 1 and first.located
    assert "the one position that can be placed with the other change points" in first.sentences[0]
    assert second.state == ("converged", "failed", "failed")


def test_a_fit_that_leaves_the_rules_out_says_so(monkeypatch):
    X, y, exposure = turn_book(n=600)
    point = sg.change_point()
    failing(monkeypatch, range(100))
    fitted = model(turn(point) & C.cap(0.8, 1.4))
    with pytest.warns(ShapeConstraintIgnoredWarning):
        fitted.fit(X, y, offset=np.log(exposure))
    text = flat(fitted.summary())
    assert "mono=cap(0.8, 1.4) (qp, " in text
    assert (
        "Change point on x: no position could be fitted. No fit could be obtained at any of the 14"
        in text
    )
    assert LAST not in text
    assert fitted.term_inference("x").monotone == "cap(0.8, 1.4)"
    (found,) = fitted.term_inference("x").change_points
    payload = json.loads(json.dumps(found.to_dict(), allow_nan=False))
    assert payload["found"] is False and payload["reason"] == "no position could be fitted"
    for field in ("position", "label", "chosen_by", "reference", "cost", "located"):
        assert payload[field] is None
    assert {(p["state"], p["criterion"], p["about_as_well"]) for p in payload["positions"]} == {
        ("failed", None, None)
    }
    bare = model(turn(point))
    with pytest.warns(ShapeConstraintIgnoredWarning):
        bare.fit(X, y, offset=np.log(exposure))
    assert "mono=" not in str(bare.summary()) and bare.term_inference("x").monotone is None
    fitted.plot("x"), fitted.plot_data("x")


def test_the_payload_says_where_no_stretch_is_used():
    X, y, exposure = knee_book(truth="rise")
    free, held = sg.change_point(), sg.change_point(within=(3, 8))
    payloads = []
    for rules in (knee(free), knee(held), turn(held)):
        fitted = model(rules, sg.Numeric(), n_knots=11).fit(X, y, offset=np.log(exposure))
        payloads.append(json.loads(json.dumps(fitted.change_points[0].to_dict(), allow_nan=False)))
    assert [p["no_stretch"] for p in payloads] == [True, False, False]
    assert [p["range_end"] for p in payloads] == [True, False, False]
    assert payloads[0]["better_end"] is payloads[1]["better_end"] is None
    assert payloads[2]["better_end"]["position"] == X["x"].min()
    assert payloads[2]["better_end"]["by"] > 3.84


def test_the_payload_is_strict_json(monkeypatch):
    X, y, exposure = turn_book(n=600)
    point = sg.change_point(within=(25, 80))
    failing(monkeypatch, {1})
    fitted = model(turn(point)).fit(X, y, offset=np.log(exposure))
    found = fitted.change_point(point)
    payload = json.loads(json.dumps(fitted.summary().to_dict()["change_points"], allow_nan=False))[
        0
    ]
    again = json.loads(
        json.dumps(fitted.plot_data("x")["terms"][0]["change_points"], allow_nan=False)
    )[0]
    assert payload == again
    assert payload["key"] == point._key and payload["within"] == [25, 80]
    assert payload["found"] is True and payload["reason"] is None
    assert payload["terms"] == ["x"] and payload["rules"] == found.rules
    assert payload["position"] == found.position and payload["label"] == f"{found.position:.4g}"
    assert payload["no_stretch"] is payload["range_end"] is False
    assert payload["better_end"] is None
    assert payload["reference"] == {
        "criterion": found.reference.criterion,
        "positions": [{"key": point._key, "position": found.position}],
    }
    assert payload["criterion_kind"] == "deviance plus smoothing penalty"
    assert payload["deviance_kind"] == "deviance"
    assert [p["position"] for p in payload["positions"]] == list(found.candidates)
    failed = payload["positions"][1]
    assert failed["state"] == "failed"
    assert failed["criterion"] is failed["deviance"] is failed["about_as_well"] is None
    near = [p["position"] for p in payload["positions"] if p["about_as_well"]]
    assert near == list(found.about_as_well)
    assert payload["sentences"] == list(found.sentences)
    assert replace(found, dispersion=np.nan).to_dict()["dispersion"] is None


@pytest.mark.pins_behaviour
def test_the_frame_has_a_row_for_each_position():
    """Its deviances are the typed fits', as near as a search reads them."""
    X, y, exposure = turn_book(n=600)
    rows = {"offset": np.log(exposure)}
    point = sg.change_point()
    fitted = model(turn(point)).fit(X, y, **rows)
    found = fitted.change_point(point)
    frame = found.to_frame()
    assert list(frame) == ["position", "state", "criterion", "deviance", "about_as_well"]
    assert len(frame) == 14
    inside = frame["position"][1:-1]
    typed = [model(turn(p)).fit(X, y, **rows, tol=1e-10).result.deviance for p in inside]
    np.testing.assert_allclose(frame["deviance"][1:-1], typed, rtol=1e-4)
    assert frame["criterion"].min() == 0.0
    assert tuple(frame["position"][frame["about_as_well"]]) == found.about_as_well
    missing = replace(found, criterion=(None,) * 14).to_frame()
    assert missing["criterion"].isna().all()


def test_the_plots_mark_the_position_and_every_one_that_fits_about_as_well():
    """The set has a gap, and nothing is drawn across it."""
    X, y, exposure = turn_book(seed=5, n=1500, truth="two")
    point = sg.change_point()
    fitted = model(turn(point)).fit(X, y, offset=np.log(exposure))
    found = fitted.change_point(point)
    places = [found.candidates.index(x) for x in found.about_as_well]
    assert np.diff(places).max() > 1
    figure = fitted.plot("x", X=X, show_exposure=False)
    lines = {line.get_label(): line for line in figure.axes[0].get_lines()}
    assert set(lines["Change point"].get_xdata()) == {found.position}
    ticks = lines["Fits about as well"]
    assert tuple(ticks.get_xdata()) == found.about_as_well
    assert ticks.get_linestyle() == "None" and ticks.get_marker() == "|"
    drawn = [text.get_text() for text in figure.legends[0].get_texts()]
    assert {"Change point", "Fits about as well"} <= set(drawn)
    page = fitted.plot(engine="plotly", X=X)
    traces = {trace.name: trace for trace in page.data}
    assert tuple(traces["Change point"].x) == (found.position,) * 2
    assert tuple(traces["Fits about as well"].x) == found.about_as_well
    assert traces["Fits about as well"].mode == "markers"


def test_a_found_level_stretch_and_a_typed_one_report_their_own_standard_errors():
    """The same predictions and EDF; the typed one's errors are conditional on its level stretch."""
    X, y, exposure = knee_book(n=3000)
    rows = {"offset": np.log(exposure)}
    point = sg.change_point()
    fitted = model(knee(point), sg.Numeric(), n_knots=11).fit(X, y, **rows)
    position = fitted.change_point(point).position
    typed = model(knee(position), sg.Numeric(), n_knots=11).fit(X, y, **rows, tol=1e-10)
    np.testing.assert_allclose(fitted.predict(X, **rows), typed.predict(X, **rows), rtol=1e-6)
    assert fitted.result.effective_df == pytest.approx(typed.result.effective_df, rel=1e-6)
    free, held = (m.term_inference("x").se_log_relativity[-1] for m in (fitted, typed))
    assert held < 0.5 * free


def test_a_found_level_stretch_every_position_shares_reports_the_typed_one_s_standard_errors():
    """The curve is level from 6 wherever the knee lands, so the basis holds it there."""
    X, y, exposure = knee_book(n=3000, truth="rise")
    rows = {"offset": np.log(exposure)}
    point = sg.change_point(within=(3, 6.5))
    fitted = model(knee(point), sg.Numeric(), n_knots=11).fit(X, y, **rows)
    found = fitted.change_point(point)
    assert found.position == found.candidates[-1]
    typed = model(knee(found.position), sg.Numeric(), n_knots=11).fit(X, y, **rows)
    errors = (m.term_inference("x").se_log_relativity for m in (fitted, typed))
    np.testing.assert_allclose(*errors, rtol=1e-6)


# After the fit: a path, an edit, a file.


def test_a_path_reads_the_rules_as_declared():
    X, y, exposure = turn_book(n=600)
    path = sg.SuperGLM(
        family="poisson",
        features={"x": sg.Spline(kind="ps", n_knots=6, constraint=knee(sg.change_point()))},
    )
    with pytest.warns(ShapeConstraintIgnoredWarning):
        path.fit_path(X, y, offset=np.log(exposure), n_lambda=3)
    line = "increasing.below(change_point()) & flat.above(change_point()) (not enforced: fit_path)"
    assert path.term_inference("x").monotone == line
    text = flat(path.summary())
    assert f"mono={line}" in text and "Change point on" not in text
    assert "change_points" not in path.summary().to_dict()


def test_an_edit_after_the_fit_is_said():
    X, y, exposure = turn_book(n=1500)
    offset = np.log(exposure)
    point = sg.change_point()
    repaired = sg.Spline(kind="ps", n_knots=8, constraint=sg.Constraint.postfit.increasing)
    fitted = model(turn(point), repaired).fit(X, y, offset=offset)
    before = fitted.change_point(point)
    assert not before.edited_after_fit and "changes made after" not in flat(fitted.summary())
    fitted.apply_shape_postfit(X, offset=offset)
    assert fitted.change_point(point) == replace(before, edited_after_fit=True)
    text = flat(fitted.summary())
    assert f"The search ran before the changes made after the fit. {LAST}" in text
    assert fitted.summary().to_dict()["change_points"][0]["edited_after_fit"] is True


def test_the_editor_opens_edits_and_refits_a_found_position():
    X, y, exposure = turn_book(n=1500)
    point = sg.change_point()
    fitted = model(turn(point)).fit(X, y, offset=np.log(exposure))
    found = fitted.change_point(point)
    session = EditorSession.from_model(fitted)
    assert session.terms["x"].metadata["monotone"] == found.rules
    assert rule_payload(session.model, "x")["text"] == found.rules
    session.select_x("z", -1.0, 1.0)
    session.shift("z", 0.35)
    edited = session.to_model()
    assert edited.change_points == (replace(found, edited_after_fit=True),)
    assert f"The search ran before the changes made after the fit. {LAST}" in flat(edited.summary())
    json.dumps(edited.summary().to_dict()["change_points"], allow_nan=False)
    refitted = session.refit_with_edited_offset("z", method="fit")
    (again,) = refitted.change_points
    assert again.point == point and not again.edited_after_fit
    assert again.criterion != found.criterion
    assert f"Change point on x: {again.shown(again.position):g}, the position" in flat(
        refitted.summary()
    )


LOADED = """
    import joblib, json, sys
    import numpy as np
    import pandas as pd
    sys.stdout.reconfigure(encoding="utf-8")
    rows = pd.read_parquet(sys.argv[1])
    read = []
    for path in sys.argv[2:]:
        loaded = joblib.load(path)
        found, = loaded.change_points
        assert found == loaded.change_point(found.point)
        predicted = loaded.predict(rows[["x", "z"]], offset=rows["offset"].to_numpy())
        predicted.tofile(path + ".predictions")
        read.append([str(loaded.summary()), found.to_dict()])
    print(json.dumps(read, allow_nan=False))
"""


def test_a_model_loaded_in_a_fresh_process(tmp_path):
    X, y, exposure = turn_book(n=1500)
    held = X[1000:].assign(offset=np.log(exposure[1000:]))
    held.to_parquet(tmp_path / "rows.parquet")
    point = sg.change_point()
    models = {}
    for retain_fit_state in (True, False):
        fitted = model(turn(point), retain_fit_state=retain_fit_state)
        fitted.fit_reml(X[:1000], y[:1000], offset=np.log(exposure[:1000]))
        path = str(tmp_path / f"{retain_fit_state}.joblib")
        joblib.dump(fitted, path)
        models[path] = fitted
    command = [sys.executable, "-c", textwrap.dedent(LOADED), str(tmp_path / "rows.parquet")]
    ran = subprocess.run([*command, *models], capture_output=True, text=True)
    assert ran.returncode == 0, ran.stderr
    for (path, fitted), (summary, payload) in zip(
        models.items(), json.loads(ran.stdout), strict=True
    ):
        assert summary == str(fitted.summary())
        assert payload == json.loads(json.dumps(fitted.change_point(point).to_dict()))
        predicted = fitted.predict(held[["x", "z"]], offset=held["offset"].to_numpy())
        np.testing.assert_allclose(np.fromfile(path + ".predictions"), predicted, rtol=1e-12)


@pytest.mark.pins_behaviour
def test_a_model_saved_before_change_points_still_loads():
    """Its fitted dictionary has no such name: it predicts, and reports none."""
    X, y, exposure = turn_book(n=600)
    fitted = model(turn(45.0)).fit(X, y, offset=np.log(exposure))
    text = str(fitted.summary())
    del fitted.__dict__["_change_points"]
    fitted.__dict__["_summary_cache"] = None
    loaded = pickle.loads(pickle.dumps(fitted))
    assert loaded.change_points == () and str(loaded.summary()) == text
    assert loaded.term_inference("x").change_points == ()


def test_a_rating_workbook_says_where_the_change_point_landed(tmp_path):
    openpyxl = pytest.importorskip("openpyxl")
    X, y, exposure = turn_book(n=600)
    point = sg.change_point()
    fitted = model(turn(point)).fit(X, y, offset=np.log(exposure))
    fitted.export_rating_tables(tmp_path / "tables.xlsx", X, y)
    sheet = openpyxl.load_workbook(tmp_path / "tables.xlsx")["Model Summary"]
    cells = [cell for row in sheet.iter_rows(values_only=True) for cell in row]
    assert " ".join(fitted.change_point(point).sentences) in cells
