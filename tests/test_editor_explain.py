"""The Explain tab's rows and steps, for both classes, against ``model.explain()`` itself."""

from __future__ import annotations

import functools
import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import edit
from superglm.editor.errors import EditorValueError
from superglm.editor.explain import NO_TRAINING_ROWS, Inputs, glm_payload, risk_row, walks
from superglm.editor.lss import is_lss
from superglm.editor.lss.risk import risk_payload

pytestmark = pytest.mark.usefixtures("stub_editor_server")

N = 400
_RNG = np.random.default_rng(20270102)
X = pd.DataFrame(
    {
        "hour": _RNG.integers(0, 24, N).astype(float),
        "day": _RNG.choice(["working day", "day off"], N, p=[0.7, 0.3]),
        "wind": _RNG.uniform(0.0, 40.0, N),
    }
)
OFF = _RNG.normal(0.0, 0.3, N)
ETA = 2.0 + np.sin(X.hour / 4.0) * np.where(X.day == "day off", -0.8, 0.8) - 0.01 * X.wind
RIDES = _RNG.poisson(np.exp(ETA + OFF)).astype(float)
AMOUNT = _RNG.gamma(8.0, np.exp(ETA) / 8.0)
LATE = (_RNG.uniform(size=N) < 1.0 / (1.0 + np.exp(1.5 - ETA))).astype(float)
ROWS = [
    {"hour": 17.0, "day": "working day"},
    {"hour": 14.0, "day": "day off", "wind": 7.0},
    {"wind": 30.0},
]


def _terms():
    hour, day = sg.s("hour", k=6), sg.cat("day")
    return [hour, day, sg.term("wind", sg.Numeric()), sg.interaction(hour, day)]


@functools.cache
def _fitted(name):
    if name == "lss":
        return sg.SuperLSS(sg.GammaLS(), mean=_terms(), scale=[sg.s("hour", k=5)]).fit(
            X, AMOUNT, lambdas=1.0
        )
    family, y = ("binomial", LATE) if name == "logit" else ("poisson", RIDES)
    model = sg.SuperGLM(family=family, terms=_terms(), selection_penalty=0.0, spline_penalty=0.1)
    return model.fit(X, y, offset=OFF if name == "offset" else None)


def _open(name):
    y = {"lss": AMOUNT, "logit": LATE}.get(name, RIDES)
    offset = (None, OFF) if name == "offset" else ()
    return edit(_fitted(name), train_data=(X, y, *offset))


def _reply(session, rows, edited=None):
    payload = risk_payload if is_lss(session.model) else glm_payload
    return payload(session, rows, edited=session.model if edited is None else edited)


def _assert_is_the_table(walk, which, model, row, start):
    """``walk`` holds ``model.explain(row, reference=start).table()``, parameter by parameter."""
    found = model.explain(row, reference=start)
    names = [step["label"] for step in walk["steps"]]
    for part, side in zip(found.parameters, walk[which], strict=True):
        table = found.table(0, part.name).set_index("input")
        shown = [name for name in names if name in table.index]
        # What the page leaves out moves nothing, and the rest keeps the table's order.
        assert not table.drop(index=shown)["move"].any()
        assert [name for name in table.index if name in shown] == shown or which == "fitted"
        at = [names.index(name) for name in shown]
        own = table.loc[shown]
        for ours, column in (("moves", "move"), ("effects", "effect")):
            figures = np.array([side[ours][i] for i in at], dtype=float)
            np.testing.assert_allclose(figures, own[column], rtol=1e-9, atol=1e-12)
        assert [side["settled"][i] for i in at] == list(own["settled"])
        assert [side["held"][i] for i in at] == list(own["held"])
        ends = [side["amounts"][0], side["amounts"][-1]]
        np.testing.assert_allclose(ends, table[["before", "after"]].to_numpy()[[0, -1], [0, 1]])


@pytest.mark.parametrize("name", ["glm", "offset", "logit", "lss"])
@pytest.mark.parametrize("by_hand", [False, True], ids=["as opened", "edited"])
def test_the_page_s_steps_are_explain_s_own_table(name, by_hand):
    session, model = _open(name), _fitted(name)
    edited = model
    if by_hand:
        key = "mean:hour" if name == "lss" else "hour"
        session.select_indices(key, list(range(session.terms[key].size // 2, 200)))
        session.shift(key, 0.3)
        edited = session.to_model()
    reply = json.loads(json.dumps(_reply(session, ROWS, edited), allow_nan=False))
    reference = model.reference_row(X)
    rows = [reference.assign(**row) for row in ROWS]
    assert reply["risks"][0]["walks"]["first"] is None
    for i, risk in enumerate(reply["risks"]):
        for which, one in (("fitted", model), ("edited", edited)):
            _assert_is_the_table(risk["walks"]["reference"], which, one, rows[i], reference)
            if i:
                _assert_is_the_table(risk["walks"]["first"], which, one, rows[i], rows[0])
    steps = [step["label"] for step in reply["risks"][1]["walks"]["first"]["steps"]]
    assert set(steps) == {"hour", "day", "wind", "hour × day"}
    assert steps.index("hour × day") == max(steps.index("hour"), steps.index("day")) + 1
    held = reply["risks"][1]["walks"]["first"]["edited"][0]["held"][steps.index("hour")]
    assert held == ("edited by hand" if by_hand else "")


def test_from_the_first_row_is_not_the_difference_of_two_walks():
    """With a pair the two share one total out differently, which is why the start is a choice."""
    reply = _reply(_open("glm"), [{"hour": 17.0, "day": "day off"}, {"hour": 14.0}])
    a, b = (risk["walks"]["reference"] for risk in reply["risks"][:2])
    straight = reply["risks"][1]["walks"]["first"]

    def moves(walk):
        names = [step["label"] for step in walk["steps"]]
        return dict(zip(names, walk["edited"][0]["moves"], strict=True))

    apart = moves(b).get("hour", 0.0) - moves(a).get("hour", 0.0)
    assert abs(moves(straight)["hour"] - apart) > 0.1
    whole = sum(moves(b).values()) - sum(moves(a).values())
    assert sum(moves(straight).values()) == pytest.approx(whole, abs=1e-9)


@pytest.mark.parametrize("name", ["glm", "logit"])
def test_a_superglm_row_has_its_mean_and_the_range_of_the_mean(name):
    model, reply = _fitted(name), _reply(_open(name), ROWS)
    reference = model.reference_row(X)
    for row, risk in zip(ROWS, reply["risks"], strict=True):
        mean, low, high = model.mean_interval(reference.assign(**row)).iloc[0]
        assert risk["walks"]["reference"]["edited"][0]["amounts"][-1] == pytest.approx(mean)
        assert risk["range"]["edited"] == pytest.approx([low, high])
        axis = risk["walks"]["reference"]["axis"]
        # The marks are real amounts, each where the link puts it.
        assert len(axis["marks"]) >= 3
        at = np.array([mark["at"] for mark in axis["marks"]])
        said = [float(mark["text"].replace(",", "")) for mark in axis["marks"]]
        np.testing.assert_allclose(model._link.inverse(at), said, rtol=1e-3)
        walk = risk["walks"]["reference"]["edited"][0]
        places = walk["start"] + np.cumsum([0.0, *walk["moves"]])
        assert axis["low"] < min(places) and max(places) < axis["high"]
    assert (
        reply["parameters"][0]["rule"]
        == model.explain(reference, reference=reference).parameters[0]._rule[0]
    )


def test_an_unsettled_step_is_marked_and_the_rest_are_answered():
    wide = X.assign(kind=np.where(X.day == "day off", "x", "y"))
    terms = [sg.cat("day"), sg.cat("kind")]
    model = sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0.0).fit(wide, RIDES)
    session = edit(model, train_data=(wide, RIDES))
    (risk,) = _reply(session, [{"day": "day off"}])["risks"]
    walk = risk["walks"]["reference"]
    assert [step["label"] for step in walk["steps"]] == ["day"]
    assert walk["edited"][0]["settled"] == [False] and risk["range"]["edited"] is None


def test_an_offset_read_by_a_smooth_is_at_zero():
    terms = [*_terms()[:2], sg.offset_smooth(k=5)]
    model = sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0.0)
    model.fit(X, RIDES, offset=OFF)
    session = edit(model, train_data=(X, RIDES, None, OFF))
    reply = _reply(session, [{"hour": 17.0}])
    assert [feature["column"] for feature in reply["features"]] == ["hour", "day"]
    row = model.reference_row(X).assign(hour=17.0)
    mean = reply["risks"][0]["walks"]["reference"]["edited"][0]["amounts"][-1]
    assert mean == pytest.approx(model.predict(row, offset=np.zeros(1))[0])


@pytest.mark.parametrize("sources", ["column", "column and array", "column and input", "array"])
def test_a_superlss_walk_ends_on_the_parameters_drawn_with_every_offset_at_zero(sources):
    wide = X.assign(length=np.linspace(0.25, 0.75, N))
    declared = {"column and array": ["length", OFF], "array": OFF}.get(sources, "length")
    mean = [sg.s("hour", k=5), sg.offset(declared)]
    if sources == "column and input":
        mean.append(sg.term("length", sg.Numeric()))
    model = sg.SuperLSS(sg.GammaLS(), mean=mean, scale=[sg.cat("day")])
    model.fit(wide, AMOUNT, lambdas=1.0)
    offsets = {"mean": OFF} if "array" in sources else None
    session = edit(model, train_data=(wide, AMOUNT, None, offsets))
    rows = [{"hour": 17.0}, {"hour": 3.0, "day": "day off"}]
    if sources == "column and input":
        rows[1]["length"] = 0.3
    reply = _reply(session, rows)
    for risk in reply["risks"]:
        for walk in filter(None, risk["walks"].values()):
            ends = [side["amounts"][-1] for side in walk["edited"]]
            np.testing.assert_allclose(ends, risk["natural"]["edited"], rtol=1e-9)
            assert "Offset" not in [step["label"] for step in walk["steps"]]
    steps = {step["label"] for step in reply["risks"][1]["walks"]["first"]["steps"]}
    assert steps == {"hour", "day"} | ({"length"} if "length" in rows[1] else set())


@pytest.mark.parametrize("storage", [int, float])
def test_whole_numbers_any_term_reads_as_levels_are_a_list(storage):
    zone = np.resize([1, 2, 3, 2], N).astype(storage)
    wide = X.assign(zone=zone)
    zones, hour = sg.cat("zone"), sg.s("hour", k=5)
    terms = [zones, hour, sg.interaction(hour, zones)]
    glm = sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0.0).fit(wide, RIDES)
    # The mean reads the zone as levels, and the scale reads it as a number.
    both = sg.SuperLSS(sg.GammaLS(), mean=[sg.cat("zone")], scale=[sg.term("zone", sg.Numeric())])
    both.fit(wide, AMOUNT, lambdas=1.0)
    for model, y in ((glm, RIDES), (both, AMOUNT)):
        session = edit(model, train_data=(wide, y))
        reply = _reply(session, [{}, {"zone": str(storage(3))}])
        (feature,) = [each for each in reply["features"] if each["column"] == "zone"]
        levels = [str(storage(level)) for level in (1, 2, 3)]
        assert (feature["kind"], feature["levels"]) == ("levels", levels)
        assert feature["reference"] == levels[1] == risk_row(session, 1)["values"]["zone"]
        row = model.reference_row(wide).assign(zone=storage(3))
        mean = reply["risks"][1]["walks"]["reference"]["edited"][0]["amounts"][-1]
        assert mean == pytest.approx(model.predict(row)[0])


@pytest.mark.parametrize("name", ["glm", "lss", "lss, two spellings"])
@pytest.mark.parametrize("opened", [None, "hour"])
def test_levels_declared_as_whole_numbers_are_found_in_a_column_of_decimals(name, opened):
    """One blank in a column of whole numbers stores it as decimals; no row holds level 3."""
    wide = X.assign(zone=np.resize([1.0, 2.0, 1.0], N))
    terms = [sg.s("hour", k=5), sg.term("zone", sg.Categorical(levels=[1, 2, 3]))]
    if name == "glm":
        model, y = sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0.0), RIDES
    else:
        scale = sg.offset("zone") if name == "lss" else sg.cat("zone")  # Its levels: 1.0 and 2.0.
        model, y = sg.SuperLSS(sg.GammaLS(), mean=terms, scale=[scale]), AMOUNT
    model.fit(wide, y, **({} if name == "glm" else {"lambdas": 1.0}))
    only = None if opened is None else [opened if name == "glm" else f"mean:{opened}"]
    session = edit(model, train_data=(wide, y), terms=only)
    second = risk_row(session, 1)["values"]
    reply = _reply(session, [{}, second if "two" in name else {"zone": "3"}])
    (feature,) = [each for each in reply["features"] if each["column"] == "zone"]
    assert [float(level) for level in feature["levels"]] == [1.0, 2.0, 3.0]
    assert feature["levels"][:2] == [feature["reference"], second["zone"]]


@pytest.mark.parametrize("n", [1, 3])
def test_the_range_of_the_mean_is_computed_once_for_each_distinct_model(n):
    session, model = _open("glm"), _fitted("glm")
    with patch.object(
        type(model), "mean_interval", autospec=True, side_effect=type(model).mean_interval
    ) as spy:
        ranges = [risk["range"] for risk in _reply(session, ROWS[:n])["risks"]]
        assert spy.call_count == 1
        assert all(each["fitted"] == each["edited"] is not None for each in ranges)
        spy.reset_mock()
        session.select_indices("hour", list(range(session.terms["hour"].size)))
        session.shift("hour", 0.3)
        _reply(session, ROWS[:n], session.to_model())
        assert spy.call_count == 2


def test_a_pair_only_the_opened_model_moves_stays_beside_its_inputs():
    terms = [sg.s("hour", k=6), sg.cat("day"), sg.term("wind", sg.Numeric())]
    plain = sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0.0)
    plain.fit(X, RIDES + 5.0 * (X.day == "day off"))
    model, reference = _fitted("glm"), _fitted("glm").reference_row(X)
    row = reference.assign(hour=17.0, day="day off", wind=reference["wind"] + 1.0)
    found = tuple(one.explain(row, reference=reference) for one in (model, plain))
    steps = [step["label"] for step in walks(found, [{}])[0]["reference"]["steps"]]
    assert steps[-1] == "wind"  # The input the pair does not read.
    assert set(steps[:2]) == {"hour", "day"} and steps[2] == "hour × day"


def test_a_training_row_is_read_for_a_superglm_and_its_columns_are_read_once():
    session = _open("glm")
    row = risk_row(session, 3)
    assert row == {"values": {c: X[c].iloc[3] for c in ("hour", "day", "wind")}, "index": 3}
    assert Inputs.of(session) is Inputs.of(session)
    assert _reply(session, [row["values"]])["risks"][0]["values"] == row["values"]


def test_a_superglm_without_training_rows_says_what_to_open_it_with():
    import pickle

    model = pickle.loads(pickle.dumps(_fitted("glm")))
    model._fit_X_ref = model._fit_y_ref = None
    with pytest.raises(EditorValueError) as refusal:
        risk_row(edit(model))
    assert refusal.value.public_message == NO_TRAINING_ROWS
