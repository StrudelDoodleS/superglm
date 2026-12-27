"""State replies carry only the terms a client lacks, and a page's view needs no reply."""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from enum import Enum

import numpy as np
import pandas as pd
import pytest

from superglm import Spline, SuperGLM
from superglm.editor import EditorSession, server, term_delta
from superglm.editor.term_delta import KNOWN_STATE_HEADER, TermDeltas, reply_text


@pytest.fixture(scope="module")
def two_term_model():
    rng = np.random.default_rng(20261104)
    frame = pd.DataFrame({"x": rng.uniform(-1, 1, 200), "z": rng.uniform(-1, 1, 200)})
    y = 1.0 + 0.4 * frame["x"] + 0.2 * np.sin(3 * frame["z"]) + rng.normal(0, 0.05, 200)
    features = {"x": Spline(n_knots=6), "z": Spline(n_knots=6)}
    return SuperGLM(family="gaussian", selection_penalty=0.0, features=features).fit(frame, y)


@pytest.fixture
def widget(two_term_model):
    widget = EditorSession.from_model(two_term_model, terms=["x", "z"]).widget()
    try:
        yield widget
    finally:
        widget.close()


def call(widget, path, payload=None, known=None):
    headers = {"X-SuperGLM-Editor-Token": widget._token, "Content-Type": "application/json"}
    if known is not None:
        headers[KNOWN_STATE_HEADER] = str(known)
    request = urllib.request.Request(
        f"{widget.url}{path}",
        data=None if payload is None else json.dumps(payload).encode(),
        headers=headers,
    )
    with urllib.request.urlopen(request, timeout=5) as response:
        return json.loads(response.read().decode("utf-8"))


def test_a_reply_holds_only_the_terms_changed_since_the_one_its_client_holds(widget):
    whole = call(widget, "/select", {"term": "x", "indices": [1, 2]}, known="none")
    assert set(whole["terms"]) == {"x", "z"}

    reply = call(
        widget,
        "/op",
        {"operation": "shift_up", "term": "x"},
        known=whole["state_generation"],
    )

    assert set(reply["terms"]) == {"x"}
    assert list(reply["term_versions"]) == ["x", "z"]
    assert reply["term_versions"]["z"] == whole["term_versions"]["z"]
    assert reply["term_versions"]["x"] != whole["term_versions"]["x"]


def test_a_reply_merged_with_the_terms_its_client_holds_is_the_whole_state(widget):
    held = call(widget, "/select", {"term": "x", "indices": [1, 2]}, known="none")

    reply = call(
        widget,
        "/op",
        {"operation": "shift_up", "term": "x"},
        known=held["state_generation"],
    )

    plain = call(widget, "/state")
    assert {**held["terms"], **reply["terms"]} == plain["terms"]


def test_a_term_that_changed_because_another_did_is_sent_too():
    deltas = TermDeltas()
    first = {"state_generation": 1, "terms": {"edited": {"y": [1.0]}, "anchored": {"y": [2.0]}}}
    deltas.reply(first, "none")

    second = {"state_generation": 2, "terms": {"edited": {"y": [1.5]}, "anchored": {"y": [2.5]}}}
    assert set(json.loads(deltas.reply(second, "1"))["terms"]) == {"edited", "anchored"}


def test_a_state_inside_a_reply_is_cut_and_the_rest_of_the_reply_kept():
    deltas = TermDeltas()
    deltas.reply({"state_generation": 1, "terms": {"a": {"y": [1.0]}}}, "none")

    reply = json.loads(
        deltas.reply(
            {
                "ok": True,
                "summary": "kept",
                "state": {"state_generation": 2, "terms": {"a": {"y": [1.0]}}},
            },
            "1",
        )
    )

    assert reply["summary"] == "kept"
    assert reply["state"]["terms"] == {}
    assert list(reply["state"]["term_versions"]) == ["a"]


def test_an_interaction_view_is_sent_only_when_it_changed():
    deltas = TermDeltas()
    views = {"x:band": {"series": [[1.0, 1.1]]}}
    deltas.reply({"state_generation": 1, "terms": {}, "interactions": views}, "none")

    reply = json.loads(
        deltas.reply({"state_generation": 2, "terms": {}, "interactions": views}, "1")
    )

    assert reply["interactions"] == {}
    assert list(reply["interaction_versions"]) == ["x:band"]


def test_a_reply_with_no_state_passes_through():
    deltas = TermDeltas()
    payload = {"ok": True}
    assert json.loads(deltas.reply(payload, "1")) == payload


def test_a_term_given_again_is_neither_encoded_nor_hashed_again(monkeypatch):
    """Reused term payload objects skip JSON serialisation and hashing on subsequent replies.

    Re-encoding unchanged terms on every edit would slow down responses in models with many terms.
    """
    encoded = []

    def text(value):
        encoded.append(value)
        return reply_text(value)

    monkeypatch.setattr(term_delta, "reply_text", text)
    deltas, same, first, second = TermDeltas(), {"y": [1.0]}, {"y": [2.0]}, {"y": [3.0]}
    deltas.reply({"state_generation": 1, "terms": {"same": same, "edited": first}}, "none")
    encoded.clear()

    reply = deltas.reply({"state_generation": 2, "terms": {"same": same, "edited": second}}, "1")

    assert set(json.loads(reply)["terms"]) == {"edited"}
    assert [value for value in encoded if value is same] == []
    assert len([value for value in encoded if value is second]) == 1


class Column(str, Enum):  # noqa: UP042 -- a ``StrEnum`` has its value as its text
    AGE = "age"


@pytest.mark.parametrize("name", [True, None, 3, ("a", 1), Column.AGE])
def test_a_term_whose_name_is_no_plain_text_has_one_name_in_every_field(name):
    """Non-string term names must serialise to the same key across terms, versions and selection.

    The browser looks each term up by its key in ``term_versions``, so mismatched keys prevent
    the editor from loading state.
    """
    state = {"state_generation": 1, "terms": {name: {"y": [1.0]}}, "selection": {name: [0]}}
    reply = json.loads(TermDeltas().reply(state, "none"))
    assert list(reply["terms"]) == list(reply["term_versions"]) == list(reply["selection"])


def test_a_reply_is_sent_without_waiting_for_the_browser_to_acknowledge_its_headers():
    """Accepted editor connections inherit ``TCP_NODELAY`` from the listening socket.

    Without ``TCP_NODELAY``, separate header and body writes stall for a delayed TCP ACK on every
    browser request.
    """
    listening = server._bound_local_socket()
    with listening, socket.create_connection(listening.getsockname()) as browser:
        accepted, _ = listening.accept()
        with accepted, browser:
            assert accepted.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY) != 0


@pytest.mark.parametrize("known", ["none", "999999", "not-a-number"])
def test_a_client_whose_reply_is_unknown_gets_every_term(widget, known):
    assert set(call(widget, "/state", known=known)["terms"]) == {"x", "z"}


def test_a_forgotten_reply_gets_every_term():
    deltas = TermDeltas()
    terms = {"a": {"y": [1.0]}}
    for generation in range(1, 70):
        deltas.reply({"state_generation": generation, "terms": terms}, "none")

    held = deltas.reply({"state_generation": 70, "terms": terms}, "69")
    forgotten = deltas.reply({"state_generation": 71, "terms": terms}, "1")
    assert json.loads(held)["terms"] == {}
    assert set(json.loads(forgotten)["terms"]) == {"a"}


def test_a_client_that_sends_no_header_gets_the_plain_state_after_one_that_did(widget):
    call(widget, "/state", known="none")

    plain = call(widget, "/state")

    assert set(plain["terms"]) == {"x", "z"}
    assert "term_versions" not in plain


def test_a_quiet_select_records_the_view_and_answers_with_no_state(widget):
    before = call(widget, "/state")["state_generation"]

    reply = call(widget, "/select", {"term": "z", "indices": [3, 1], "quiet": True})

    assert reply == {"ok": True}
    after = call(widget, "/state")
    assert after["state_generation"] == before + 1
    assert after["selected_term"] == "z"
    assert after["selection"]["z"] == [1, 3]


def test_an_edit_applies_to_the_view_a_quiet_select_recorded(widget):
    call(widget, "/select", {"term": "z", "indices": [2], "quiet": True})
    before = call(widget, "/state")["terms"]["z"]["y"]

    after = call(widget, "/op", {"operation": "shift_up"})["terms"]["z"]["y"]

    changed = [
        index for index, (old, new) in enumerate(zip(before, after, strict=True)) if old != new
    ]
    assert changed == [2]


def test_a_quiet_select_is_refused_as_a_plain_one_is(widget):
    with pytest.raises(urllib.error.HTTPError) as refused:
        call(widget, "/select", {"term": "x", "indices": [-1], "quiet": True})
    assert refused.value.code == 400
