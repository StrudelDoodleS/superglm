"""Export's model report: the page ``report()`` saves, on the rows Assess shows."""

import functools
import json
import re
from datetime import date

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import EditorSession, persistence
from superglm.editor.cv import FINAL_NOT_RUN
from superglm.editor.errors import EditorValueError
from superglm.editor.widget import EditorWidget

RNG = np.random.default_rng(11)
N = 800
OPEN = RNG.uniform(0.3, 3.0, N)
X = pd.DataFrame(
    {
        "hour": RNG.integers(0, 24, N).astype(float),
        "day": RNG.choice(["working", "off"], N, p=[0.7, 0.3]),
        "date": np.arange(N) // 10,
        "log_open": np.log(OPEN),
    }
)
Y = RNG.poisson(OPEN * np.exp(1.0 + 0.4 * (X["day"] == "off"))).astype(float)
WEIGHT = RNG.integers(1, 4, N).astype(float)
OLD, NEW = np.arange(N) < 500, np.arange(N) >= 500
TERMS = [sg.s("hour", k=6), sg.cat("day")]


@functools.cache
def fitted(kind):
    """A fitted model and its offset argument's name, ``None`` where it reads a column."""
    rows, y, weight, offset = X[OLD], Y[OLD], WEIGHT[OLD], np.log(OPEN[OLD])
    if kind == "glm":
        model = sg.SuperGLM(family="poisson", terms=TERMS)
        return model.fit_reml(rows, y, sample_weight=weight, offset=offset), "offset"
    declared = sg.offset("log_open" if kind == "lss column" else offset)
    model = sg.SuperLSS(sg.PoissonLS(), mean=[*TERMS, declared], weight_semantics="frequency")
    model.fit_reml(rows, y, sample_weight=weight)
    return model, None if kind == "lss column" else "offsets"


def split(kind, rows):
    """The editor's rows for ``kind``, and the same rows as ``report()`` takes them."""
    model, name = fitted(kind)
    offset = X["log_open"][rows].to_numpy()
    offset = {"mean": offset} if name == "offsets" else offset if name else None
    given = {"sample_weight": WEIGHT[rows]} | ({name: offset} if name else {})
    return (X.loc[rows], Y[rows], WEIGHT[rows], offset), given


def saved(report, path):
    return report.save(path).read_text(encoding="utf-8")


def undated(page):
    return page.replace(date.today().isoformat(), "today")


@pytest.fixture
def widget_of():
    opened = []

    def make(session):
        opened.append(EditorWidget(session))
        return opened[-1]

    yield make
    for widget in opened:
        widget.close()


@pytest.mark.parametrize("edited", [False, True], ids=["as opened", "edited"])
@pytest.mark.parametrize("kind", ["glm", "lss", "lss column"])
def test_the_page_is_the_one_report_saves_on_the_validation_rows(kind, edited, widget_of, tmp_path):
    model, _ = fitted(kind)
    train, _ = split(kind, OLD)
    held_out, given = split(kind, NEW)
    session = EditorSession.from_model(model, train_data=train, validation_data=held_out)
    against = None
    if edited:
        term = "day" if kind == "glm" else "mean:day"
        session.select_levels(term, ["off"])
        session.shift(term, 1.3)
        against = model
    page = widget_of(session)._export_bytes("report", None, json.dumps("date"))
    assert (page.filename, page.media_type) == ("superglm_report.html", "text/html")
    page = page.data.decode("utf-8")
    asked = session.to_model() if edited else model
    report = asked.report(X[NEW], Y[NEW], against=against, clusters="date", **given)
    assert undated(page) == undated(saved(report, tmp_path / "report.html"))
    assert ("edited by hand" in page) == edited == ("Against the current model" in page)
    assert "held out of the fit, as stated" in page


@pytest.mark.parametrize("kind", ["glm", "lss"])
def test_without_validation_rows_it_reads_the_training_rows_and_says_so(kind, widget_of, tmp_path):
    model, _ = fitted(kind)
    # Another order than the fit's, where only the editor can say that the fit used them.
    rows = np.flatnonzero(OLD)[:: -1 if kind == "glm" else 1]
    train, given = split(kind, rows)
    widget = widget_of(EditorSession.from_model(model, train_data=train))
    target = tmp_path / "kernel"
    done = widget._export_file("report", directory=str(target), clusters="false")
    report = model.report(train[0], train[1], clusters=False, held_out=False, **given)
    page = (target / done["filename"]).read_text(encoding="utf-8")
    assert undated(page) == undated(saved(report, tmp_path / "report.html"))
    assert "These rows were used in the fit" in page


@pytest.mark.parametrize(("clusters", "said"), [("null", "not stated"), ("false", "none")])
def test_what_the_page_says_of_rows_that_belong_together(clusters, said, widget_of):
    train, _ = split("glm", OLD)
    widget = widget_of(EditorSession.from_model(fitted("glm")[0], train_data=train))
    page = widget._export_bytes("report", None, clusters).data.decode("utf-8")
    words = re.sub(r"<[^>]*>|\s+", " ", page)
    assert re.search(rf"Rows that belong together:?\s+{said}", words)


def _off(widget):
    reason = widget._state()["exports_off"]["export_report"]
    assert reason == persistence.REPORT_NEEDS_ROWS
    with pytest.raises(EditorValueError, match=re.escape(reason)):
        widget._export_bytes("report")


def test_the_state_says_why_the_report_is_off_and_the_dialog_gets_the_rows_columns(widget_of):
    train, _ = split("glm", OLD)
    offered = widget_of(EditorSession.from_model(fitted("glm")[0], train_data=train))
    state = offered._state()
    assert state["exports_off"] == {"export_final": FINAL_NOT_RUN, "export_report": None}
    assert "log_open" not in json.dumps(state)  # It would travel with the reply to every edit.
    assert offered._save_directory()["columns"] == list(X.columns)

    kept_none = sg.SuperGLM(family="poisson", terms=[sg.cat("day")], retain_fit_state=False)
    bare = widget_of(EditorSession.from_model(kept_none.fit(X, Y)))
    assert bare._save_directory()["columns"] == []
    _off(bare)


@pytest.mark.parametrize("kind", ["glm", "lss"])
def test_a_validation_split_without_rows_is_no_rows(kind, widget_of):
    train, _ = split(kind, OLD)
    (rows, y, _, offset), _ = split(kind, np.zeros(N, bool))
    none = rows, y, None, offset
    session = EditorSession.from_model(fitted(kind)[0], train_data=train, validation_data=none)
    _off(widget_of(session))


def test_a_refusal_of_the_library_reaches_the_user(widget_of):
    train, _ = split("glm", OLD)
    widget = widget_of(EditorSession.from_model(fitted("glm")[0], train_data=train))
    with pytest.raises(EditorValueError, match="nowhere"):
        widget._export_bytes("report", None, json.dumps("nowhere"))
