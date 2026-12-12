"""A model as Python: run on the rows a Refit reads, the text fits the model a Refit gives."""

import functools
import io

import joblib
import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import EditorSession
from superglm.editor.payloads import pending_payload
from tests._lss_editor_fixtures import FitCase, open_case
from tests._splice_editor_cases import split_case
from tests.test_editor_rules import CAP, FALLS_THEN_RISES, _change, _fit, _lss, _model, _open, _rows

C = sg.Constraint.fit


def _edited(session, *rounds):
    """``session`` with each round of ``(operation, term, params)`` changes staged and refitted."""
    for changes in rounds:
        for change in changes:
            session.stage_structural(*change)
        session.refit_pending()
    return session


def _rules(term, *rules, points=()):
    return [("rules", term, _change(*rules, points=points))]


def _opened(model, *data):
    return EditorSession.from_model(model, train_data=data or _rows())


@functools.cache
def _counts():
    X, y = _rows()
    return X, np.round(y)


def _poisson_ncv():
    X, y = _counts()
    model = sg.SuperGLM(family="poisson", terms=[sg.s("x", k=6), sg.s("z", k=6), sg.cat("area")])
    return _opened(model.fit_ncv(X, y), X, y)


def _with_interaction(rule=None):
    x, area = sg.s("x", k=8), sg.cat("area")
    model = sg.SuperGLM(
        family="gamma", spline_penalty=1.0, terms=[x, area, sg.interaction(x, area)]
    )
    session = _opened(model.fit(*_rows()))
    return session if rule is None else _edited(session, _rules("x", rule))


def _weighted():
    X, y = _rows()
    w, offset = np.linspace(0.5, 2.0, len(y)), np.log(np.linspace(0.8, 1.2, len(y)))
    model = _model().fit(X, y, sample_weight=w, offset=offset)
    return _edited(_opened(model, X, y, w, offset), [("knots", "x", {"positions": [2, 4, 6, 8]})])


def _offset_smooth():
    X, y = _rows()
    offset = np.log(np.linspace(0.8, 1.2, len(y)))
    model = sg.SuperGLM(family="gamma", terms=[sg.s("x", k=6), sg.offset_smooth(k=5)])
    return _opened(model.fit(X, y, offset=offset), X, y, None, offset)


def _family(family, y, parameter):
    X = _rows()[0]
    session = _opened(
        sg.SuperGLM(family=family, terms=[sg.s("x", k=6), sg.cat("area")]).fit(X, y), X, y
    )
    session.reprofile_distribution(parameter)
    return session


def _reloaded():
    saved = io.BytesIO()
    joblib.dump(_edited(_open(), _rules("z", {"kind": "increasing"})).model, saved)
    saved.seek(0)
    return _opened(joblib.load(saved))


def _bound():
    X, y = _rows()
    wider = pd.concat([X, X.iloc[:1].assign(area="S")], ignore_index=True)
    return _opened(_model().bind_levels(wider).fit(X, y))


def _first():
    X, y = _rows()
    X = X.assign(area=X.area.replace({"R": "first"}))
    return _edited(
        _opened(_model().fit(X, y), X, y), [("set_reference", "area", {"level": "first"})]
    )


def _path():
    model = sg.SuperGLM(family="poisson", terms=[sg.s("x", k=6), sg.cat("area")])
    model.fit_path(*_counts(), n_lambda=5)
    return _opened(model, *_counts())


def _lss_case(predictor, **fit):
    X, y = _counts()
    family = sg.NegativeBinomialLS()
    x = sg.s("x", k=6)
    model = sg.SuperLSS(family, family.mean(x, sg.cat("area")), predictor(family, x))
    return open_case(FitCase(model.fit_reml(X, y, **fit), X, y, None, None))


ROUND_TRIPS = {
    "opened": _open,
    "collapse": lambda: _edited(_open(), [("collapse", "area", {"levels": ["P", "Q"]})]),
    "ungroup": lambda: _edited(
        _open(),
        [("collapse", "area", {"levels": ["P", "Q"]})],
        [("ungroup", "area", {"levels": ["P", "Q"]})],
    ),
    "reference": lambda: _edited(_open(), [("set_reference", "area", {"level": "R"})]),
    "special and back": lambda: _edited(
        _open(), [("special", "band", {"levels": ["A"]})], [("on_curve", "band", {"levels": ["A"]})]
    ),
    **{
        f"shaped range of degree {degree}": functools.partial(
            lambda degree: _edited(_open(), [("shape", "x", {"lo": 2, "hi": 5, "degree": degree})]),
            degree,
        )
        for degree in range(4)
    },
    "knots by count": lambda: _edited(
        _open(), [("knots", "x", {"count": 9, "strategy": "uniform"})]
    ),
    "knots by hand, weights and offset": _weighted,
    "basis kind": lambda: _edited(_open(), [("basis", "x", {"kind": "ps"})]),
    "shrinkage": lambda: _edited(_open(), [("basis", "x", {"select": True})]),
    "rule on a stretch": lambda: _edited(_open(), _rules("x", {"kind": "increasing", "lo": 5})),
    "found turn": lambda: _edited(_open(), _rules("x", *FALLS_THEN_RISES)),
    "jump at a found place, kink at a value": lambda: _edited(
        _open(),
        _rules(
            "z",
            {"kind": "increasing"},
            points=[{"kind": "jump", "at": {"find": [3.5, 4.5]}}, {"kind": "kink", "at": 7}],
        ),
    ),
    "cap": lambda: _edited(_open(), _rules("area", CAP)),
    "step limit with per": lambda: _edited(
        _open(), _rules("x", {"kind": "max_step", "bounds": [0.5, 0.5], "per": 1.0})
    ),
    "reaching rule with an interaction": lambda: _with_interaction(
        {"kind": "increasing", "interactions": True}
    ),
    "new levels": lambda: _open().set_unseen("area", "base"),
    "Tweedie re-profiled": lambda: _family(sg.Tweedie(p=1.5), _rows()[1], "p"),
    "negative binomial re-profiled": lambda: _family(
        sg.NegativeBinomial(theta=1.0), _counts()[1], "theta"
    ),
    "fit_reml and a rule": lambda: _edited(
        _opened(_model().fit_reml(*_rows())), _rules("z", {"kind": "increasing"})
    ),
    "a smooth of the offset": _offset_smooth,
    "fit_ncv opened": _poisson_ncv,
    "fit_ncv after one Refit": lambda: _edited(_poisson_ncv(), _rules("z", {"kind": "increasing"})),
    "old features= spelling": lambda: _opened(
        sg.SuperGLM(
            family="gamma",
            spline_penalty=1.0,
            features={"x": sg.Spline(kind="cr", n_knots=6), "area": sg.Categorical()},
            interactions=[("x", "area")],
        ).fit(*_rows())
    ),
    "reloaded from a saved file": _reloaded,
    "levels bound wider than the rows": _bound,
    "a level named first as the base": _first,
    "fit_path": _path,
    "a link not the family's": lambda: _opened(
        sg.SuperGLM(family="gamma", link="identity", terms=[sg.s("x", k=6), sg.cat("area")]).fit(
            *_rows()
        )
    ),
    "SuperLSS opened": lambda: open_case(_lss()),
    "SuperLSS rules on the mean and theta": lambda: _edited(
        open_case(_lss()),
        [
            (
                "rules",
                "theta:x",
                _change({"kind": "increasing"}, {"kind": "cap", "bounds": [0.8, None]}),
            ),
            ("rules", "mean:area", _change(CAP)),
            ("rules", "mean:x", _change(points=[{"kind": "jump", "at": 4}])),
        ],
    ),
    "SuperLSS fit settings and no theta intercept": lambda: _lss_case(
        lambda family, x: family.theta(x, intercept=False), outer="efs", reml_tol=1e-7
    ),
}


def _predictions(model, X, offset):
    if isinstance(model, sg.SuperLSS):
        return np.asarray(model.predict_parameters(X))
    return model.predict(X, offset=offset)


@pytest.mark.parametrize("case", list(ROUND_TRIPS))
def test_the_text_refits_to_the_model_a_refit_gives(case):
    session = ROUND_TRIPS[case]()
    X, y, weights, offset = session._resolve_refit_data(None, None, None, None)
    text = session.export_python()
    run = {"X": X, "y": y, "sample_weight": weights, "offset": offset}
    exec(text, run)

    refit, _ = session._refit_with_drafts({})
    rows = pd.concat([X, X.iloc[:2].assign(area="new")]) if case == "new levels" else X
    offset = None if offset is None else np.r_[offset, offset[:2]][: len(rows)]
    expected = _predictions(refit, rows, offset)
    np.testing.assert_allclose(_predictions(run["model"], rows, offset), expected, rtol=1e-6)
    assert "0x" not in text and "np." not in text and "features=" not in text
    if case == "a level named first as the base":
        assert "# The base of 'area' is its level named 'first'" in text


def _against():
    terms = {"x": sg.s("x", k=8, constraint=C.cap(0.5, 2.0, against=_fit()))}
    return _opened(_model(**terms).fit(*_rows()))


class _Truncated:
    """A SuperLSS fitted on truncated rows, which the editor does not open: its own text."""

    def __init__(self):
        X, y = _rows()
        family = sg.GammaLS()
        model = sg.SuperLSS(family, family.mean(sg.s("x", k=6)), family.scale())
        self.model = model.fit_reml(X, y, truncation=(0.05, None))

    def export_python(self):
        return self.model.to_python()


def _row_offset():
    X, y = _counts()
    family = sg.NegativeBinomialLS()
    model = sg.SuperLSS(
        family, family.mean(sg.s("x", k=6), offset=np.zeros(len(y))), family.theta()
    )
    return open_case(FitCase(model.fit_reml(X, y), X, y, None, None))


def _hand_edit():
    session = _open()
    session.select_indices("x", [0, 1])
    session.shift("x", 0.2)
    return session


def _waiting():
    session = _open()
    session.stage_structural("collapse", "area", {"levels": ["P", "Q"]})
    return session


@pytest.mark.parametrize(
    ("make", "sentence", "runs"),
    [
        (_hand_edit, "Hand edits to x are not in this text", True),
        (
            _waiting,
            "1 change waiting for Refit is not in this text. Refit first to include it.",
            True,
        ),
        (_against, "The cap of 'x' against another curve is not in this text", True),
        (_Truncated, "fitted with truncated or censored rows", False),
        (_row_offset, "The mean predictor's offset holds rows", False),
        (
            lambda: EditorSession.from_model(
                split_case().splice, train_data=split_case().train_data
            ),
            "A splice is not written",
            False,
        ),
    ],
)
def test_what_the_text_cannot_carry_is_named_at_its_head(make, sentence, runs):
    session = make()
    text = session.export_python()
    head = [line for line in text.splitlines() if line.startswith("#")]
    assert any(sentence in line for line in head)
    if runs:
        X, y = _rows()
        exec(text, run := {"X": X, "y": y})
        np.testing.assert_allclose(run["model"].predict(X), session.model.predict(X), rtol=1e-6)


def test_every_built_in_term_class_is_written_as_declared():
    """Each term class's text runs and declares the model again, whose text is the same."""
    x, z, area, band = sg.s("x", k=6), sg.s("z", k=6), sg.cat("area"), sg.cat("band")
    power = sg.term("z", sg.Polynomial(degree=2))
    ordered = sg.term(
        "band", sg.OrderedCategorical(order=list("ABCDE"), basis=sg.Spline(kind="ps", k=5))
    )
    terms = [
        x.kink(at=sg.change_point(within=(2, 8))),
        sg.term("z", sg.Piecewise(breaks=[3.0, 6.0])),
        area,
        sg.re("band", unseen="error"),
        sg.term("x", sg.Numeric()),
        sg.term(
            "x", sg.Spline(kind="cr", k=6, polynomial_ranges=[sg.PolynomialRange(2, 4, degree=1)])
        ),
        sg.offset_smooth(k=5),
        *(sg.s("x", kind=kind, k=6) for kind in ("ps", "bs", "ns", "cr_cardinal")),
    ]
    number, number2 = sg.term("z", sg.Numeric()), sg.term("x", sg.Numeric())
    power2 = sg.term("x", sg.Polynomial(powers=[1, 3]))
    pairs = [
        [x, area, sg.interaction(x.below(5), area, constraint=C.cap(0.8, 1.25))],
        [x, z, sg.interaction(x, z)],
        [x, z, sg.ti("x", "z", n_knots=(4, 4))],
        [area, band, sg.interaction(area, band)],
        [power, area, sg.interaction(power, area)],
        [ordered, area, sg.interaction(ordered, area)],
        [number, area, sg.interaction(number, area)],
        [number, number2, sg.interaction(number, number2)],
        [power, power2, sg.interaction(power, power2)],
        [sg.interaction(sg.FactorSmooth("x", group="area", k=5))],
    ]
    for declared in [[term] for term in terms] + pairs:
        model = sg.SuperGLM(family="gamma", terms=declared)
        text = model.to_python()
        exec(text.rsplit("\nmodel.fit", 1)[0], run := {})  # declared, not fitted
        assert run["model"].to_python() == text, text
        assert ("model.fit_reml(" in text) == ("sg.re(" in text or "FactorSmooth" in text)
        assert {type(spec) for spec in run["model"]._specs.values()} == {
            type(spec) for spec in model._specs.values()
        }


def test_history_shows_each_structural_change_as_its_term_python():
    session = _open()
    session.stage_structural("collapse", "area", {"levels": ["P", "Q"]})
    session.stage_structural("rules", "x", _change(*FALLS_THEN_RISES))
    blocks = [step["params"]["python"] for step in pending_payload(session)]
    assert blocks[1].startswith("C = sg.Constraint.fit\nplace1 = sg.change_point(within=(2, 8))")
    for block, term in zip(blocks, ["area", "x"], strict=True):
        exec(block, run := {"sg": sg})
        assert type(run[term]._spec) is type(session.pending[0 if term == "area" else 1].draft_spec)
