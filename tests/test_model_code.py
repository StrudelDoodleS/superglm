"""A model as Python: run on the rows a Refit reads, the text fits the model a Refit gives."""

import ast
import functools
import inspect
import io

import joblib
import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.editor import EditorSession
from superglm.editor.payloads import pending_payload, timeline_payload
from superglm.editor.persistence import edited_model_for_export
from tests._lss_editor_fixtures import FitCase, open_case
from tests._splice_editor_cases import split_case
from tests.test_editor_rules import CAP, FALLS_THEN_RISES, _change, _fit, _lss, _model, _open, _rows

C = sg.Constraint.fit


_rows, _fit, _open, _lss = (functools.partial(f, n=450) for f in (_rows, _fit, _open, _lss))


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


@functools.cache
def _poisson_ncv_model():
    X, y = _counts()
    # A smoothing held at a value: its fitted key ("x:wiggle") is not the one a fit takes.
    held = sg.s("x", k=6, lambda_policy=sg.LambdaPolicy.fixed(3))
    basis = sg.Spline(k=5, lambda_policy=sg.LambdaPolicy.fixed(3))
    band = sg.term("band", sg.OrderedCategorical(order=list("ABCDE"), basis=basis))
    model = sg.SuperGLM(family="poisson", terms=[held, sg.s("z", k=6), sg.cat("area"), band])
    return model.fit_ncv(X, y)


def _poisson_ncv():
    X, y = _counts()
    return _opened(_poisson_ncv_model(), X, y)


def _on(*rounds, session=_open):
    """A case: ``session()`` with ``rounds`` of changes staged and refitted."""
    return lambda: _edited(session(), *rounds)


def _with_interaction():
    x, area = sg.s("x", k=8), sg.cat("area")
    model = sg.SuperGLM(
        family="gamma", spline_penalty=1.0, terms=[x, area, sg.interaction(x, area)]
    )
    return _opened(model.fit(*_rows()))


def _weighted():
    X, y = _rows()
    w, offset = np.linspace(0.5, 2.0, len(y)), np.log(np.linspace(0.8, 1.2, len(y)))
    return _opened(_model().fit(X, y, sample_weight=w, offset=offset), X, y, w, offset)


@functools.cache
def _offset_smooth_model():
    X, y = _rows()
    offset = np.log(np.linspace(0.8, 1.2, len(y)))
    model = sg.SuperGLM(family="gamma", terms=[sg.s("x", k=6), sg.offset_smooth(k=5)])
    return model.fit(X, y, offset=offset), offset


def _offset_smooth():
    X, y = _rows()
    model, offset = _offset_smooth_model()
    return _opened(model, X, y, None, offset)


def _profiled(family, y, parameter):
    X = _rows()[0]
    model = sg.SuperGLM(family=family, terms=[sg.s("x", k=6), sg.cat("area")]).fit(X, y)
    session = _opened(model, X, y)
    session.reprofile_distribution(parameter)
    return session


def _saved(model):
    """``model`` written to a file and read back."""
    saved = io.BytesIO()
    joblib.dump(model, saved)
    saved.seek(0)
    return joblib.load(saved)


def _reloaded():
    return _opened(_saved(_edited(_open(), _rules("z", INCREASING)).model))


def _rescored():
    """A copy scored with weights and an offset, opened without rows: a Refit reads its own."""
    X, y = _rows()
    w, offset = np.linspace(0.5, 2.0, len(y)), np.log(np.linspace(0.8, 1.2, len(y)))
    return EditorSession.from_model(_open().to_model(X=X, y=y, sample_weight=w, offset=offset))


def _bound():
    X, y = _rows()
    # Q, the most exposed level of the wider rows and not of the fit's, is the base.
    wider = pd.concat([X, X.iloc[:101].assign(area=["S"] + ["Q"] * 100)], ignore_index=True)
    model = _model(area=sg.cat("area", constraint=C.cap(0.8, 1.25)))
    return _opened(model.bind_levels(wider, sample_weight=np.ones(len(wider))).fit(X, y))


def _first(column="area", level="R"):
    X, y = _rows()
    X = X.assign(**{column: X[column].replace({level: "first"})})
    order = ["first" if band == level else band for band in "ABCDE"]
    band = sg.term("band", sg.OrderedCategorical(order=order, basis=sg.Spline(kind="ps", k=6)))
    return _opened(_model(band=band).fit(X, y), X, y)


def _integer_bands():
    X, y = _rows()
    X = X.assign(band=X.band.map("ABCDE".index))
    grouped = sg.collapse_levels(X.band, groups={"1-2": ["1", "2"]})
    band = sg.OrderedCategorical(order=list(range(5)), basis=sg.Spline(k=6), grouping=grouped)
    return _opened(_model(band=sg.term("band", band)).fit(X, y), X, y)


def _named_factor_smooth():
    X, y = _rows()
    family = sg.GammaLS()
    smooths = sg.interaction(sg.FactorSmooth("x", group="area", k=5), name="fs")
    held = {"mean:fs#wiggle": 2.0, "mean:fs#null_0": 1.0, "mean:fs#null_1": 1.0}
    model = sg.SuperLSS(family, family.mean(smooths), family.scale()).fit(X, y, lambdas=held)
    return open_case(FitCase(model, X, y, None, None))


def _tweedie():
    X, y = _rows()
    family = sg.TweedieLSS()
    model = sg.SuperLSS(family, family.mu(sg.s("x", k=6)), family.phi(), family.p())
    return open_case(FitCase(model.fit_reml(X, y), X, y, None, None))


def _hurdle():
    X, y = _counts()
    family = sg.Hurdle(sg.GammaLS(), parametrisation="base")
    zero = family.zero(sg.cat("area"), link="cloglog")
    model = sg.SuperLSS(family, family.mean(sg.s("x", k=6)), family.scale(), zero)
    return open_case(FitCase(model.fit_reml(X, y), X, y, None, None))


def _tied():
    X, y = _counts()
    family = sg.ZIP(tied=True)
    model = sg.SuperLSS(family, family.mean(sg.s("x", k=6), sg.cat("area")))
    return open_case(FitCase(model.fit_reml(X, y), X, y, None, None))


def _path():
    model = sg.SuperGLM(family="poisson", terms=[sg.s("x", k=6), sg.cat("area")])
    model.fit_path(*_counts(), n_lambda=5)
    return _opened(model, *_counts())


def _old_spelling():
    features = {"x": sg.Spline(kind="cr", n_knots=6), "area": sg.Categorical()}
    model = sg.SuperGLM(family="gamma", features=features, interactions=[("x", "area")])
    return _opened(model.fit(*_rows()))


def _identity():
    model = sg.SuperGLM(family="gamma", link="identity", terms=[sg.s("x", k=6), sg.cat("area")])
    return _opened(model.fit(*_rows()))


def _lss_settings():
    X, y = _counts()
    family, x = sg.NegativeBinomialLS(), sg.s("x", k=6)
    model = sg.SuperLSS(family, family.mean(x, sg.cat("area")), family.theta(x, intercept=False))
    # A setting recorded as given, a numpy number included.
    fitted = model.fit_reml(X, y, outer="efs", reml_tol=np.float64(1e-7))
    return open_case(FitCase(fitted, X, y, None, None))


INCREASING = {"kind": "increasing"}
PQ = {"levels": ["P", "Q"]}
POINTS = [{"kind": "jump", "at": {"find": [3.5, 4.5]}}, {"kind": "kink", "at": 7}]
ROUND_TRIPS = {
    "opened": _open,
    "collapse": _on([("collapse", "area", PQ)]),
    "reference": _on([("set_reference", "area", {"level": "R"})]),
    "special": _on([("special", "band", {"levels": ["A"]})]),
    "shaped range": _on([("shape", "x", {"lo": 2, "hi": 5, "degree": 1})]),
    "shaped range of an ordered term": _on(
        [("shape", "band", {"lo": "B", "hi": "D", "degree": 0})]
    ),
    "grouped integer bands": _integer_bands,
    "knots by count": _on([("knots", "x", {"count": 9, "strategy": "uniform"})]),
    "knots by hand, weights and offset": _on(
        [("knots", "x", {"positions": [2, 4, 6, 8]})], session=_weighted
    ),
    "basis kind": _on([("basis", "x", {"kind": "ps"})]),
    "shrinkage": _on([("basis", "x", {"select": True})]),
    "rule on a stretch": _on(_rules("x", {"kind": "increasing", "lo": 5})),
    "found turn": _on(_rules("x", *FALLS_THEN_RISES)),
    "jump at a found place, kink at a value": _on(_rules("z", INCREASING, points=POINTS)),
    "cap": _on(_rules("area", CAP)),
    "step limit with per": _on(_rules("x", {"kind": "max_step", "bounds": [0.5, 0.5], "per": 1.0})),
    "reaching rule with an interaction": _on(
        _rules("x", {"kind": "increasing", "interactions": True}), session=_with_interaction
    ),
    "new levels": lambda: _open().set_unseen("area", "base"),
    "Tweedie re-profiled": lambda: _profiled(sg.Tweedie(p=1.5), _rows()[1], "p"),
    "negative binomial re-profiled": lambda: _profiled(
        sg.NegativeBinomial(theta=1.0), _counts()[1], "theta"
    ),
    "fit_reml and a rule": _on(
        _rules("z", INCREASING), session=lambda: _opened(_model().fit_reml(*_rows()))
    ),
    "a smooth of the offset": _offset_smooth,
    "a jump on the smooth of the offset": _on(
        _rules(sg.OFFSET, points=[{"kind": "jump", "at": 0.0}]), session=_offset_smooth
    ),
    "fit_ncv opened": _poisson_ncv,
    "fit_ncv after one Refit": _on(_rules("z", INCREASING), session=_poisson_ncv),
    "old features= spelling": _old_spelling,
    "reloaded from a saved file": _reloaded,
    "a copy scored with weights and an offset": _rescored,
    "levels bound wider than the rows": _bound,
    "a level named first as the base": _on(
        [("set_reference", "area", {"level": "first"})], session=_first
    ),
    "an ordered level named first as the base": _on(
        [("set_reference", "band", {"level": "first"})], session=lambda: _first("band", "C")
    ),
    "fit_path": _path,
    "a link not the family's": _identity,
    "SuperLSS opened": lambda: open_case(_lss()),
    "SuperLSS rules on the mean and theta": _on(
        [
            ("rules", "theta:x", _change(INCREASING, {"kind": "cap", "bounds": [0.8, None]})),
            ("rules", "mean:area", _change(CAP)),
            ("rules", "mean:x", _change(points=[{"kind": "jump", "at": 4}])),
        ],
        session=lambda: open_case(_lss()),
    ),
    "SuperLSS fit settings and no theta intercept": _lss_settings,
    "SuperLSS named factor smooth at held smoothing": _named_factor_smooth,
    "TweedieLSS": _tweedie,
    "a law that wraps another": _hurdle,
    "a law with omitted default constants": _tied,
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
    # A level the rows lack: refused, sent to the base, or known though empty.
    new = {"new levels": "new", "levels bound wider than the rows": "S"}.get(case)
    rows = X if new is None else pd.concat([X, X.iloc[:2].assign(area=new)])
    offset = None if offset is None else np.r_[offset, offset[:2]][: len(rows)]
    expected = _predictions(refit, rows, offset)
    np.testing.assert_allclose(_predictions(run["model"], rows, offset), expected, rtol=1e-6)
    assert "0x" not in text and "np." not in text and "features=" not in text
    if "level named first" in case:
        term = "band" if "ordered" in case else "area"
        head = f"# The base of {term!r} is its level named 'first', which base= reads as a rule"
        assert head in text and "predictions can differ" in text


# Every argument of each fit call: what the user typed, what the text writes in its place where
# that differs, and the arguments the text leaves out besides the rows' data.
_DATA = {"self", "X", "y", "sample_weight", "offset", "progress_callback"}
_REML = (
    "max_reml_iter=2, reml_tol=0.001, pirls_tol=1e-08, max_pirls_iter=50, "
    "lambda2_init={'x': 3.0, 'grade': 2.0}, interaction_mode='fast_candidate', verbose=True, "
    "w_correction_order=2, compare_free_levels=grade"
)
_EFS = (
    "max_reml_iter=3, reml_tol=0.0001, max_log_step=2.0, max_lambda=100000.0, "
    "initial_lambda=2.0, max_inner_iter=60, inner_tol=1e-08, lambdas={'mean:x#wiggle': 2.0}, "
    "retain_rows=False, acceleration='multisecant', acceleration_history=4, "
    "acceleration_max_amplification=6.0, practical_reml=False, retain_history_rows=True, "
    "practical_reml_parameter_tol=0.01, reml_plateau_tol=1e-06, outer='efs', "
    "compare_free_levels=(family.mean, grade)"
)
CALLS = {
    "SuperGLM.fit": (
        "tol=0.001, max_iter=3, convergence='coefficients', record_diagnostics=True, "
        "compare_free_levels=True",
        None,
        set(),
    ),
    # A deprecated argument that does nothing.
    "SuperGLM.fit_reml": (_REML, None, {"runtime_validation"}),
    # The text holds the smoothing the search chose, fitted by ``fit``.
    "SuperGLM.fit_ncv": (
        "max_ncv_iter=2, ncv_tol=0.01, pirls_tol=1e-09, max_pirls_iter=50, lambda2_init={'x': 3.0}",
        "model.fit(X, y, tol=1e-09, max_iter=50)",
        {"groups", "cv", "neighbours"},
    ),
    # Bounded rows are named at the head.
    "SuperLSS.fit": (
        "lambdas={'mean:x#wiggle': 2.0, 'mean:band#wiggle': 1.0, 'mean:grade#wiggle': 1.0}, "
        "max_inner_iter=60, inner_tol=0.001, retain_rows=False, "
        "compare_free_levels=(family.mean, grade)",
        None,
        {"truncation", "censored"},
    ),
    # ``method`` has one value.
    "SuperLSS.fit_reml": (_EFS, None, {"truncation", "censored", "method", "phase_recorder"}),
}


def _declared_for(kind):
    """The rows, and the unfitted model of ``kind`` with the names its fit call reads."""
    X, y = _rows(n=800)
    X = X.assign(grade=np.random.default_rng(5).choice(list("LMNOP"), len(X)))
    y = np.round(y)
    basis = sg.Spline(kind="ps", k=5)
    x = sg.s("x", k=8)
    band = sg.term("band", sg.OrderedCategorical(order=list("ABCDE"), basis=basis))
    grade = sg.term("grade", sg.OrderedCategorical(order=list("LMNOP"), basis=basis))
    family = sg.NegativeBinomialLS()
    if kind == "SuperGLM":
        model = sg.SuperGLM(family="poisson", spline_penalty=1.0, terms=[x, band, grade])
    else:
        model = sg.SuperLSS(family, family.mean(x, band, grade), family.theta())
    return {"X": X, "y": y, "model": model, "grade": grade, "family": family}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("call", list(CALLS))
def test_every_argument_of_the_fit_call_is_written(call):
    """A new argument of a fit fails here until ``CALLS`` types it or names it as left out."""
    given, written, left_out = CALLS[call]
    kind, method = call.split(".")
    typed = f"model.{method}(X, y, {given})"
    keywords = [keyword.arg for keyword in ast.parse(typed).body[0].value.keywords]
    signature = inspect.signature(getattr(getattr(sg, kind), method)).parameters
    assert [name for name in signature if name not in _DATA | left_out] == keywords

    names = _declared_for(kind)
    model = eval(typed, names)
    text = model.to_python()
    assert text.splitlines()[-1] == (written or typed)
    exec(text, run := {"X": names["X"], "y": names["y"]})
    # A held-out search's last fit starts from the search's, so it stops a little elsewhere.
    np.testing.assert_allclose(run["model"].predict(names["X"]), model.predict(names["X"]), 1e-6)
    if model.free_levels_model_ is not None:  # fitted by the same call, less the freed smoothing
        beside = typed.replace(", 'mean:grade#wiggle': 1.0", "").replace(", 'grade': 2.0", "")
        beside = beside.rsplit(", compare", 1)[0] + ")"
        assert model.free_levels_model_.to_python().splitlines()[-1] == beside


def test_the_text_of_a_profiled_fit_writes_the_budget_of_its_refit():
    """to_python() preserves the REML iteration budget passed to estimate_theta."""
    X, y = _counts()
    model = sg.SuperGLM(family=sg.NegativeBinomial(theta=1.0), terms=[sg.s("x", k=6)])
    model.estimate_theta(X, y, fit_mode="reml", max_reml_iter=40)
    assert model.to_python().splitlines()[-1] == "model.fit_reml(X, y, max_reml_iter=40)"


@pytest.mark.parametrize("method", ["fit", "fit_reml", "fit_ncv", "estimate_theta"])
def test_the_text_says_that_an_older_file_does_not_record_its_fit_call(method):
    """Older saved models lacking recorded fit arguments emit a single header comment noting the fit call defaults."""
    X, y = _counts()
    family = sg.NegativeBinomial(theta=1.0) if method == "estimate_theta" else "poisson"
    model = sg.SuperGLM(family=family, terms=[sg.s("x", k=6)])
    getattr(model, method)(X, y)
    text, older = model.to_python().splitlines(), _saved(model)
    older._last_fit_meta.pop("arguments", None)  # as 0.45.0 saved it
    (line,) = set(older.to_python().splitlines()) - set(text)
    assert line.startswith("# ") and "fit call" in line


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("method", "given", "replayed"),
    [
        ("fit", "tol=0.01, max_iter=2", "fit(X, y, tol=0.01, max_iter=2)"),
        (
            "fit_reml",
            "max_reml_iter=1, reml_tol=0.01",
            "fit_reml(X, y, max_reml_iter=1, reml_tol=0.01)",
        ),
        (
            "fit_ncv",
            "max_ncv_iter=2, pirls_tol=1e-09, max_pirls_iter=60",
            "fit(X, y, tol=1e-09, max_iter=60)",
        ),
    ],
)
def test_a_refit_with_no_changes_takes_the_arguments_of_the_fit_call(method, given, replayed):
    """What the editor's Refit fits is the opened model, stopped where its own call stopped."""
    X, y = _counts()
    model = sg.SuperGLM(family="poisson", terms=[sg.s("x", k=6), sg.cat("area")])
    getattr(model, method)(X, y, **eval(f"dict({given})"))
    refit, _ = _opened(model, X, y)._refit_with_drafts({})
    np.testing.assert_allclose(refit.predict(X), model.predict(X), rtol=1e-6)
    assert refit.to_python().splitlines()[-1] == f"model.{replayed}"


def _against():
    terms = {"x": sg.s("x", k=8, constraint=C.cap(0.5, 2.0, against=_fit()))}
    return _opened(_model(**terms).fit(*_rows()))


class _Direct:
    """A model the editor does not open, written by its own ``to_python``."""

    def __init__(self, model):
        self.model = model

    def export_python(self):
        return self.model.to_python()


@functools.cache
def _truncated():
    """A SuperLSS fitted on truncated rows, with the rows of one area weighted 0."""
    X, y = _rows()
    family = sg.GammaLS()
    model = sg.SuperLSS(family, family.mean(sg.s("x", k=6)), family.scale())
    mask = (X.area != "R").to_numpy(float)
    return _Direct(model.fit_reml(X, y, sample_weight=mask, truncation=(0.05, None)))


def _row_offset():
    X = _rows()[0]
    family = sg.DirichletLSS(("loss", "expense", "profit"))
    alphas = [family.alpha("loss", "x", offset=np.zeros(len(X))), family.alpha("expense")]
    model = sg.SuperLSS(family, *alphas, family.alpha("profit"))
    shares = np.random.default_rng(0).dirichlet([3, 5, 2], size=len(X))
    return _Direct(model.fit(X, shares))


def _released():
    X, y = _rows()
    w, offset = np.linspace(0.5, 2.0, len(y)), np.log(np.linspace(0.8, 1.2, len(y)))
    model = sg.SuperGLM(family="gamma", terms=[sg.s("x", k=6)], retain_fit_state=False)
    return EditorSession.from_model(model.fit(X, y, sample_weight=w, offset=offset))


def _custom():
    terms = {"x": type("Unexported", (sg.Numeric,), {})(), "area": sg.Categorical()}
    return _Direct(sg.SuperGLM(family="gamma", features=terms, interactions=[("x", "area")]))


def _hand_edit(session=None, terms=("x",)):
    session = session or _open()
    for term in terms:
        session.select_indices(term, [0, 1])
        session.shift(term, 0.2)
    return session


def _saved_edit():
    return _opened(_saved(edited_model_for_export(_hand_edit())))


def _labels():
    X, y = _rows()
    X = X.rename(columns={"x": 7, "z": "driver\nage"})
    model = sg.SuperGLM(family="gamma", terms=[sg.s(7, k=6), sg.s("driver\nage", k=6)])
    return _hand_edit(_opened(model.fit(X, y), X, y), terms=(7, "driver\nage"))


def _ranges_after_a_jump():
    shape = sg.FeatureStructure(kind="spline", ranges=[sg.PolynomialRange(2, 4, degree=0)])
    model = sg.SuperGLM(family="gamma", terms=[sg.s("x", k=7).jump(at=6.5)])
    return _Direct(sg.Structure({"x": shape}).apply(model))


def _waiting():
    session = _open()
    session.stage_structural("collapse", "area", PQ)
    return session


def _splice():
    case = split_case()
    return EditorSession.from_model(case.splice, train_data=case.train_data)


@pytest.mark.parametrize(
    ("make", "sentence", "runs"),
    [
        (_hand_edit, "Hand edits to 'x' are not in this text", True),
        (_saved_edit, "Hand edits to 'x' are not in this text", False),
        (_labels, "Hand edits to 7, 'driver\\nage' are not in this text", False),
        (
            lambda: _Direct(_hand_edit(open_case(_lss()), terms=("mean:x",)).to_model()),
            "Hand edits to 'mean:x' are not in this text",
            False,
        ),
        (_ranges_after_a_jump, "The jump or kink of 'x' is not in this text", False),
        (
            _waiting,
            "1 change waiting for Refit is not in this text. Refit first to include it.",
            True,
        ),
        (_against, "The cap of 'x' against another curve is not in this text", True),
        (_truncated, "fitted with truncated or censored rows", False),
        (_truncated, "X, y and sample_weight hold the data", False),
        (_released, "X, y, sample_weight and offset hold the data", False),
        (_row_offset, "add them to its declaration as sg.offset(...)", False),
        (lambda: _Direct(sg.SuperGLM(family="gamma", splines=["x"])), "declares none", False),
        (_custom, "Term 'x' is a kind the text cannot write yet", False),
        (_splice, "A splice is not written", False),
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
    """Each term class's text declares a model whose text is the same and which fits alike."""
    x, z, area, band = sg.s("x", k=6), sg.s("z", k=6), sg.cat("area"), sg.cat("band")
    power = sg.term("z", sg.Polynomial(degree=2))
    ordered = sg.term(
        "band", sg.OrderedCategorical(order=list("ABCDE"), basis=sg.Spline(kind="ps", k=5))
    )
    terms = [
        x.kink(at=sg.change_point(within=(2, 8))),
        sg.s("x", k=6, lambda_policy=sg.LambdaPolicy.fixed(2)),
        *(
            sg.term("band", sg.OrderedCategorical(order=list("ABCDE"), basis=basis))
            for basis in (sg.Polynomial(degree=2), sg.Piecewise(breaks=["C"]))
        ),
        sg.term(sg.OFFSET, sg.Spline(k=5)),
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
    X, y = _rows(n=160)
    offset = np.log(np.linspace(0.8, 1.2, len(y)))
    for declared in [[term] for term in terms] + pairs:
        model = sg.SuperGLM(family="gamma", terms=declared)
        text = model.to_python()
        exec(text.rsplit("\nmodel.fit", 1)[0], run := {})  # declared, not yet fitted
        assert run["model"].to_python() == text, text
        assert ("offset=offset" in text) == ("offset_smooth" in text)
        method = "fit_reml" if "model.fit_reml(" in text else "fit"
        held = ("sg.re(", "FactorSmooth", "lambda_policy")
        assert (method == "fit_reml") == any(word in text for word in held)
        fits = [getattr(m, method)(X, y, offset=offset) for m in (model, run["model"])]
        np.testing.assert_allclose(*(m.predict(X, offset=offset) for m in fits), rtol=1e-6)


def test_history_shows_each_structural_change_as_its_term_python():
    session = _open()
    session.stage_structural("collapse", "area", PQ)
    session.stage_structural("rules", "x", _change(*FALLS_THEN_RISES))
    blocks = [step["params"]["python"] for step in pending_payload(session)]
    assert blocks[1].startswith("C = sg.Constraint.fit\nplace1 = sg.change_point(within=(2, 8))")
    for block, step in zip(blocks, session.pending, strict=True):
        exec(block, run := {"sg": sg})
        assert type(run[step.term]._spec) is type(step.draft_spec)
    session = _open()
    session.replace_with_knots("x", {"count": 6, "strategy": "uniform"})  # refitted at once
    (step,) = [step for step in timeline_payload(session) if step["kind"] == "structural"]
    assert step["params"]["python"] == "x = sg.s('x', kind='cr', n_knots=6)"


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    ("given", "drafts", "asked", "replayed"),
    [
        ({"max_reml_iter": 1}, {}, {"max_reml_iter": 40}, 40),
        ({"max_reml_iter": 15, "lambda2_init": {"x": 3.0}}, {"x": sg.Numeric()}, {}, 15),
    ],
    ids=["the analyst's own", "a smoothing that is gone"],
)
def test_a_refit_replays_only_the_arguments_that_still_apply(given, drafts, asked, replayed):
    """Editor refit lets explicit overrides win and never carries lambda2_init (a starting value only)."""
    X, y = _counts()
    model = sg.SuperGLM(family="poisson", terms=[sg.s("x", k=6), sg.cat("area")])
    refit, _ = _opened(model.fit_reml(X, y, **given), X, y)._refit_with_drafts(drafts, **asked)
    said = f"model.fit_reml(X, y, max_reml_iter={replayed})"
    assert refit.to_python().splitlines()[-1] == said


@pytest.mark.parametrize("unit", ["ns", "us", "D"])
def test_a_date_is_written_as_a_date(unit):
    """Emit ``pd.Timestamp`` literals in ``to_python()`` for date breaks and declared date levels across units.

    If this fails, exported scripts write integers for nanosecond dates and either fail to run or
    produce wrong predictions.
    """
    days = np.array(["2023-01-01", "2024-01-01", "2025-01-01"], dtype=f"datetime64[{unit}]")
    X = pd.DataFrame({"date": np.tile(days, 200)})
    y = np.column_stack([np.arange(200) < k for k in (24, 55, 33)]).ravel().astype(float)
    for term in (sg.term("date", sg.Piecewise([days[1]])), sg.cat("date", levels=X["date"])):
        text = sg.SuperGLM(terms=[term]).fit(X, y).to_python()
        exec(text, run := {"X": X, "y": y})
        np.testing.assert_allclose(run["model"].predict(X[:3]), y.reshape(-1, 3).mean(0), rtol=1e-6)
        assert run["model"].to_python() == text
