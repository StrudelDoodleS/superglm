"""A splice rebuilt from hand-edited pieces: the editor's copy of a fitted splice.

Each edited law is checked against SciPy rebuilt from the edited pieces' own
parameters; the fitted share above the threshold against SciPy from the opened
pieces with the edit applied by hand.
"""

from __future__ import annotations

import copy
import decimal
import pickle
import warnings
from datetime import date, datetime

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, special, stats

import superglm as sg
from superglm.distributional.splice import MOVES, _Record, _restore_splice
from superglm.editor.apply import apply_edits_to_model_copy_with_data, model_for_split_scoring
from superglm.editor.terms import term_from_inference
from superglm.links import PowerLink

U = 100.0
REL = 1e-10
BODY_MEAN = np.log(1.1)
TAIL_SCALE = np.log(1.3)
EXCEEDANCE_B = 0.3


def _sample(n=2000):
    rng = np.random.default_rng(5)
    g = rng.choice(np.array(list("ABC")), n)
    X = pd.DataFrame({"g": pd.Categorical(g)})
    level = (g == "B") * 0.3 - (g == "C") * 0.2
    y = stats.gamma.ppf(
        rng.random(n) * stats.gamma.cdf(U, 2, scale=20), 2, scale=20 * np.exp(level)
    )
    large = rng.random(n) < 0.2 + 0.1 * (g == "B")
    excess = stats.genpareto.rvs(0.2, scale=30, size=large.sum(), random_state=rng)
    y[large] = U + excess * np.exp(level[large])
    counts = rng.integers(0, 3, n).astype(float)
    counts[:2] = 1.0
    return X, y, counts


@pytest.fixture(scope="module")
def data():
    return _sample()


def _splice(method, data):
    X, y, counts = data
    return sg.Splice(sg.GammaLS(), threshold=U, terms=[sg.cat("g")], method=method).fit(
        X, y, counts
    )


@pytest.fixture(scope="module")
def split(data):
    return _splice("split", data)


@pytest.fixture(scope="module")
def layer(data):
    return _splice("layer", data)


def _shifted(model, name, shift, term):
    coefficients = np.fromiter(model.coef_.values(), dtype=np.float64)
    coefficients[list(model.coef_).index(name)] += shift
    return model._with_revised_coefficients(coefficients, edited_terms=[term])


def _edited_body(splice):
    return _shifted(splice.body_, "mean:(intercept)", BODY_MEAN, "mean:g")


def _edited_tail(splice):
    return _shifted(splice.tail_, "scale:(intercept)", TAIL_SCALE, "scale:g")


def _edited_exceedance(splice, data):
    """The exceedance with level B moved by ``EXCEEDANCE_B``, as the editor writes it."""
    X, y, counts = data
    model = splice.exceedance_
    term = term_from_inference(model.term_inference("g"))
    term.edited_log_effect = term.edited_log_effect + EXCEEDANCE_B * (np.array(term.levels) == "B")
    rows = counts > 0
    return apply_edits_to_model_copy_with_data(
        model,
        {"g": term},
        X=X[rows],
        y=(y[rows] > U).astype(float),
        sample_weight=counts[rows],
    )


def _pieces(splice, data, edit):
    return {
        "body": lambda: {"body": _edited_body(splice)},
        "tail": lambda: {"tail": _edited_tail(splice)},
        "exceedance": lambda: {"exceedance": _edited_exceedance(splice, data)},
        "all": lambda: {
            "body": _edited_body(splice),
            "tail": _edited_tail(splice),
            **(
                {"exceedance": _edited_exceedance(splice, data)} if splice.method == "split" else {}
            ),
        },
    }[edit]()


class _ScipyLaw:
    """One row's spliced law, rebuilt with SciPy from the pieces' parameters."""

    def __init__(self, method, mean, cv, tail_scale, tail_shape, chance):
        k = 1.0 / cv**2
        self.body = stats.gamma(k, scale=mean / k)
        self.tail = stats.genpareto(tail_shape, scale=tail_scale)
        self.method = method
        self.q = self.body.sf(U) if method == "layer" else chance

    def pdf(self, y):
        if y > U:
            return self.q * self.tail.pdf(y - U)
        if self.method == "layer":
            return self.body.pdf(y)
        return (1 - self.q) * self.body.pdf(y) / self.body.cdf(U)

    def survival(self, y):
        if y > U:
            return self.q * self.tail.sf(y - U)
        if self.method == "layer":
            return self.body.sf(y)
        return 1 - (1 - self.q) * self.body.cdf(y) / self.body.cdf(U)

    def quantile(self, p):
        if p > 1 - self.q:
            return U + self.tail.ppf(1 - (1 - p) / self.q)
        if self.method == "layer":
            return self.body.ppf(p)
        return self.body.ppf(p / (1 - self.q) * self.body.cdf(U))

    def layer(self, a, w):
        cuts = [a, *([U] if a < U < a + w else []), a + w]
        return sum(
            integrate.quad(self.survival, lo, hi, epsabs=0.0, epsrel=1e-13, limit=200)[0]
            for lo, hi in zip(cuts, cuts[1:], strict=False)
        )


def _scipy_laws(splice, X):
    body = splice.body_.predict_parameters(X)
    tail = splice.tail_.predict_parameters(X)
    chance = splice.exceedance_.predict(X) if splice.method == "split" else np.full(len(X), np.nan)
    return [
        _ScipyLaw(splice.method, *body.iloc[i], *tail.iloc[i], chance[i]) for i in range(len(X))
    ]


def _answers(splice, X):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return {
            "pdf": [splice.predict_pdf(X, y) for y in (0.5 * U, 0.95 * U, 1.2 * U, 3 * U)],
            "survival": [
                splice.predict_survival(X, y) for y in (0.5 * U, 0.95 * U, 1.2 * U, 3 * U)
            ],
            "quantile": [splice.predict_quantile(X, p) for p in (0.1, 0.5, 0.9, 0.99)],
            "layer": [splice.predict_layer(X, a, w) for a, w in ((0.5 * U, U), (1.5 * U, 2 * U))],
            "mean": [splice.predict(X)],
        }


def _references(laws):
    return {
        "pdf": [[law.pdf(y) for law in laws] for y in (0.5 * U, 0.95 * U, 1.2 * U, 3 * U)],
        "survival": [
            [law.survival(y) for law in laws] for y in (0.5 * U, 0.95 * U, 1.2 * U, 3 * U)
        ],
        "quantile": [[law.quantile(p) for law in laws] for p in (0.1, 0.5, 0.9, 0.99)],
        "layer": [[law.layer(a, w) for law in laws] for a, w in ((0.5 * U, U), (1.5 * U, 2 * U))],
    }


@pytest.mark.parametrize(
    ("method", "edit"),
    [
        ("split", "body"),
        ("split", "tail"),
        ("split", "exceedance"),
        ("split", "all"),
        ("layer", "body"),
        ("layer", "tail"),
        ("layer", "all"),
    ],
)
def test_the_edited_law_is_the_edited_pieces_law(method, edit, split, layer, data):
    """A6: each row's law is SciPy's, rebuilt from the edited pieces; the opened splice holds."""
    opened = split if method == "split" else layer
    X, _, counts = data
    rows = X.iloc[:: len(X) // 12].reset_index(drop=True)
    before = _answers(opened, rows)
    pieces = _pieces(opened, data, edit)

    edited = opened._with_edited_pieces(X, counts, **pieces)

    for role in ("body", "tail", "exceedance"):
        expected = pieces.get(role, getattr(opened, f"{role}_"))
        assert getattr(edited, f"{role}_") is expected
    answers = _answers(edited, rows)
    for name, reference in _references(_scipy_laws(edited, rows)).items():
        np.testing.assert_allclose(np.array(answers[name]), np.array(reference), rtol=REL)
    assert not np.array_equal(answers["mean"][0], before["mean"][0])
    after = _answers(opened, rows)
    for name in before:
        np.testing.assert_array_equal(np.array(after[name]), np.array(before[name]))


def test_layer_share_follows_a_body_edit(layer, data):
    """A5: Mean x 1.1 on every body row moves the share above, read from the body."""
    X, _, counts = data
    edited = layer._with_edited_pieces(X, counts, body=_edited_body(layer))

    rows = counts > 0
    parameters = layer.body_.predict_parameters(X[rows])
    k = 1.0 / parameters["scale"].to_numpy() ** 2
    mean = 1.1 * parameters["mean"].to_numpy()
    q = stats.gamma.sf(U, k, scale=mean / k)
    expected = counts[rows] @ q / counts[rows].sum()
    share = edited.summary(X_train=X).fitted_share
    assert share == pytest.approx(expected, rel=REL)
    assert share > layer.summary(X_train=X).fitted_share
    assert edited.summary(X_train=X).observed_share == layer.summary(X_train=X).observed_share


def test_split_share_follows_the_exceedance_not_the_body(split, data):
    """A5: in the split method only an edit of the chance above moves the share."""
    X, _, counts = data
    opened_share = split.summary(X_train=X).fitted_share
    body_only = split._with_edited_pieces(X, counts, body=_edited_body(split))
    assert body_only.summary(X_train=X).fitted_share == pytest.approx(opened_share, rel=1e-12)

    edited = split._with_edited_pieces(X, counts, exceedance=_edited_exceedance(split, data))
    rows = counts > 0
    eta = special.logit(split.exceedance_.predict(X[rows]))
    q = special.expit(eta + EXCEEDANCE_B * (X["g"][rows] == "B").to_numpy())
    expected = counts[rows] @ q / counts[rows].sum()
    share = edited.summary(X_train=X).fitted_share
    assert share == pytest.approx(expected, rel=REL)
    assert share != pytest.approx(opened_share, rel=1e-6)


def test_the_guard_trips_when_an_edited_piece_is_refitted(data):
    """The edited splice records its pieces' revisions: refitting one in place refuses."""
    X, y, counts = data
    opened = _splice("split", data)  # the refit below must not reach a shared fixture
    edited = opened._with_edited_pieces(X, counts, **_pieces(opened, data, "all"))
    edited.predict(X.iloc[:3])
    large = (y > U) & (counts > 0)
    edited.tail_.fit(X[large], y[large] - U, counts[large])
    with pytest.raises(ValueError, match="tail was refitted outside the splice"):
        edited.predict(X.iloc[:3])


def test_a_piece_of_another_layout_is_refused(split, layer, data):
    """A piece of another family, or with other coefficients, is not an edit of the opened one."""
    X, y, counts = data
    other_family = _splice_with(sg.LogNormalLS(), [sg.cat("g")], data).body_
    assert list(other_family.coef_) == list(split.body_.coef_)
    other_terms = _splice_with(sg.GammaLS(), [], data).body_
    refused = "The edited body has another family or other coefficients than the splice's body"
    for piece in (other_family, other_terms, split.tail_):
        with pytest.raises(ValueError, match=refused):
            split._with_edited_pieces(X, counts, body=piece)
    with pytest.raises(ValueError, match="The edited exceedance has another family"):
        split._with_edited_pieces(X, counts, exceedance=layer.body_)
    with pytest.raises(ValueError, match="X has 5 rows, and the splice was fitted on 2000"):
        split._with_edited_pieces(X.iloc[:5], body=_edited_body(split))


def test_the_layer_method_refuses_an_exceedance(split, layer, data):
    X, _, counts = data
    with pytest.raises(ValueError, match="The layer method has no exceedance model"):
        layer._with_edited_pieces(X, counts, exceedance=split.exceedance_)


def _splice_with(family, terms, data):
    X, y, counts = data
    return sg.Splice(family, threshold=U, terms=terms).fit(X, y, counts)


def test_an_exported_edited_splice_round_trips_with_its_history(split, data):
    """A23: the editor's history rides the pickle; the edited law and share come back."""
    X, _, counts = data
    edited = split._with_edited_pieces(X, counts, **_pieces(split, data, "all"))
    exported = copy.copy(edited)
    history = [{"action": "shift", "term": "body.mean:g", "step": 1}]
    exported._editor_history = history

    function, arguments = exported.__reduce__()
    assert function is _restore_splice and len(arguments) == 4
    restored = pickle.loads(pickle.dumps(exported))

    assert restored._editor_history == history
    rows = X.iloc[:20]
    for name, values in _answers(edited, rows).items():
        np.testing.assert_array_equal(np.array(_answers(restored, rows)[name]), np.array(values))
    share = restored.summary(X_train=X).fitted_share
    assert share == edited.summary(X_train=X).fitted_share
    assert not hasattr(pickle.loads(pickle.dumps(edited)), "_editor_history")


@pytest.mark.pins_behaviour
def test_a_plain_splice_reduces_as_before(split):
    """Pins the reduce tuple of a splice without editor history: the 3-argument shape of #809."""
    function, arguments = split.__reduce__()
    assert function is _restore_splice
    assert len(arguments) == 3
    version, config, fitted = arguments
    assert version == 1
    assert [type(value) for value in config] == [
        str,
        float,
        sg.SuperLSS,
        sg.SuperLSS,
        sg.SuperGLM,
        type(None),
    ]
    assert [type(value) for value in fitted] == [
        str,
        sg.SuperLSS,
        sg.SuperLSS,
        sg.SuperGLM,
        dict,
        _Record,
    ]
    unfitted = sg.Splice(sg.GammaLS(), threshold=U)
    assert unfitted.__reduce__()[1][2] is None and len(unfitted.__reduce__()[1]) == 3


@pytest.mark.pins_behaviour
def test_moves_are_unchanged():
    """A24: pins the splice's lifecycle table; an edited splice is a restore, not a new move."""
    assert dict(MOVES) == {
        ("unfitted", "fit"): "fitted",
        ("fitted", "fit"): "fitted",
        ("unfitted", "restore"): "fitted",
    }


def _book(case):
    """Rows where a level never reaches some piece's training set."""
    rng = np.random.default_rng(42)
    n = 1600
    g = rng.choice(np.array(list("ABC")), n)
    y = rng.gamma(3, 10, n)
    large = rng.random(n) < np.where(g == "B", 0.30, 0.15)
    y[large] = U + 20 * rng.pareto(5, large.sum())
    counts = np.ones(n)
    if case == "a level only above":
        # B only above u, D only below: the split body never sees B, the tail never D.
        g = np.where((y <= U) & (g == "B"), "D", g)
    else:
        # D on one row of count zero: no piece sees it.
        g[0], counts[0] = "D", 0.0
    return pd.DataFrame({"g": g}), y, counts


@pytest.mark.parametrize(
    ("method", "case"),
    [
        ("split", "a level only above"),
        ("split", "a zero-count level"),
        ("layer", "a zero-count level"),
    ],
)
def test_the_share_is_read_where_the_piece_that_sets_it_was_fitted(method, case):
    """A5: q from the exceedance model (split) or the body (layer), on its own rows only."""
    X, y, counts = _book(case)
    opened = sg.Splice(sg.GammaLS(), threshold=U, terms=[sg.cat("g")], method=method).fit(
        X, y, counts
    )

    edited = opened._with_edited_pieces(X, counts, body=_edited_body(opened))

    rows = counts > 0
    if method == "split":
        q = opened.exceedance_.predict(X[rows])
    else:
        parameters = opened.body_.predict_parameters(X[rows])
        k = 1.0 / parameters["scale"].to_numpy() ** 2
        q = stats.gamma.sf(U, k, scale=1.1 * parameters["mean"].to_numpy() / k)
    expected = counts[rows] @ q / counts[rows].sum()
    assert edited.summary(X_train=X).fitted_share == pytest.approx(expected, rel=REL)


def test_counts_on_other_rows_than_the_fit_are_refused(split, data):
    """The share is over the fit's rows: counts that give a zero-count row weight refuse."""
    X, _, counts = data
    assert np.any(counts == 0)
    with pytest.raises(ValueError, match="sample_weight gives a positive count to other rows"):
        split._with_edited_pieces(X, body=_edited_body(split))


@pytest.mark.parametrize(
    ("terms", "other"),
    [
        ([sg.cat("g", base="A")], [sg.cat("g", base="C")]),
        ([sg.s("x", k=5)], [sg.s("x", k=5, knot_strategy="quantile")]),
    ],
    ids=["another reference level", "other knots"],
)
def test_a_piece_coding_its_terms_otherwise_is_refused(terms, other, data):
    """Same names and widths, other meaning: neither a body nor an exceedance is an edit."""
    X, y, counts = data
    X = X.assign(x=np.random.default_rng(3).uniform(0.0, 1.0, len(X)) ** 2)
    opened, coded = (
        sg.Splice(sg.GammaLS(), threshold=U, terms=t).fit_reml(X, y, counts) for t in (terms, other)
    )
    assert list(coded.body_.coef_) == list(opened.body_.coef_)
    assert [(g.name, g.size) for g in coded.exceedance_._groups] == [
        (g.name, g.size) for g in opened.exceedance_._groups
    ]
    for role in ("body", "exceedance"):
        with pytest.raises(ValueError, match=f"The edited {role} has another family"):
            opened._with_edited_pieces(X, counts, **{role: getattr(coded, f"{role}_")})


def test_an_exceedance_edited_without_statistics_cannot_reach_the_summary(split, data):
    """The summary shows the exceedance model's own table: its edit must be scored.

    The split-scoring copy carries no statistics, so it builds a predictor only; the
    copy scored on the exceedance model's own rows gives the summary, at the A5 share.
    """
    X, y, counts = data
    model = split.exceedance_
    term = term_from_inference(model.term_inference("g"))
    term.edited_log_effect = term.edited_log_effect + EXCEEDANCE_B * (np.array(term.levels) == "B")
    with pytest.raises(ValueError, match="The exceedance model has no fit statistics"):
        split._with_edited_pieces(X, counts, exceedance=model_for_split_scoring(model, {"g": term}))
    predictor = split._with_edited_pieces(
        X, counts, exceedance=model_for_split_scoring(model, {"g": term}), statistics=False
    )

    rows = split._current().record.piece_rows("exceedance")
    scored = apply_edits_to_model_copy_with_data(
        model,
        {"g": term},
        X=X.iloc[rows],
        y=(y[rows] > U).astype(float),
        sample_weight=counts[rows],
    )
    edited = split._with_edited_pieces(X, counts, exceedance=scored)

    summary = edited.summary(X_train=X)
    assert summary.tables["exceedance"] is not None
    eta = special.logit(model.predict(X.iloc[rows]))
    q = special.expit(eta + EXCEEDANCE_B * (X["g"].iloc[rows] == "B").to_numpy())
    assert summary.fitted_share == pytest.approx(counts[rows] @ q / counts[rows].sum(), rel=REL)
    assert predictor._current().record.fitted_share == pytest.approx(summary.fitted_share, rel=REL)
    np.testing.assert_allclose(
        predictor.predict(X.iloc[:50]), edited.predict(X.iloc[:50]), rtol=REL
    )


@pytest.mark.parametrize("edit", ["one level", "every row"])
def test_a_body_edit_leaving_rows_without_a_mean_gives_an_unavailable_share(edit, data):
    """A layer body whose edit takes rows outside the mean's link domain predicts no law
    there: the share over the fit's rows is unavailable (NaN), never a raise."""
    X, y, counts = data
    family = sg.GammaLS()
    opened = sg.Splice(
        family, family.mean(sg.cat("g"), link=PowerLink(-1)), threshold=U, method="layer"
    ).fit(X, y, counts)
    beta = np.fromiter(opened.body_.coef_.values(), dtype=np.float64)
    names = list(opened.body_.coef_)
    intercept, first = names.index("mean:(intercept)"), names.index("mean:g[0]")
    if edit == "one level":
        # that level's inverse mean at -0.01: no positive mean on its rows
        beta[first] = -beta[intercept] - 0.01
    else:
        beta[intercept : first + 2] = [-0.01, 0.0, 0.0]
    body = opened.body_._with_revised_coefficients(beta, edited_terms=["mean:g"])
    without_mean = body.predict_parameters(X)["mean"].isna().to_numpy()
    assert without_mean[counts > 0].any()
    assert without_mean.all() == (edit == "every row")

    edited = opened._with_edited_pieces(X, counts, body=body)

    assert np.isnan(edited.summary(X_train=X).fitted_share)
    if edit == "one level":
        np.testing.assert_array_equal(np.isnan(edited.predict(X)), without_mean)


_LEVELS = {
    "date": [date(2024, month, 1) for month in (1, 2, 3)],
    "datetime": [datetime(2024, month, 1, 12) for month in (1, 2, 3)],
    "Timestamp": [pd.Timestamp(2024, month, 1, tz="UTC") for month in (1, 2, 3)],
    "Period": [pd.Period(f"2024-0{month}", "M") for month in (1, 2, 3)],
    "Decimal": [decimal.Decimal(f"{month}.5") for month in (1, 2, 3)],
    # Distinct by equality, identical by repr: compared by value, never by text.
    "calendar": [pd.offsets.CustomBusinessDay(holidays=[f"2024-0{m}-01"]) for m in (1, 2, 3)],
}


@pytest.mark.parametrize("kind", list(_LEVELS))
def test_a_reference_level_of_any_level_type_is_part_of_the_layout(kind, data):
    """Value-object levels (dates, timestamps, periods, decimals, calendar offsets that
    print alike): another reference level is another layout for the body and the
    exceedance; the same fit, copied or pickled, is the same layout."""
    X, y, counts = data
    levels = dict(zip("ABC", _LEVELS[kind], strict=True))
    X = X.assign(q=pd.Series([levels[g] for g in X["g"]], dtype=object))
    opened, coded = (
        sg.Splice(
            sg.GammaLS(), threshold=U, terms=[sg.cat("q", base=levels[base], levels=_LEVELS[kind])]
        ).fit(X, y, counts)
        for base in "AB"
    )
    assert opened.exceedance_._specs["q"]._base_level == levels["A"]
    assert coded.exceedance_._specs["q"]._base_level == levels["B"]
    for role in ("body", "exceedance"):
        with pytest.raises(ValueError, match=f"The edited {role} has another family"):
            opened._with_edited_pieces(X, counts, **{role: getattr(coded, f"{role}_")})
        for same in (copy.deepcopy, lambda piece: pickle.loads(pickle.dumps(piece))):
            opened._with_edited_pieces(X, counts, **{role: same(getattr(opened, f"{role}_"))})


def test_a_copy_of_a_piece_with_a_slope_along_a_curve_is_the_same_layout(data):
    """A slope of ``v`` varying along ``x`` keeps a method of its own basis inside its
    fitted term. A copied model carries a copy of that method, which compares unequal;
    the layout skips methods so a copied piece is not refused as another model."""
    X, y, counts = data
    rng = np.random.default_rng(3)
    X = X.assign(x=rng.uniform(0.0, 1.0, len(X)), v=rng.uniform(0.0, 1.0, len(X)))
    x, v = sg.s("x", k=5), sg.term("v", sg.Numeric())
    terms = [x, v, sg.interaction(x, v)]
    opened = sg.Splice(sg.GammaLS(), threshold=U, terms=terms).fit_reml(X, y, counts)
    for role in ("body", "exceedance"):
        copied = copy.deepcopy(getattr(opened, f"{role}_"))
        opened._with_edited_pieces(X, counts, **{role: copied})


def _shift_b(model, shift):
    term = term_from_inference(model.term_inference("g"))
    term.edited_log_effect = term.edited_log_effect + shift * (np.array(term.levels) == "B")
    return {"g": term}


def test_an_exceedance_whose_statistics_are_unavailable_still_gives_the_summary(data):
    """An edit scored on its rows whose statistics are unavailable for a stated reason:
    the summary discloses the reason in the exceedance's place and gives the share."""
    X, y, counts = data
    body, tail = sg.GammaLS(), sg.GeneralizedParetoLSS()
    opened = sg.Splice.from_models(
        body=sg.SuperLSS(body, body.mean(sg.cat("g")), body.scale()),
        tail=sg.SuperLSS(tail, tail.scale(sg.cat("g")), tail.shape()),
        exceedance=sg.SuperGLM(family="binomial", link="cloglog", terms=[sg.cat("g")]),
        threshold=U,
    ).fit(X, y, counts)
    model = opened.exceedance_
    rows = opened._current().record.piece_rows("exceedance")
    scored = apply_edits_to_model_copy_with_data(
        model,
        _shift_b(model, 800.0),
        X=X.iloc[rows],
        y=(y[rows] > U).astype(float),
        sample_weight=counts[rows],
    )
    with pytest.raises(RuntimeError) as unavailable:
        scored.summary()

    summary = opened._with_edited_pieces(X, counts, exceedance=scored).summary(X_train=X)

    assert summary.tables["exceedance"] == str(unavailable.value)
    p = model.predict(X.iloc[rows])
    is_b = (X["g"].iloc[rows] == "B").to_numpy()
    q = np.where(is_b, 1.0, p)  # cloglog: 1 - exp(-exp(eta + 800)) is 1 in float64
    assert summary.fitted_share == pytest.approx(counts[rows] @ q / counts[rows].sum(), rel=REL)
    assert str(unavailable.value) in str(summary)


def test_the_statistics_check_reads_the_exceedance_the_new_splice_keeps(split, data):
    """A body edit of a predict-only splice keeps its unscored exceedance: refused by
    default; built with statistics=False, its summary discloses why and gives the share."""
    X, y, counts = data
    model = split.exceedance_
    predictor = split._with_edited_pieces(
        X, counts, exceedance=model_for_split_scoring(model, _shift_b(model, 0.3)), statistics=False
    )
    with pytest.raises(ValueError, match="The exceedance model has no fit statistics"):
        predictor._with_edited_pieces(X, counts, body=_edited_body(predictor))

    edited = predictor._with_edited_pieces(
        X, counts, body=_edited_body(predictor), statistics=False
    )

    for splice in (predictor, edited):
        summary = splice.summary(X_train=X)
        assert "edited for prediction only" in summary.tables["exceedance"]
        rows = split._current().record.piece_rows("exceedance")
        q = special.expit(
            special.logit(model.predict(X.iloc[rows]))
            + EXCEEDANCE_B * (X["g"].iloc[rows] == "B").to_numpy()
        )
        assert summary.fitted_share == pytest.approx(counts[rows] @ q / counts[rows].sum(), rel=REL)
