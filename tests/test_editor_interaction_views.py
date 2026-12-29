"""What the editor draws of an interaction, and of the slices a term's reaching rules hold.

The oracle is the model's own prediction on the link scale: holding every other input, the
gap strip is the predictor at a band less the predictor at the reference band, and a reaching
slice moves along the term exactly as the predictor does with its partners held.
"""

import functools
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm import NegativeBinomialLS
from superglm.editor import EditorSession
from superglm.editor.display import display_for
from superglm.editor.interaction_view import interaction_views
from superglm.editor.payloads import session_payload
from superglm.features.factor_smooth import FactorSmooth

pytestmark = pytest.mark.usefixtures("compact_editor_sessions")

C = sg.Constraint.fit


@functools.cache
def _rows(n=300, seed=4):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.uniform(0, 10, n), "z": rng.uniform(0, 10, n)})
    for column, levels in [("band", "ABCDE"), ("two", "FM"), ("ord", "abcde"), ("c2", "pqr")]:
        X[column] = rng.choice(list(levels), n)
    X["c3"], X["g"] = rng.choice(list("jk"), n), rng.choice(list("uvw"), n)
    X["w"], X["n"] = rng.uniform(0, 3, n), rng.choice([10, 20, 30], n)
    eta = 0.05 * (X.x - 5) ** 2 + 0.1 * X.z + 0.02 * X.x * X.z + 0.3 * (X.two == "M") * X.x / 10
    return X, eta


@functools.cache
def _model(name):
    """One fit per kind: ``(model, rows, train_data)``. Each band input is crossed with one term
    only, so the predictor's difference between two bands is that interaction's gap."""
    X, eta = _rows()
    rng = np.random.default_rng(5)
    y = rng.gamma(4.0, np.exp(1 + eta) / 4.0)
    x, z, band, two = sg.s("x", k=6), sg.s("z", k=5), sg.cat("band"), sg.cat("two", base="M")
    family, fit, terms = "gamma", "fit", [x, band, sg.interaction(x, band)]
    if name == "gamma":
        x, z = sg.s("x", k=5), sg.s("z", k=4)
        order = sg.OrderedCategorical(order=list("abcde"), basis=sg.Spline(kind="cr", k=4))
        ord_, c2, c3 = sg.term("ord", order), sg.cat("c2"), sg.cat("c3")
        pairs = map(sg.interaction, (x, x, ord_, c2), (band, z, two, c3))
        terms = [
            x,
            z,
            band,
            two,
            ord_,
            c2,
            c3,
            *pairs,
            sg.interaction(FactorSmooth("w", group="g", k=5)),
        ]
        fit = "fit_reml"
    elif name == "poly":
        pw, pz = sg.term("w", sg.Polynomial(degree=2)), sg.term("z", sg.Polynomial(degree=2))
        terms = [pw, pz, sg.interaction(pw, pz)]
    elif name == "logit":
        # Two levels whose base is the second: the gap still reads M over F, as the rule does.
        terms = [x, two, sg.interaction(x, two, constraint=C.increasing_differences)]
        family, y = "binomial", rng.binomial(1, 1 / (1 + np.exp(1.5 - eta / 2))).astype(float)
    elif name == "identity":
        family, y = "gaussian", eta + rng.normal(0, 0.3, len(X))
    elif name == "numeric":
        xn, zn = sg.term("x", sg.Numeric()), sg.term("z", sg.Numeric())
        terms = [xn, band, zn, sg.interaction(xn, band), sg.interaction(xn, zn)]
    elif name == "slope":
        number = sg.term("n", sg.Numeric())
        terms = [x, band, number, sg.interaction(x, number)]
    elif name in ("grouped", "grouped_fs"):
        groups = sg.collapse_levels(X.band, groups={"G": ["A", "B"]})
        grouped = sg.cat("band", base="D", grouping=groups)
        if name == "grouped_fs":
            fs = sg.interaction(FactorSmooth("x", group="band", basis="fs", k=5))
            normal = sg.GaussianLS()
            y = eta + X.x * (X.band == "B") + rng.normal(0, 0.3, len(X))
            lss = sg.SuperLSS(normal, normal.location(x, grouped, fs), normal.scale())
            return lss.fit_reml(X, y), X, (X, y)
        terms = [x, grouped, sg.interaction(x, grouped)]
    elif name == "separated":
        # A redundant main term contributes to the level line that prediction replaces for A.
        order = sg.OrderedCategorical(order=list("ABCDE"), basis=sg.Polynomial(degree=2))
        sz = sg.interaction(FactorSmooth("x", group="band", basis="sz", k=5))
        terms = [x, sg.term("band", order), sz]
        family, fit = "poisson", "fit_reml"
        y = rng.poisson(np.exp(-1 + 0.12 * X.x)).astype(float)
        y[X.band == "A"] = 0
    elif name == "integers":
        # The fitted integer level 20 equals its base 20.0, though the labels differ.
        number, c2 = sg.cat("n", base=20.0), sg.cat("c2")
        terms = [number, c2, sg.interaction(c2, number)]
    elif name == "released":
        terms = [x, sg.interaction(FactorSmooth("w", group="g", k=5))]
        family, fit, y = "gaussian", "fit_reml", eta + X.w * (X.g == "v")
    elif name == "sparse":
        # One row of level A: an sz term predicts it from the population (``_score_identified``).
        X = pd.DataFrame({"x": rng.uniform(-1, 1, 241), "g": ["A", *"BCD" * 80]})
        family, fit, y = "gaussian", "fit_reml", 1.5 * (X.g == "B") * X.x + rng.normal(0, 0.1, 241)
        terms = [sg.s("x", k=7), sg.interaction(FactorSmooth("x", group="g", basis="sz", k=6))]
    elif name in ("lss", "lss_tensor"):
        nb = NegativeBinomialLS()
        tx, tb = sg.s("x", k=5), sg.cat("band") if name == "lss" else z
        lss = sg.SuperLSS(nb, nb.mean(sg.s("x", k=5)), nb.theta(tx, tb, sg.interaction(tx, tb)))
        counts = rng.negative_binomial(2, 2 / (2 + np.exp(0.5 + eta / 4)))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lss.fit(X, counts, lambdas=10.0)
        return lss, X, (X, counts)
    model = sg.SuperGLM(family=family, terms=terms, retain_fit_state=name != "released")
    getattr(model, fit)(X, y)
    return model, X, None


def _link(model, rows, key):
    """The predictor ``key`` is in, at ``rows``: the model's own, through its inverse link."""
    if isinstance(model, sg.SuperLSS):
        return model.predict_link(rows)[key.split(":")[0]].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # an sz term's thin level is predicted from the population
        return model._link.link(model.predict(rows))


def _column(model, X, column, values):
    """``values`` as rows of ``column`` hold them: its type, and a group as its first member."""
    spec = getattr(model, "_specs", {}).get(column)
    members = getattr(getattr(spec, "_grouping", None), "group_to_originals", {})
    return pd.Series([members.get(v, [v])[0] for v in values]).astype(X[column].dtype).to_numpy()


KINDS = (
    "gamma poly logit identity lss numeric grouped integers sparse released grouped_fs separated "
    "slope"
).split()
# One parent left out of the editor, and a band's main term edited before Refit.
OUT = [("identity", ["x"]), ("identity", ["band"]), ("lss", ["x"])]
EDITED = [("identity", "edit"), ("lss", "edit")] + [
    (n, "smooth") for n in ("gamma", "poly", "lss_tensor")
]


@pytest.mark.parametrize(("name", "how"), [(n, None) for n in KINDS] + OUT + EDITED)
def test_each_interaction_opens_as_a_view_whose_gap_is_the_models_own(name, how):
    """Each kind of interaction opens as a view, in both engines and on a log, logit and identity
    link: on numbers, a grouped factor, integer levels, an sz term's thin level, and with one
    parent left out of the editor. Its curves are its own, one per band, and its gap is the
    predictor's difference between a band and the reference band, every other input held, shown
    on the term's display; a hand edit to the band's main term moves it before Refit, as it
    moves ``to_model``."""
    model, X, train = _model(name)
    terms = how if isinstance(how, list) else None
    session = EditorSession.from_model(model, train_data=train, terms=terms)
    if how == "edit":
        edited = next(term for term in session.terms if term.endswith("band"))
        session.set_values(edited, [1], [session.terms[edited].edited_log_effect[1] + 0.7])
    elif how == "smooth":
        # A single moved point must be projected onto the basis before reading the gap.
        edited = next(term for term in session.terms if term.endswith("z"))
        curve = session.terms[edited]
        i = len(curve.x) // 2
        session.set_values(edited, [i], [curve.edited_log_effect[i] + 0.7])
    oracle = session.to_model() if isinstance(how, str) else model
    views = interaction_views(session)
    assert views
    for key, view in views.items():
        along, across = view["x_label"], view["band_label"]
        if name == "grouped_fs":
            assert set(view["bands"]) == set(X.band) and view["reference"] == "D"
        # Slices come from observed column values rather than interpolated grid points.
        if name == "slope":
            assert view["bands"] == [10.0, 20.0, 30.0] and "slope" in view["kind"]
        rows = X.iloc[np.zeros(len(view["x"]), dtype=int)].reset_index(drop=True)
        rows[along] = _column(model, X, along, view["levels"] or view["x"])
        at = {}
        for band in view["bands"]:
            rows[across] = _column(model, X, across, [band] * len(rows))
            at[band] = _link(oracle, rows, key)
        display = display_for(session.model, key)
        reference = at[view["reference"]]
        own_reference = display.from_display(view["series"][view["bands"].index(view["reference"])])
        for band, gap, curve in zip(view["bands"], view["gap"], view["series"], strict=True):
            if band == view["reference"]:
                assert gap is None
                continue
            gap = display.from_display(gap)
            np.testing.assert_allclose(gap, at[band] - reference, rtol=1e-8, atol=1e-9)
            # The curve is the interaction alone: what it adds beyond the gap is flat along x.
            assert np.ptp(display.from_display(curve) - own_reference - gap) < 1e-8
        assert len(view["series"]) == len(view["bands"]) and len(view["series"][0]) == len(rows)


def test_a_tensor_on_one_column_draws_its_two_margins_independently():
    """Holding the second margin at a band still lets the first range over the grid."""
    X, _ = _rows()
    model = sg.SuperGLM(
        family="gaussian", terms=[sg.s("x", k=6), sg.ti("x", "x")], spline_penalty=0.1
    ).fit(X, (X.x - 4) ** 2)
    session = EditorSession.from_model(model)
    ((key, view),) = interaction_views(session).items()
    spec = model._interaction_specs[key]
    beta = np.concatenate([model.result.beta[g.sl] for g in model._groups if g.feature_name == key])
    x, bands = np.asarray(view["x"]), np.asarray(view["bands"])
    # Off the diagonal the model cannot take two different values of x in one row.
    # Use the interaction's design for each slice and predict on the diagonal for the main term.
    grid = np.stack([spec.transform(x, np.full_like(x, b)) @ beta for b in bands])
    main = model.predict(pd.DataFrame({"x": bands})) - spec.transform(bands, bands) @ beta
    assert np.ptp(grid[0]) > 1
    np.testing.assert_allclose(view["series"], grid, atol=1e-8)
    expected = grid + main[:, None]
    np.testing.assert_allclose(view["gap"][1:], expected[1:] - expected[0], atol=1e-8)


def test_numeric_interaction_follows_both_inputs_when_the_model_is_refitted_in_place():
    """A refit with different rows updates the horizontal range and the partner percentiles."""
    X, y = _rows(240)
    x, z = sg.term("x", sg.Numeric()), sg.term("z", sg.Numeric())
    model = sg.SuperGLM(family="gaussian", terms=[x, z, sg.cat("band"), sg.interaction(x, z)])
    session = EditorSession.from_model(model.fit(X, y))
    (before,) = interaction_views(session).values()
    model.fit(X.assign(x=X.x - 7, z=X.z + 20), y)
    session_payload(session)  # The editor follows the fit before drawing the interactions.
    (after,) = interaction_views(session).values()
    np.testing.assert_allclose(after["x"], np.asarray(before["x"]) - 7)
    np.testing.assert_allclose(after["bands"], np.asarray(before["bands"]) + 20)


def test_the_gap_rises_where_the_rule_says_it_rises_and_a_theta_gap_is_its_own():
    """``increasing_differences`` on a two-level factor whose base is its second level: the gap
    is M over F, as the rule reads it, and it does not fall. A theta interaction's gap is of
    theta's predictor, shown as the overdispersion's relativity, not the mean's. Levels are drawn
    at their labels, and a number is sliced at its weighted percentiles from the lowest."""
    logit = EditorSession.from_model(_model("logit")[0])
    (view,) = interaction_views(logit).values()
    assert (view["bands"], view["reference"]) == (["F", "M"], "F")
    shown = display_for(logit.model, "x:two").from_display(view["gap"][1])
    assert np.all(np.diff(shown) >= -1e-9)
    model, _, train = _model("lss")
    (theta,) = interaction_views(EditorSession.from_model(model, train_data=train)).values()
    assert theta["parameter"] == "theta" and theta["display"]["kind"] == "inverse_theta"
    assert max(np.ptp(gap) for gap in theta["gap"] if gap is not None) > 1e-3
    views = interaction_views(EditorSession.from_model(_model("gamma")[0]))
    assert views["ord:two"]["levels"] == list("abcde")
    assert views["x:z"]["bands"] == sorted(views["x:z"]["bands"])
    assert len(views["x:z"]["bands"]) == 5 and views["x:z"]["reference"] == views["x:z"]["bands"][0]


@pytest.mark.parametrize(
    ("case", "centering", "partners"),
    [
        ("partners", "native", ["band", "z"]),
        ("partners", "mean", ["band", "z"]),
        ("ordered", "native", ["band"]),
        ("stretches", "native", ["two"]),
        ("frequency", "native", ["band", "z"]),
        ("held", "native", ["two"]),
        ("tensor", "native", ["z"]),
        ("reordered", "native", ["band"]),
    ],
)
def test_a_reaching_rule_draws_each_slice_inside_its_cap(case, centering, partners):
    """A cap that reaches interactions draws a slice per band of each partner, every interaction
    on that partner at the band and the others at their reference band: without the band's own
    main relativity, moving along the term as the predictor does with the partners held, and as
    the rule reads it, the native curve and an ordered term's against its base level, so inside
    the cap whatever the display's centring."""
    X, eta = _rows()
    rng = np.random.default_rng(6)
    name, cap, family = "x", (0.8, 1.25), "gamma"
    x = sg.s("x", k=6, constraint=C.cap(*cap).with_interactions)
    band, z = sg.cat("band"), sg.s("z", k=5)
    terms = [x, band, z, sg.interaction(x, band), sg.interaction(x, z)]
    y = rng.gamma(4.0, np.exp(1 + eta + 0.9 * (X.band == "E")) / 4.0)
    if case == "ordered":
        name, rise = "ord", X.ord.map(dict(zip("abcde", range(5)))) - 2
        basis = sg.Spline(kind="ps", k=5, constraint=C.cap(*cap).with_interactions)
        ord_ = sg.term("ord", sg.OrderedCategorical(order=list("abcde"), base="c", basis=basis))
        terms = [ord_, band, sg.interaction(ord_, band)]
        y = rng.gamma(4.0, np.exp(1 + 0.3 * (X.band == "E") * rise) / 4.0)
    elif case == "reordered":
        name = "n"
        n = sg.cat(name, base=20.0, constraint=C.cap(*cap).with_interactions)
        terms = [n, band, sg.interaction(n, band)]
    elif case == "stretches":
        two = sg.cat("two", base="F")
        young = sg.interaction(x.below(4.5), two, name="young")
        terms = [x, two, young, sg.interaction(x.above(5.5), two, name="old")]
        y = rng.gamma(15, np.exp(0.1 * X.x + (X.two == "M") * 0.18 * abs(X.x - 5)) / 15)
    elif case == "held":
        family, two = "poisson", sg.cat("two", base="F")
        terms = [x, two, sg.interaction(x, two)]
        y = rng.poisson(np.exp(-1 + 0.12 * X.x)).astype(float)
        y[(X.two == "M") & (X.x > 7)] = 0
    elif case == "tensor":
        terms = [x, z, sg.interaction(z, x.above(4))]
    weighted = case in ("frequency", "held", "tensor")
    weight = np.where(X.x > 5, 50.0, 1.0) if weighted else np.ones(len(X))
    model = sg.SuperGLM(
        family=family, terms=terms, weight_semantics="frequency" if weighted else "prior"
    ).fit(X, y, sample_weight=weight if weighted else None)
    session = EditorSession.from_model(model, centering=centering)
    if case == "reordered":
        session.select_indices(name, [2]).reorder_levels(name, target_index=0)
    payload = session_payload(session)[name]
    assert [r["partner"] for r in payload["reached"]] == partners
    assert all("reached" not in payload[p] for p in partners if p in payload)
    views = interaction_views(session).values()
    references = {v["band_label"]: v["reference"] for v in views if v["band_label"] != name}
    along = payload["levels"] or payload["x"]
    rows = X.iloc[np.zeros(len(along), dtype=int)].reset_index(drop=True)
    rows = rows.assign(**{name: _column(model, X, name, along)})
    for piece in payload["reached"]:
        for band, curve in zip(piece["bands"], piece["series"], strict=True):
            held = {**references, piece["partner"]: band}
            eta_rows = np.log(model.predict(rows.assign(**held)))
            # A spline relativity cap weights rows by frequency counts, with every
            # partner fixed at the same value throughout the slice.
            origin = (
                eta_rows[along.index("c" if case == "ordered" else "20")]
                if case in ("ordered", "reordered")
                else np.average(np.log(model.predict(X.assign(**held))), weights=weight)
            )
            np.testing.assert_allclose(np.log(curve), eta_rows - origin, atol=1e-8)
            assert cap[0] - 1e-6 <= min(curve) and max(curve) <= cap[1] + 1e-6
