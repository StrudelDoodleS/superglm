"""What the editor draws of an interaction, and of the slices a term's reaching rules hold.

The oracle is the model's own prediction on the link scale: holding every other input, the
gap strip is the predictor at a band less the predictor at the reference band, and a reaching
slice moves along the term exactly as the predictor does with its partners held.
"""

import functools
import warnings

import numpy as np
import pandas as pd

import superglm as sg
from superglm import NegativeBinomialLS
from superglm.editor import EditorSession
from superglm.editor.display import display_for
from superglm.editor.interaction_view import interaction_views
from superglm.editor.payloads import session_payload
from superglm.features.factor_smooth import FactorSmooth

C = sg.Constraint.fit


def _rows(n=1600, seed=4):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"x": rng.uniform(0, 10, n), "z": rng.uniform(0, 10, n)})
    for column, levels in [("band", "ABCDE"), ("two", "FM"), ("ord", "abcde"), ("c2", "pqr")]:
        X[column] = rng.choice(list(levels), n)
    X["c3"], X["g"] = rng.choice(list("jk"), n), rng.choice(list("uvw"), n)
    X["w"] = rng.uniform(0, 3, n)
    eta = 0.05 * (X.x - 5) ** 2 + 0.1 * X.z + 0.02 * X.x * X.z + 0.3 * (X.two == "M") * X.x / 10
    return X, eta


@functools.cache
def _fits():
    """One fit per family, each band input crossed with one term only, so the predictor's
    difference between two bands is that interaction's gap."""
    X, eta = _rows()
    rng = np.random.default_rng(5)
    x, z, band, c2, c3 = sg.s("x", k=6), sg.s("z", k=5), sg.cat("band"), sg.cat("c2"), sg.cat("c3")
    two = sg.cat("two", base="M")
    order = sg.OrderedCategorical(order=list("abcde"), basis=sg.Spline(kind="cr", k=4))
    ord_ = sg.term("ord", order)
    gamma = sg.SuperGLM(
        family="gamma",
        terms=[x, z, band, two, ord_, c2, c3]
        + [sg.interaction(x, band), sg.interaction(x, z), sg.interaction(ord_, two)]
        + [sg.interaction(c2, c3), sg.interaction(FactorSmooth("x", group="g"))],
    ).fit_reml(X, rng.gamma(4.0, np.exp(1 + eta) / 4.0))
    pw, pz = sg.term("w", sg.Polynomial(degree=2)), sg.term("z", sg.Polynomial(degree=2))
    poly = sg.SuperGLM(family="gamma", terms=[pw, pz, sg.interaction(pw, pz)])
    poly.fit(X, rng.gamma(4.0, np.exp(1 + eta) / 4.0))
    # Two levels whose base is the second: the gap still reads M over F, as the rule does.
    x, two = sg.s("x", k=6), sg.cat("two", base="M")
    rule = sg.interaction(x, two, constraint=C.increasing_differences)
    logit = sg.SuperGLM(family="binomial", selection_penalty=0.0, terms=[x, two, rule])
    logit.fit(X, rng.binomial(1, 1 / (1 + np.exp(1.5 - eta / 2))).astype(float))
    x, band = sg.s("x", k=6), sg.cat("band")
    identity = sg.SuperGLM(family="gaussian", terms=[x, band, sg.interaction(x, band)])
    identity.fit(X, eta + rng.normal(0, 0.3, len(X)))
    family = NegativeBinomialLS()
    tx, tb = sg.s("x", k=5), sg.cat("band")
    lss = sg.SuperLSS(
        family, family.mean(sg.s("x", k=5)), family.theta(tx, tb, sg.interaction(tx, tb))
    )
    counts = rng.poisson(np.exp(0.5 + eta / 4))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lss.fit_reml(X, counts)
    sessions = [EditorSession.from_model(m) for m in (gamma, poly, logit, identity)]
    return X, [*sessions, EditorSession.from_model(lss, train_data=(X, counts))]


def _link(session, rows, key):
    """The predictor ``key`` is in, at ``rows``: the model's own, through its inverse link."""
    model = session.model
    if hasattr(model, "lss"):
        return model.lss.predict_link(rows)[key.split(":")[0]].to_numpy()
    return model._link.link(model.predict(rows))


def test_each_interaction_opens_as_a_view_whose_gap_is_the_models_own():
    """Each kind of interaction, in both engines and on a log, logit and identity link, has a
    view: its own curves, one per band, and a gap that is the predictor's difference between a
    band and the reference band, every other input held, shown on the term's display."""
    X, sessions = _fits()
    kinds = set()
    for session in sessions:
        for key, view in interaction_views(session).items():
            kinds.add(view["kind"])
            along, across = view["x_label"], view["band_label"]
            x = view["x"] if view["levels"] is None else view["levels"]
            rows = X.iloc[np.zeros(len(x), dtype=int)].reset_index(drop=True)
            rows[along] = x
            at = {}
            for band in view["bands"]:
                rows[across] = band
                at[band] = _link(session, rows, key)
            display = display_for(session.model, key)
            reference = at[view["reference"]]
            own_reference = display.from_display(
                view["series"][view["bands"].index(view["reference"])]
            )
            for band, gap, curve in zip(view["bands"], view["gap"], view["series"], strict=True):
                if band == view["reference"]:
                    assert gap is None
                    continue
                gap = display.from_display(gap)
                np.testing.assert_allclose(gap, at[band] - reference, rtol=1e-8, atol=1e-9)
                # The curve is the interaction alone: what it adds beyond the gap is flat along x.
                assert np.ptp(display.from_display(curve) - own_reference - gap) < 1e-8
            assert len(view["series"]) == len(view["bands"]) and len(view["series"][0]) == len(x)
    assert kinds == {
        "curve per level",
        "tensor",
        "levels × levels",
        "factor smooth",
        "polynomial surface",
    }
    gamma, *_ = sessions
    views = interaction_views(gamma)
    # The curves are the interaction alone, as the library reconstructs it.
    alone = gamma.model.reconstruct_feature("x:band")
    np.testing.assert_allclose(views["x:band"]["x"], alone["x"])
    for band, curve in zip(views["x:band"]["bands"], views["x:band"]["series"], strict=True):
        own = alone["per_level"].get(band, {"relativity": np.ones(len(curve))})["relativity"]
        np.testing.assert_allclose(curve, own, rtol=1e-10)
    assert views["ord:two"]["levels"] == list("abcde")
    assert views["x:z"]["bands"] == sorted(views["x:z"]["bands"])
    assert len(views["x:z"]["bands"]) == 5 and views["x:z"]["reference"] == views["x:z"]["bands"][0]


def test_the_gap_rises_where_the_rule_says_it_rises_and_a_theta_gap_is_its_own():
    """``increasing_differences`` on a two-level factor whose base is its second level: the gap
    is M over F, as the rule reads it, and it does not fall. A theta interaction's gap is of
    theta's predictor, shown as the overdispersion's relativity, not the mean's."""
    _, sessions = _fits()
    (logit,) = interaction_views(sessions[2]).values()
    assert (logit["bands"], logit["reference"]) == (["F", "M"], "F")
    assert np.all(
        np.diff(display_for(sessions[2].model, "x:two").from_display(logit["gap"][1])) >= -1e-9
    )
    (theta,) = interaction_views(sessions[4]).values()
    assert theta["parameter"] == "theta" and theta["display"]["kind"] == "inverse_theta"
    assert max(np.ptp(gap) for gap in theta["gap"] if gap is not None) > 1e-3


def test_a_reaching_rule_draws_each_slice_inside_its_cap():
    """A cap that reaches two interactions draws a slice per band of each, the others at their
    reference band: inside the cap, without the band's own main relativity, and moving along x
    as the predictor does with the partners held."""
    X, eta = _rows()
    rng = np.random.default_rng(6)
    x = sg.s("x", k=6, constraint=C.cap(0.8, 1.25).with_interactions)
    band, z = sg.cat("band"), sg.s("z", k=5)
    terms = [x, band, z, sg.interaction(x, band), sg.interaction(x, z)]
    y = rng.gamma(4.0, np.exp(1 + eta + 0.9 * (X.band == "E")) / 4.0)
    model = sg.SuperGLM(family="gamma", selection_penalty=0.0, terms=terms).fit(X, y)
    session = EditorSession.from_model(model)
    payload = session_payload(session)
    reached = payload["x"]["reached"]
    assert [(r["interaction"], r["partner"]) for r in reached] == [("x:band", "band"), ("x:z", "z")]
    assert "reached" not in payload["band"]
    views = interaction_views(session)
    for piece in reached:
        held = {r["partner"]: views[r["interaction"]] for r in reached}
        rows = X.iloc[np.zeros(len(payload["x"]["x"]), dtype=int)].reset_index(drop=True)
        rows["x"] = payload["x"]["x"]
        for partner, view in held.items():
            rows[partner] = view["reference"]
        for band, curve in zip(piece["bands"], piece["series"], strict=True):
            assert 0.8 - 1e-6 <= min(curve) and max(curve) <= 1.25 + 1e-6
            rows[piece["partner"]] = band
            eta_rows = np.log(model.predict(rows))
            np.testing.assert_allclose(
                np.log(curve) - np.log(curve[0]), eta_rows - eta_rows[0], atol=1e-8
            )
