"""Rules on an interaction of a SuperLSS parameter."""

import pickle
import warnings
from functools import cache

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.distributional.solver import shape

C = sg.Constraint.fit
XS, ZS = np.linspace(0, 10, 61), np.linspace(1, 5, 61)
TOL = 1e-9


@pytest.fixture(scope="module")
def book():
    """Positive responses whose mean, and whose CV, bend across x and z and from one sex to the other."""
    rng = np.random.default_rng(8)
    n = 4_000
    df = pd.DataFrame(
        {"x": rng.uniform(0, 10, n), "z": rng.uniform(1, 5, n), "s": rng.choice(["F", "M"], n)}
    )
    bend = 0.3 * np.sin(df.x) * np.cos(1.5 * df.z) + 0.4 * (df.s == "M") * np.sin(df.x)
    shape_ = np.exp(1.4 - 2 * bend)
    return df, rng.gamma(shape_, np.exp(bend) / shape_)


def _model(parameter, rule, cap, *, x_rule=None, **options):
    """Two interactions of one parameter of a gamma, each under its own rule."""
    x, z = sg.s("x", k=8, constraint=x_rule), sg.s("z", k=7)
    s = sg.cat("s", base="F")
    crossed = [sg.interaction(x, z, constraint=rule), sg.interaction(x, s, constraint=cap)]
    family = sg.GammaLS()
    terms = {"mean": [x], "scale": [x], parameter: [x, z, s, *crossed]}
    return sg.SuperLSS(
        family, family.mean(*terms["mean"]), family.scale(*terms["scale"]), **options
    )


@pytest.fixture(scope="module")
def unruled(book):
    @cache
    def fit(parameter, discrete):
        return _model(parameter, None, None, discrete=discrete).fit_reml(*book)

    return fit


@pytest.mark.parametrize("parameter, discrete", [("mean", False), ("scale", True)])
def test_a_rule_holds_on_a_parameter(book, unruled, parameter, discrete):
    df, y = book

    def read(model):
        x, z = (axis.ravel() for axis in np.meshgrid(XS, ZS, indexing="ij"))
        eta = [
            np.log(model.predict_parameters(pd.DataFrame({"x": x, "z": z, "s": sex}))[parameter])
            for sex in "FM"
        ]
        surface, gap = np.asarray(eta[0]).reshape(61, 61), np.subtract(*map(np.asarray, eta))
        return np.diff(np.diff(surface, axis=0), axis=1), np.ptp(gap)

    mixed, gap = read(unruled(parameter, discrete))
    assert mixed.min() < -1e-3 and gap > 0.3
    ruled = _model(parameter, C.increasing_differences, C.cap(0.95, 1.05), discrete=discrete)
    mixed, gap = read(ruled.fit_reml(df, y))
    assert mixed.min() >= -TOL and mixed.max() > 3e-4
    assert 0.09 < gap <= np.log(1.05 / 0.95) + TOL


@pytest.mark.parametrize("parameter, discrete", [("mean", False), ("scale", True)])
def test_a_cap_follows_the_same_parameters_interaction(book, unruled, parameter, discrete):
    """Last year's sexes are this year's the other way round; a curve averages 1.0 over the rows."""
    df, y = book
    last = df.assign(s=df.s.map({"F": "M", "M": "F"}))
    old = _model(parameter, None, None).fit_reml(last, y)

    def over_last(model):
        gaps = []
        for each in (model, old):
            rows = pd.DataFrame({"x": np.append(XS, df.x), "z": 3.0})
            female, male = (each.predict_link(rows.assign(s=sex))[parameter] for sex in "FM")
            gap = male.to_numpy() - female.to_numpy()
            gaps.append(gap[:61] - gap[61:].mean())
        return np.exp(gaps[0] - gaps[1])

    assert np.ptp(over_last(unruled(parameter, discrete))) > 0.5
    ruled = _model(parameter, None, C.cap(0.9, 1.1, against=old), discrete=discrete)
    held = over_last(ruled.fit_reml(df, y))
    assert 0.9 * (1 - TOL) <= held.min() < 0.91 and 1.09 < held.max() <= 1.1 * (1 + TOL)


def test_the_summary_says_what_each_rule_did(book):
    df, y = book
    loose = C.cap(0.01, 100)
    reach = C.increasing.with_interactions
    model = _model("mean", loose, C.decreasing_differences, x_rule=reach).fit_reml(df, y)
    notes = model.summary().set_index(["parameter", "term"])["note"]
    (surface,) = {text for (_, term), text in notes.items() if term.startswith("x:z")}
    assert surface.startswith("cap(0.01, 100) (not needed: none of ")
    assert surface.endswith(" checkpoints binds); held with x: increasing")
    curve = notes["mean", "x:s[M]"]
    record = {each.term: each for each in model._model.fit_state.shape_fit.terms}["mean:x:s[M]"]
    assert curve == (
        f"decreasing_differences, M over F (held: {record.n_binding} of {record.n_rows} "
        f"checkpoints bind, moved it by at most {100 * np.expm1(record.largest_change):.1f}%); "
        "held with x: increasing"
    )
    reloaded = pickle.loads(pickle.dumps(model)).summary(X_train=df)
    assert reloaded["note"].tolist() == model.summary()["note"].tolist()


def test_a_rule_the_refit_could_not_apply_says_so(book, monkeypatch):
    df, y = book
    monkeypatch.setattr(shape, "_MAX_PROJECTIONS", 0)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = _model("mean", None, C.increasing_differences).fit_reml(df, y)
    assert any("could not apply the shape rules on mean:x:s[M]" in str(w.message) for w in caught)
    note = model.summary().set_index("term")["note"]["x:s[M]"]
    assert note.startswith("increasing_differences, M over F (could not be applied)")
