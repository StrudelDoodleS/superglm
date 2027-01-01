"""``SuperLSS.to_c()`` scores each parameter of a row in C as ``predict_parameters()`` does.

If these tests fail, a compiled caller reading a scale, tail or zero probability from the header
receives a different value from the fitted model, or the generated header fails to compile.
"""

import ctypes
import itertools
import pickle
import re
import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from tests.test_c_header import (
    CXX,
    LEVELS,
    STRICT,
    N,
    _arguments,
    _beyond,
    _built,
    _call,
    _data,
    _same,
    _stated,
    needs_cc,
)


def _fit(family, y, X=None, **predictors):
    X = _data()[0] if X is None else X
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sg.SuperLSS(family, **predictors).fit_reml(X, y)


def _parts(text):
    """Each function's own part of the file, by the function's name."""
    head, *found = re.split(r"(?m)^(?=/\* Fitted superglm model: )", text)[1:]
    return dict(zip(re.findall(r"(?m)^ \*   (\w+)\(\): ", head), found, strict=True))


def _agree(model, X, folder, within=None, offsets=None, name="score"):
    """Score ``X`` with each function and compare with the model's own table of parameters."""
    text = model.to_c(within=within, name=name)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want, eta = (
            read(X, offsets=offsets) for read in (model.predict_parameters, model.predict_link)
        )
    parts = _parts(text)
    assert len(parts) == want.shape[1]
    for k, ((function, part), column) in enumerate(zip(parts.items(), want)):
        given = _arguments(part, X, None if offsets is None else offsets[column])
        if not given:  # Constant (void) scorer; see test_a_parameter_without_terms_takes_nothing.
            continue
        got = _call(text, given, folder, function)
        if within is None:
            _same(got, want[column].to_numpy())
            continue
        link, gap = model._model.layout.predictors[k].link, _stated(part)
        assert gap <= within
        ends = np.sort([link.inverse(eta[column].to_numpy() + d) for d in (-gap, gap)], axis=0)
        slack = 1e-12 * (1 + np.abs(got))
        assert np.all((got >= ends[0] - slack) & (got <= ends[1] + slack))


_Y = np.random.default_rng(0).gamma(2.0, 1.0, N)
_COUNT = np.random.default_rng(1).poisson(2.0, N).astype(float)
FAMILIES = {
    "GaussianLS": (sg.GaussianLS(), _Y),
    "StudentTLSS": (sg.StudentTLSS(), _Y),
    "TweedieLSS": (sg.TweedieLSS(), np.where(_COUNT > 1, _Y, 0.0)),
    "TwoPieceNormalLSS": (sg.TwoPieceNormalLSS(), _Y),
    "BetaLSS": (sg.BetaLSS(), _Y / (1 + _Y)),
    "GeneralizedParetoLSS": (sg.GeneralizedParetoLSS(), _Y),
    "GammaMixtureLSS": (sg.GammaMixtureLSS(), _Y * np.where(_COUNT > 2, 8.0, 1.0)),
    "Hurdle": (sg.Hurdle(sg.GammaLS()), np.where(_COUNT > 1, _Y, 0.0)),
    "Hurdle, cloglog": (sg.Hurdle(sg.GammaLS()), np.where(_COUNT > 1, _Y, 0.0)),
}


@needs_cc
@pytest.mark.parametrize("name", FAMILIES)
def test_every_link_to_the_ends_of_its_parameter(name, tmp_path):
    """Pin every LSS link across extreme offsets; else C breaches support or disagrees on NAN.

    Sweeps each linear predictor from -800 to 800 so floor shifts, bounded-logit walls, overflow
    to ``NAN`` and ``ZeroCloglogLink`` (probability of zero, not its complement) all match Python.
    """
    family, y = FAMILIES[name]
    names = [parameter.name for parameter in family.parameters]
    none, link = np.zeros(N), {"zero": "cloglog"} if "cloglog" in name else {}
    terms = {n: sg.bind_predictor(family, n, offset=none, link=link.get(n)) for n in names}
    model = _fit(family, y, **terms)
    far = np.concatenate([np.linspace(-800, 800, 801), np.linspace(-45, 45, 400)])
    rows = pd.DataFrame({"x": np.zeros(len(far))})
    _agree(model, rows, tmp_path, offsets=dict.fromkeys(names, far))


def _pair():
    curve, area = sg.s("x", k=7, extrapolation="extend"), sg.cat("area", base="north")
    return [curve, area, sg.interaction(curve, area)]


TERMS = {
    "curves": lambda: [
        sg.s("x", k=7, missing="level"),
        sg.s("z", k=6, period=9),
        sg.cat("area", missing="level", unseen="base"),
        sg.re("firm"),
    ],
    "lines": lambda: [
        sg.term("x", sg.Piecewise(breaks=[0, 4], extrapolation="extend", missing="average")),
        sg.term("z", sg.Numeric()),
        sg.term("area", sg.OrderedCategorical(order=LEVELS, basis=sg.Spline(kind="ps", k=5))),
    ],
    "curve by factor": _pair,
    "jump": lambda: [sg.s("x", k=7).jump(at=sg.change_point((0, 2))), sg.cat("firm")],
}


@needs_cc
@pytest.mark.parametrize("terms", TERMS)
@pytest.mark.parametrize("parameter", ["location", "scale"])
def test_every_term_on_the_first_and_on_a_later_parameter(parameter, terms, tmp_path):
    """Pin every term type on location and scale; else a later parameter reads wrong coefficients.

    The companion parameter also reads column ``z`` with distinct coefficients, checking both
    fresh and unpickled fits with and without ``within=``.
    """
    X, lift, rng = _data()
    if terms == "curves":
        X.loc[::9, "x"], X.loc[::13, "area"] = np.nan, None
    if terms == "lines":
        X.loc[::9, "x"] = np.nan
    other = {"location": "scale", "scale": "location"}[parameter]
    fills = {parameter: TERMS[terms](), other: [sg.term("z", sg.Numeric())]}
    y = np.nan_to_num(lift) + rng.normal(0, np.exp(np.nan_to_num(lift) / 2 - 1))
    model = _fit(sg.GaussianLS(), y, X, **fills)
    saved = pickle.loads(pickle.dumps(model))
    for within in (None, 0.02) if terms in ("curves", "lines") else (None,):
        rows = X if within else _beyond(X, "x", rng)
        if terms == "curves":
            rows = rows.assign(area=rows["area"].where(rows.index % 5 > 0, "nowhere"))
            rows.loc[2::5, "firm"] = "a new one"
        _agree(model, rows, tmp_path, within)
        _agree(saved, rows, tmp_path, within, name="again")


@needs_cc
def test_a_row_one_parameter_cannot_read_still_has_the_other(tmp_path):
    """Pin per-parameter refusal; else bad scale inputs return numbers or NAN for location."""
    X, lift, rng = _data()
    scale = [sg.s("x", k=6, extrapolation="error"), sg.cat("area")]
    model = _fit(
        sg.GaussianLS(), lift + rng.normal(size=N), X, location=[sg.re("firm")], scale=scale
    )
    bad = pd.DataFrame(
        {"x": [np.nan, np.inf, 1e9, 1.0, 1.0], "area": ["east"] * 3 + ["new", "east"]}
    )
    text, rows = model.to_c(), bad.assign(firm="f1")
    for k in range(4):
        with pytest.raises(ValueError):
            model.predict_parameters(rows.iloc[[k]])
    got = [
        _call(text, _arguments(part, rows), tmp_path, name) for name, part in _parts(text).items()
    ]
    want = model.predict_parameters(rows.iloc[[4]])
    _same(got[0], np.full(5, want["location"].iloc[0]))
    _same(got[1], np.r_[np.full(4, np.nan), want["scale"].iloc[0]])


@needs_cc
def test_each_parameter_has_its_own_offset(tmp_path):
    """Pin per-parameter offsets and comments; else parameters swap offsets or omit their sum."""
    X, lift, rng = _data()
    X["size"], X["days"] = rng.normal(0, 0.3, (2, N))
    family, given = sg.GammaLS(), rng.normal(0, 0.3, N)
    predictors = {
        "mean": family.mean(sg.s("x", k=6), sg.offset_smooth(k=5), offset="size"),
        "scale": family.scale(
            sg.s("z", k=6),
            sg.term("x", sg.Numeric()),
            offset=["size", "days", given],
            intercept=False,
        ),
    }
    y = rng.gamma(2.0, np.exp(0.3 * lift + X["size"]))
    model = _fit(family, y, X, **predictors)
    want = model.predict_parameters(X, offsets={"scale": given})
    sums = {"mean": X["size"], "scale": X["size"] + X["days"] + given}
    for within in (None, 0.01):
        text = model.to_c(within=within)
        mean, scale = _parts(text).values()
        assert re.search(r'offset: "\(offset\)", .*"size" of predict_parameters\(\)', mean)
        assert '"size" + "days" + offsets["scale"] of predict_parameters()' in scale
        for (name, offset), part in zip(sums.items(), (mean, scale)):
            got = _call(text, _arguments(part, X, offset), tmp_path, f"score_{name}")
            assert np.max(np.abs(np.log(got / want[name]))) < (within or 1e-12)


@needs_cc
def test_a_parameter_without_terms_takes_nothing(tmp_path):
    """Pin ``void`` for a constant parameter; else it asks for inputs or fails to compile."""
    X, lift, rng = _data()
    model = _fit(sg.GaussianLS(), lift + rng.normal(size=N), X, location=[sg.s("x", k=6)])
    for within in (None, 0.01):
        text = model.to_c(within=within)
        assert "static inline double score_scale(void)" in text
        (tmp_path / "score.h").write_text(text, encoding="ascii")
        source = '#include "score.h"\nvoid run(double *out);\n'
        built = _built(source + "void run(double *out) { *out = score_scale(); }\n", tmp_path)
        got, want = np.empty(1), model.predict_parameters(X.head(1))["scale"]
        built.run(got.ctypes.data_as(ctypes.c_void_p))
        assert abs(got[0] / want.iloc[0] - 1) < (within or 1e-12)


@needs_cc
@pytest.mark.skipif(CXX is None, reason="no C++ compiler (c++, g++ or clang++) here")
def test_no_two_functions_share_a_name(tmp_path):
    """Pin unique C/C++ identifiers across parameters; else colliding names fail to compile.

    Exercises prefix collisions (``car`` + ``pool`` vs ``car_pool``, ``car`` + ``pool_z`` vs
    ``car_pool`` + ``z``), C keywords, non-ASCII class names, 63-char limits and 31-char ``name=``.
    """
    X, _, rng = _data()
    X = X.rename(columns={"x": "pool", "area": "level"})
    X["pool_z"], X["m_double"] = rng.normal(size=(2, N))
    classes = ("walk", "car", "car_pool", "double", "métro", "a b")
    lines = [sg.term(name, sg.Numeric()) for name in ("z", "pool_z", "m_double")]
    terms = [sg.s("pool", k=5, period=12), *lines, sg.cat("level")]
    family = sg.MultinomialLSS(classes, reference="walk")
    names = [parameter.name for parameter in family.parameters]
    model = _fit(family, rng.choice(classes, N), X, **dict.fromkeys(names, terms))
    for name, within in itertools.product(("m", "a" * 31), (None, 0.05)):
        text = model.to_c(within=within, name=name)
        assert text.isascii()
        tags = re.findall(r"^(?:enum|static .*?) (\w+)(?: \{$|\(| = )", text, re.M)
        constants = re.findall(r"^    (\w+) = \d+,? /\*", text, re.M)
        assert len(set(tags + constants)) == len(tags + constants)
        assert max(map(len, tags + constants)) <= 63
        _agree(model, X, tmp_path, within, name=name)
        (tmp_path / f"{name}{within}.h").write_text(text, encoding="ascii")
    for within in (None, 0.05):
        main = "".join(f'#include "{each}{within}.h"\n' for each in ("m", "a" * 31))
        (tmp_path / "main.cpp").write_text(main, encoding="ascii")
        command = [CXX, "-std=c++11", *STRICT, "-fsyntax-only", "main.cpp"]
        built = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert built.returncode == 0, built.stderr


@pytest.mark.parametrize(
    ("family", "mean"),
    [
        (sg.GammaLS(), "score_mean"),
        (sg.Hurdle(sg.GammaLS()), "score_mean"),
        (sg.Hurdle(sg.GammaLS(), parametrisation="base"), None),
    ],
    ids=["gamma", "hurdle", "hurdle, base"],
)
def test_the_head_says_which_function_is_predict(family, mean):
    """Pin the header's ``predict()`` note; else callers treat a base parameter as ``predict()``.

    Also checks that families whose parameters always form a valid distribution omit the
    no-distribution notice.
    """
    y = np.where(_COUNT > 1, _Y, 0.0) if isinstance(family, type(sg.Hurdle(sg.GammaLS()))) else _Y
    model = _fit(family, y, scale=[sg.term("z", sg.Numeric())])
    text = model.to_c()
    head = text.split("*/")[0]
    assert "distribution:" not in head and "form no distribution" not in text
    said = re.findall(r"(\w+)\(\): .* model\.predict\(\) returns", head)
    assert said == ([mean] if mean else [])
    assert ("No function here returns what model.predict() does" in head) == (mean is None)
    # predict() refuses a row that has no spread, and the function of the mean cannot see it.
    assert ("model.predict() is NaN on every row where any function here is" in head) == bool(mean)
    values = model.predict_parameters(_data()[0])["mean"]
    assert np.allclose(values, model.predict(_data()[0])) == (mean is not None)


def test_the_head_names_the_rows_without_a_distribution():
    """Pin the no-distribution notice on count hurdles; else C's mismatch with ``NaN`` goes unsaid.

    In mean-parametrised count hurdles, rows whose mean falls below ``P(Y > 0)`` have no
    distribution: ``predict()`` returns ``NaN``, while the single-parameter C mean scorer still
    returns a number.
    """
    X = _data()[0]
    family = sg.Hurdle(sg.PoissonLS(), parametrisation="mean")
    model = _fit(family, _COUNT, X, mean=[sg.term("z", sg.Numeric())], zero=[sg.s("x", k=5)])
    head, _, text = model.to_c().partition("*/")
    assert "Some rows have no distribution" in head
    assert text.count("except one whose parameters together form no distribution") == 1
    # Regardless of the fitted slope's sign, one extreme drives the mean below P(Y > 0).
    assert np.isnan(model.predict(X.head(2).assign(z=[-50.0, 50.0]))).any()


@needs_cc
def test_two_files_with_one_function_name_do_not_compile_together(tmp_path):
    """Pin header-level include guards; else a colliding second header is silently shadowed.

    A ``ZIP`` header named ``"a"`` and a count hurdle named ``"a_extra"`` both define
    ``a_extra_zero()``; including both must fail to compile, while including one twice compiles.
    """
    from tests.test_c_header import CC

    line = [sg.term("z", sg.Numeric())]
    first = _fit(sg.ZIP(), _COUNT, mean=line).to_c(name="a")
    second = _fit(sg.Hurdle(sg.PoissonLS()), _COUNT, mean=line).to_c(name="a_extra")
    for text in (first + second, first + first):
        (tmp_path / "main.c").write_text(text, encoding="ascii")
        command = [CC, "-std=c99", "-fsyntax-only", "main.c"]
        built = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
        assert ("a_extra_zero" in built.stderr) == (text != first + first)
        assert (built.returncode == 0) == (text == first + first)


@needs_cc
def test_a_level_known_to_the_other_piece_of_a_splice_is_scored(tmp_path):
    """Pin splice levels absent from one piece; else the tail returns ``NAN`` or duplicates them.

    A level seen only below the threshold is still known to the tail model and must appear once
    in its header ``enum`` with the same score as ``tail_.predict_parameters()``.
    """
    rng = np.random.default_rng(815)
    X = pd.DataFrame({"region": np.tile(["east", "west", "south"], 400)})
    y = rng.gamma(2.5, 1.0, len(X))
    y[(X["region"] == "south") & (y > 4.0)] = 2.0
    tail = sg.GeneralizedParetoLSS()
    for region in (sg.re("region", unseen="error"), sg.cat("region")):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sg.Splice(sg.GammaLS(), tail.scale(region), threshold=4.0, tail=tail).fit_reml(
                X, y
            )
        rows = X.iloc[:3]
        assert np.isfinite(model.tail_.predict_parameters(rows)["scale"]).all()
        assert model.tail_.to_c().count('/* "south" */') == 1  # Deduplicated in the enum.
        _agree(model.tail_, rows, tmp_path)


@needs_cc
def test_a_curve_repaired_after_the_fit_is_written_as_repaired(tmp_path):
    """Pin post-fit shape repair in C export; else the header scores the unrepaired curve."""
    X, lift, rng = _data()
    rule = sg.Constraint.postfit.increasing
    scale = [sg.s("x", kind="ps", k=9, constraint=rule)]
    model = _fit(sg.GaussianLS(), rng.normal(0, np.exp(lift)), X, scale=scale)
    before = model.predict_parameters(X)
    model.apply_shape_postfit()
    assert np.max(np.abs(model.predict_parameters(X) - before)) > 0.1
    _agree(model, X, tmp_path)


def test_a_link_of_the_users_own_is_refused_by_name():
    """Pin refusal of custom links and bad names; else a custom link silently emits wrong C."""

    class Shifted(type(sg.GaussianLS().parameters[1].default_link)):
        """A floor of the user's own."""

    family = sg.GaussianLS()
    model = _fit(family, _Y, scale=family.scale(link=Shifted(0.01)))
    with pytest.raises(NotImplementedError, match="link Shifted.*'log'"):
        model.to_c()
    with pytest.raises(ValueError, match="name="):
        model.to_c(name="2nd")
