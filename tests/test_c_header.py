"""``SuperGLM.to_c()`` scores a row in C as ``predict`` does.

If these tests fail, a system that scores from the header returns another number than the model, or
a header with a user's column and level names in it does not compile.
"""

import ctypes
import pickle
import re
import shutil
import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.export import _c_parts
from superglm.links import LogLink, NegativeBinomialLink, PowerLink

CC = next((found for name in ("cc", "gcc", "clang") if (found := shutil.which(name))), None)
CXX = next((found for name in ("c++", "g++", "clang++") if (found := shutil.which(name))), None)
needs_cc = pytest.mark.skipif(CC is None, reason="no C compiler (cc, gcc or clang) here")
STRICT = ("-Wall", "-Wextra", "-pedantic", "-Werror")
N = 700
LEVELS = ["north", "south", "east", "west"]


def _data(seed=0):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(
        {
            "x": rng.uniform(-3, 7, N),
            "z": rng.normal(2020, 3, N),
            "area": rng.choice(LEVELS, N),
            "firm": rng.choice([f"f{k}" for k in range(12)], N),
        }
    )
    lift = 0.6 * np.sin(X["x"]) + 0.05 * (X["z"] - 2020) + 0.3 * (X["area"] == "east")
    return X, lift.to_numpy(), rng


def _fit(terms, family="gaussian", link=None, X=None, y=None, offset=None):
    """A quick fit of ``terms`` on the shared rows."""
    data, lift, rng = _data()
    X = data if X is None else X
    if y is None:
        y = lift + rng.normal(0, 0.2, N)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return sg.SuperGLM(family=family, link=link, terms=terms).fit_reml(X, y, offset=offset)


def _built(source, folder):
    """The library of ``source`` beside ``score.h``, compiled with every warning an error."""
    (folder / "main.c").write_text(source, encoding="ascii")
    library = folder / f"score{len(list(folder.iterdir()))}.so"
    command = [
        CC,
        "-std=c99",
        *STRICT,
        "-O1",
        "-shared",
        "-fPIC",
        "main.c",
        "-o",
        str(library),
        "-lm",
    ]
    built = subprocess.run(command, cwd=folder, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    return ctypes.CDLL(str(library))


def _call(text, columns, folder, name="score"):
    """Score the rows of ``columns`` with the function of ``text``, which is included twice."""
    kinds = re.search(rf"static inline double {name}\((.*)\) {{", text)[1].split(", ")
    given = ", ".join(f"({kind.split()[0]})rows[i][{k}]" for k, kind in enumerate(kinds))
    (folder / "score.h").write_text(text, encoding="ascii")
    library = _built(
        f"""#include "score.h"
#include "score.h"
void run(int n, const double (*rows)[{len(kinds)}], double *out);
void run(int n, const double (*rows)[{len(kinds)}], double *out) {{
    int i;
    for (i = 0; i < n; i++) out[i] = {name}({given});
}}
""",
        folder,
    )
    rows = np.ascontiguousarray(np.column_stack(columns), dtype=np.float64)
    assert rows.shape[1] == len(kinds)
    out = np.empty(len(rows))
    library.run(
        len(rows), rows.ctypes.data_as(ctypes.c_void_p), out.ctypes.data_as(ctypes.c_void_p)
    )
    return out


def _arguments(text, X, offset=None):
    """The C arguments of the rows of ``X``, read from nothing but the header's own text."""
    columns = []
    for name, column in re.findall(r'^ \*   (\w+): "(.*?)"\. ', text, re.M):
        if column == "(offset)":
            continue
        levels = re.search(rf"^enum \w+_{name}_level {{\n(.*?)}};", text, re.M | re.S)
        if levels is None:
            columns.append(X[column].to_numpy(dtype=float))
            continue
        number = {said: int(k) for k, said in re.findall(r'= (\d+),? /\* "(.*)" \*/', levels[1])}
        blank = number.get("(missing)", -1)
        columns.append([blank if pd.isna(v) else number.get(str(v), 10**6) for v in X[column]])
    return columns if offset is None else [*columns, offset]


def _scored(model, X, folder, offset=None, **options):
    text = model.to_c(**options)
    return _call(text, _arguments(text, X, offset), folder)


def _same(got, want, size=1.0):
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    gap = np.abs(got - want) / (size + np.abs(want))
    assert np.nanmax(gap) < 1e-12


def _beyond(X, column, rng, n=4_000):
    """Rows that run a whole range past both ends of ``column``, both ends and their neighbours in."""
    low, high = X[column].min(), X[column].max()
    rows = X.sample(n, replace=True, random_state=1).reset_index(drop=True)
    at = np.r_[low, high, np.arange(np.ceil(low), high)]  # whole numbers too: jumps are on them
    at = np.r_[at, np.nextafter(at, -np.inf), np.nextafter(at, np.inf)]
    rows[column] = np.r_[at, rng.uniform(2 * low - high, 2 * high - low, n - len(at))]
    return rows


NUMBERS = {
    **{
        f"{kind} {past}": (
            lambda kind=kind, past=past: sg.s("x", kind=kind, k=9, extrapolation=past)
        )
        for kind in ("ps", "bs", "ns", "cr", "cr_cardinal")
        for past in ("clip", "extend")
    },
    "straight pieces": lambda: sg.term("x", sg.Piecewise(breaks=[0, 4], extrapolation="extend")),
    "polynomial": lambda: sg.term("x", sg.Polynomial(degree=3)),
    "slope": lambda: sg.term("x", sg.Numeric()),
    "closed": lambda: sg.s("x", k=8, period=5, extrapolation="wrap"),
    "jump and kink": lambda: sg.s("x", k=9).jump(at=1).kink(at=5),
    "shrunk": lambda: sg.s("x", k=9, select=True, extrapolation="extend"),
    "rising": lambda: sg.s("x", kind="ps", k=9, constraint=sg.Constraint.fit.increasing),
    "convex past its boundary": lambda: sg.s(
        "x", k=9, boundary=(-1, 5), constraint=sg.Constraint.fit.convex
    ),
}


@needs_cc
@pytest.mark.parametrize("kind", NUMBERS)
def test_every_curve_is_predicts_at_and_beyond_both_ends(kind, tmp_path):
    """A curve's pieces, or what it does past an end, would score another number than ``predict``."""
    model = _fit([NUMBERS[kind](), sg.term("z", sg.Numeric())])
    X, _, rng = _data()
    rows = _beyond(X, "x", rng)
    _same(_scored(model, rows, tmp_path), model.predict(rows))


@needs_cc
@pytest.mark.parametrize("missing", ["level", "average"])
def test_blank_rows_and_levels_the_model_never_saw(missing, tmp_path):
    """A blank or a new level would score as some level of the model, or as a number it is not."""
    X, _, rng = _data()
    X.loc[::9, "x"] = np.nan
    X.loc[::11, "z"] = np.nan
    X.loc[::13, "area"] = None
    order = sg.OrderedCategorical(order=LEVELS, basis=sg.Spline(kind="ps", k=5), missing=missing)
    X["band"] = X["area"]
    terms = [
        sg.s("x", k=8, missing=missing),
        sg.term("z", sg.Numeric(missing=missing)),
        sg.cat("area", missing=missing, unseen="base"),
        sg.re("firm"),
        sg.term("band", order),
    ]
    model = _fit(terms, X=X)
    rows = _beyond(X, "x", rng)
    rows.loc[::7, ["x", "z"]] = np.nan
    rows.loc[1::5, "area"] = "nowhere"
    rows.loc[2::5, "firm"] = "a new one"
    _same(_scored(model, rows, tmp_path), model.predict(rows))
    # predict refuses these; the header has no number for them.
    wrong = rows.head(5).assign(x=1.0, z=2020.0, area="east", band="east", firm="f1")
    text = model.to_c()
    given = np.array(_arguments(text, wrong), dtype=float)
    given[4, 0], given[3, 1] = 10**6, -1  # a new band, a blank firm
    given[0, 2] = given[1, 3] = np.inf
    assert np.isnan(_call(text, given, tmp_path)).tolist() == [True] * 4 + [False]


@needs_cc
def test_a_term_without_missing_or_with_extrapolation_error_returns_nan(tmp_path):
    """A row ``predict`` refuses would come back with a number."""
    model = _fit([sg.s("x", k=8, extrapolation="error"), sg.cat("area")])
    X = _data()[0]
    text, low, high = model.to_c(), X["x"].min(), X["x"].max()
    x = np.array([low, high, 0.0, low - 1e-6, high + 1e-6, np.nan, np.inf])
    for bad in x[3:]:
        with pytest.raises(ValueError):
            model.predict(pd.DataFrame({"x": [bad], "area": ["east"]}))
    want = np.r_[model.predict(pd.DataFrame({"x": x[:3], "area": "east"})), np.full(5, np.nan)]
    given = [np.r_[x, 0.0], np.r_[np.full(7, LEVELS.index("east")), 99]]  # levels are sorted
    given[1][:7] = _arguments(text, pd.DataFrame({"x": x, "area": "east"}))[1]
    _same(_call(text, given, tmp_path), want)


@needs_cc
def test_a_turn_that_rounds_below_its_own_start(tmp_path):
    """Just past the end of a turn, the value read back would fall before the curve and have no answer."""
    low, high = -3.0, 1.15
    assert high - (high - low) < low
    X, lift, rng = _data()
    X["x"] = rng.uniform(low, high, N)
    turn = sg.s("x", k=8, period=high - low, boundary=(low, high), extrapolation="wrap")
    model = _fit([turn], X=X, y=np.sin(X["x"]) + rng.normal(0, 0.1, N))
    rows = pd.DataFrame({"x": [np.nextafter(high, np.inf), low, high, high + 1, low - 9]})
    got = _scored(model, rows, tmp_path)
    assert np.max(np.abs(got - model.predict(rows))) < 1e-12


@needs_cc
def test_grouped_levels_and_a_named_group_for_new_ones(tmp_path):
    """A merged level would lose its group's effect, or a new one the group it is sent to."""
    X = _data()[0]
    grouping = sg.collapse_levels(X["area"], groups={"coast": ["east", "west"]})
    model = _fit([sg.s("x", k=8), sg.cat("area", grouping=grouping, unseen="coast")])
    rows = X.assign(area=X["area"].where(X.index % 3 > 0, "nowhere"))
    _same(_scored(model, rows, tmp_path), model.predict(rows))


@needs_cc
@pytest.mark.parametrize("stretch", [False, True])
def test_a_curve_by_factor_is_one_curve_a_level(stretch, tmp_path):
    """A level would read another level's curve, or a curve where the interaction stops."""
    curve, area = sg.s("x", k=8, extrapolation="extend"), sg.cat("area", missing="level")
    X, lift, rng = _data()
    X.loc[::13, "area"] = None
    pair = sg.interaction(curve.below(4) if stretch else curve, area)
    y = lift + 0.2 * X["x"] * (X["area"] == "west") + rng.normal(0, 0.1, N)
    model = _fit([curve, area, pair], X=X, y=y)
    rows = _beyond(X, "x", rng)
    _same(_scored(model, rows, tmp_path), model.predict(rows))


@needs_cc
def test_a_level_held_past_its_last_claim(tmp_path):
    """The curve of a level with no claims past a value would run on instead of holding there."""
    X, _, rng = _data()
    X = pd.concat([X] * 5, ignore_index=True).assign(x=rng.uniform(0, 10, 5 * N))
    y = rng.poisson(np.exp(0.4 * np.sin(X["x"]))).astype(float)
    y[(X["area"] == "west") & (X["x"] > 6)] = 0.0
    curve, area = sg.s("x", k=9), sg.cat("area", base="north")
    model = _fit([curve, area, sg.interaction(curve, area)], "poisson", None, X, y)
    (pair,) = model._interaction_specs.values()
    assert pair._level_clip
    rows = _beyond(X, "x", rng)
    want = model.predict(rows)
    assert np.max(np.abs(_scored(model, rows, tmp_path) / want - 1)) < 1e-12


LINKS = [
    ("poisson", None),
    ("poisson", "identity"),
    ("poisson", "sqrt"),
    ("gamma", "inverse"),
    ("gamma", "inverse_squared"),
    ("gamma", PowerLink(0.5)),
    ("binomial", "logit"),
    ("binomial", "probit"),
    ("binomial", "cloglog"),
    ("binomial", "cauchit"),
    ("binomial", "log"),
    (sg.NegativeBinomial(2.0), NegativeBinomialLink(2.0)),
]


@needs_cc
@pytest.mark.parametrize(("family", "link"), LINKS)
def test_every_link_and_the_ends_of_the_mean(family, link, tmp_path):
    """The mean would leave the band ``predict`` holds it in, or have a value where there is none."""
    X, lift, rng = _data()
    if family == "binomial":
        y = (rng.random(N) < 0.35 * np.exp(0.5 * np.clip(lift, -2, 1))).astype(float)
    else:
        y = rng.poisson(2 + lift).astype(float) if family != "gamma" else rng.gamma(9, 2 + lift) / 9
    model = _fit([sg.term("x", sg.Numeric())], family, link, X=X, y=y)
    # Rows whose predictor is far into every link's limits, and just inside them.
    zero, one = model.predict_link(pd.DataFrame({"x": [0.0, 1.0]}))
    eta = np.concatenate([np.linspace(-120, 120, 2_001), np.geomspace(1e-14, 1e14, 57)])
    rows = pd.DataFrame({"x": (np.concatenate([eta, -eta]) - zero) / (one - zero)})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        want = model.predict(rows)
    # A mean's rounding is the predictor's times the inverse link's own slope.
    eta = model.predict_link(rows)
    with np.errstate(all="ignore"):
        slope = np.nan_to_num(np.abs(model._link.deriv_inverse(eta)), posinf=0.0)
    slope *= 1 + np.abs(eta) + abs(zero)
    got = _scored(model, rows, tmp_path)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    assert np.nanmax(np.abs(got - want) / (slope + np.abs(want) + 1e-290)) < 1e-12


@needs_cc
def test_an_offset_is_the_last_argument_and_a_term_on_it_reads_it(tmp_path):
    """The offset would be left out, or the smooth of the offset read something else."""
    X, lift, rng = _data()
    offset = rng.normal(0, 0.5, N)
    y = rng.poisson(np.exp(0.3 * lift + offset)).astype(float)
    model = _fit([sg.s("x", k=6), sg.offset_smooth(k=6)], "poisson", None, X, y, offset)
    got = _scored(model, X, tmp_path, offset)
    want = model.predict(X, offset=offset)
    assert np.max(np.abs(np.log(got) - np.log(want))) < 1e-12
    text = model.to_c()
    assert "double score(double x, double offset)" in text
    assert np.isnan(_call(text, [np.zeros(3), [np.inf, -np.inf, np.nan]], tmp_path)).all()


@needs_cc
def test_a_number_held_at_the_value_with_no_claims(tmp_path):
    """A number the fit holds past a value would run on in a straight line."""
    X, _, rng = _data()
    X["x"] = rng.integers(0, 2, N).astype(float)
    y = np.where(X["x"] == 1, 0.0, rng.poisson(2.0, N))
    model = _fit([sg.term("x", sg.Numeric()), sg.s("z", k=6)], "poisson", None, X, y)
    rows = X.assign(x=np.linspace(-3, 3, N))
    want = np.log(model.predict(rows))
    assert np.max(np.abs(np.log(_scored(model, rows, tmp_path)) - want)) < 1e-11


@needs_cc
def test_columns_far_from_zero_keep_their_digits(tmp_path):
    """A column of times would lose the digits its curve and its slope are read by."""
    X = _data()[0]
    X = X.assign(x=X["x"] + 1.7e9, z=X["z"] + 1.7e9)
    model = _fit([sg.s("x", k=8), sg.term("z", sg.Numeric())], X=X)
    _same(_scored(model, X, tmp_path), model.predict(X))


HOSTILE = [
    'ends */ int x; /* "a"',
    "/* opens",
    "joins the next line \\",
    "trigraph ??/",
    "two\nlines\r\n#error",
    "São Paulo",
    "東京",
    "double",
    "exp",
    "NAN",
    "eta",
    "score",
    "9 lives",
    "",
    " ",
    "a" * 200 + "1",
    "a" * 200 + "2",
    "\u202e right to left",
    "%s %d {braces}",
    "(missing)",
    "missing",
]


@needs_cc
def test_no_column_or_level_can_break_the_file(tmp_path):
    """Text from a user's data would end a comment, start a line of C or clash with a word of it."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({name: rng.normal(size=N) for name in HOSTILE[:19] if name.strip()})
    X["levels"] = np.resize(HOSTILE, N)
    y = X.iloc[:, 0].to_numpy() + rng.normal(size=N)
    terms = [sg.term(name, sg.Numeric()) for name in X.columns[:-1]] + [sg.cat("levels")]
    model = _fit(terms, X=X, y=y)
    text = model.to_c()
    assert text.isascii()
    assert '"two<U+000A>lines<U+000D><U+000A>#error"' in text
    assert "#error" not in re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    names = re.findall(r"^    (\w+) = \d+,? /\*", text, re.M)
    assert len({name[:63] for name in names}) == len(HOSTILE) == len(names)
    # Each level is found by its number, and each column by its place.
    codes = np.array([sorted(HOSTILE).index(level) for level in X["levels"]])
    got = _call(text, [*X.iloc[:, :-1].to_numpy().T, codes], tmp_path)
    assert np.max(np.abs(got - model.predict(X))) <= 1e-12


@needs_cc
@pytest.mark.skipif(CXX is None, reason="no C++ compiler (c++, g++ or clang++) here")
def test_the_header_is_cpp_too_and_two_fit_in_one_file(tmp_path):
    """A C++ program, or one with two models, could not include the header."""
    model = _fit([sg.s("x", k=8, period=5), sg.cat("area"), sg.term("z", sg.Numeric())])
    for name in ("score", "pure_premium"):
        text = model.to_c(name=name)
        assert f"static inline double {name}(double x, int area, double z)" in text
        (tmp_path / f"{name}.h").write_text(text, encoding="ascii")
    main = '#include "score.h"\n#include "pure_premium.h"\n'
    main += "double two(double x) { return score(x, SCORE_AREA_EAST, 1.0) + pure_premium(x, 0, 1.0); }\n"
    (tmp_path / "main.cpp").write_text(main, encoding="ascii")
    command = [CXX, "-std=c++11", *STRICT, "-fsyntax-only", "main.cpp"]
    built = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr


def test_the_text_depends_on_the_model_alone():
    """Two exports of one model would differ, or carry the day or the machine they were made on."""
    model = _fit([sg.s("x", k=8), sg.cat("area"), sg.re("firm")])
    again = pickle.loads(pickle.dumps(model))
    assert model.to_c() == model.to_c() == again.to_c()
    written = [float(v) for v in re.findall(r"[-\d.]+(?:e[-+]\d+)?(?=[,}])", model.to_c())]
    assert {repr(v) for v in model.result.beta[-12:].tolist()} <= {repr(v) for v in written}


def test_a_date_column_says_what_its_number_counts():
    """A caller could not tell which unit a date's number is in."""
    X, _, _ = _data()
    X["day"] = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(N), unit="D")
    text = _fit([sg.s("day", k=6)], X=X).to_c()
    assert "a date, counted in 's' from 1970-01-01" in text
    assert str(int(X["day"].min().timestamp())) in text


class _Doubled(sg.Spline(kind="ps", k=8).__class__):
    """A user's own term class, which predicts by its own code."""


def test_refusals_name_the_term_and_say_what_to_do():
    """A model the header cannot hold would be written wrong, or refused without a way on."""
    with pytest.raises(NotImplementedError, match="interaction 'x:z'.*Refit without this one"):
        _fit([sg.s("x", k=5), sg.s("z", k=5), sg.ti("x", "z")]).to_c()
    with pytest.raises(NotImplementedError, match="'x', a curve of degree 4.*degree 3 or less"):
        _fit([sg.term("x", sg.Polynomial(degree=4))]).to_c()
    with pytest.raises(NotImplementedError, match="'x', a term of the class _Doubled"):
        _fit([sg.term("x", _Doubled(n_knots=4))]).to_c()
    with pytest.raises(NotImplementedError, match="SuperLSS.*export_rating_tables"):
        sg.SuperLSS(sg.GaussianLS(), location=[sg.s("x")]).to_c()
    with pytest.raises(RuntimeError, match="[Nn]ot fitted"):
        sg.SuperGLM(family="gaussian", terms=[sg.s("x")]).to_c()


def test_a_link_of_the_users_own_is_refused_by_name():
    """The inverse of a link written in Python has no C, and would be left out in silence."""

    class Shifted(LogLink):
        def inverse(self, eta):
            return np.exp(eta) + 1.0

        def reml_curvature(self, counterpart):
            return "fisher"

    X, _, rng = _data()
    model = _fit([sg.s("x", k=6)], "gamma", Shifted(), X, 1.0 + rng.gamma(5, 0.4, N))
    with pytest.raises(NotImplementedError, match="link Shifted.*'log'"):
        model.to_c()


def test_settings_that_cannot_be_met_are_refused():
    """A name that is not C would give a file that does not compile."""
    model = _fit([sg.s("x", k=8)])
    for name in ("2nd", "a-b", "", "double", "exp", "a" * 40, None):
        with pytest.raises(ValueError, match="name="):
            model.to_c(name=name)


def test_a_curve_that_is_not_cubic_pieces_is_refused(monkeypatch):
    """A term that predicts by another rule than its knots say would be written as its knots say."""
    model = _fit([sg.s("x", k=8)])
    spec = model._specs["x"]
    score = type(spec).score
    monkeypatch.setattr(type(spec), "score", lambda self, x, beta: np.sin(9 * score(self, x, beta)))
    with pytest.raises(ValueError, match="reads 'x' as cubic pieces.*export_rating_tables"):
        model.to_c()


PAST = {
    "is level": sg.s("x", k=8),
    "carries on straight": sg.s("x", k=8, extrapolation="extend"),
    "carries on as a cubic": sg.s("x", kind="ps", k=8, extrapolation="extend"),
}


def test_a_level_or_straight_side_is_exactly_so():
    """The rounding of the values a side is read from would tilt it, and far out move the score."""
    rng = np.random.default_rng(0)
    for slope in (0.0, 0.3):

        def read(x):
            inside = np.clip(x, 0, 1)
            return (inside**3 + slope * (x - inside)) * (1 + rng.uniform(-2e-16, 2e-16, len(x)))

        rows = _c_parts._pieces("x", read, [0.0, 1.0], 3, 1.0)[0]
        assert np.all(rows[[0, -1], 3:] == 0.0)
        assert np.all(rows[[0, -1], 2] == 0.0) if slope == 0.0 else np.all(rows[[0, -1], 2] > 0.29)


@pytest.mark.parametrize("does", PAST)
def test_the_head_says_where_a_curve_was_fitted_and_what_it_does_past_that(does):
    """A reader would take the curve to stop, or to run on, where it does the other."""
    x = _data()[0]["x"]
    says = re.search(r'"x"\. (.*)', _fit([PAST[does]]).to_c())[1]
    assert f"fitted from {x.min():.6g} to {x.max():.6g}" in says
    assert f"below {x.min():.6g} it {does}, above {x.max():.6g} it {does}" in says
