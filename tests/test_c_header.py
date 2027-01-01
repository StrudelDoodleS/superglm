"""``SuperGLM.to_c()`` scores a row in C as ``predict`` does.

If these tests fail, a system that scores from the header returns another number than the model, or
a header with a user's column and level names in it does not compile.
"""

import ctypes
import math
import pickle
import re
import shutil
import subprocess
import warnings

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.export import _c_parts, c_tables
from superglm.export._c_parts import Input, Part
from superglm.links import LogLink, NegativeBinomialLink, PowerLink

CC = next((found for name in ("cc", "gcc", "clang") if (found := shutil.which(name))), None)
CXX = next((found for name in ("c++", "g++", "clang++") if (found := shutil.which(name))), None)
needs_cc = pytest.mark.skipif(CC is None, reason="no C compiler (cc, gcc or clang) here")
STRICT = "-Wall -Wextra -pedantic -Werror -Wconversion -Wshadow -Wdouble-promotion".split()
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
        "-Wdeclaration-after-statement",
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
    code = re.sub(r"/\*.*?\*/|^#[^\n]*", "", text, flags=re.S | re.M)
    # Under STRICT, clang refuses uncast float NAN or INFINITY (-Wdouble-promotion) and an idle
    # ``x = x;`` (-Wall), where gcc stays silent; check the text so gcc-only runs catch both.
    assert not re.search(r"(?<!\(double\))\b(NAN|INFINITY)\b|\b(\w+) = \2;", code)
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
    for name, column in re.findall(r'^ \*   (\w+): "(.*?)", ', text, re.M):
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
    says = dict(re.findall(r'^ \*   (\w+): "\w+", (.*)$', model.to_c(), re.M))
    assert "one below 0 returns NAN; a blank is SCORE_AREA_MISSING" in says["area"]
    assert "one below 0, as for a blank, returns NAN" in says["firm"]
    # predict refuses these; the header has no number for them.
    wrong = rows.head(5).assign(x=1.0, z=2020.0, area="east", band="east", firm="f1")
    for text in (model.to_c(), model.to_c(within=0.1)):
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
    tables = _call(model.to_c(within=0.5), given, tmp_path)
    np.testing.assert_array_equal(np.isnan(tables), np.isnan(want))


@needs_cc
@pytest.mark.parametrize("within", [None, 0.1])
def test_a_turn_that_rounds_below_its_own_start(within, tmp_path):
    """Just past the end of a turn, the value read back would fall before the curve and have no answer."""
    low, high = -3.0, 1.15
    assert high - (high - low) < low
    X, lift, rng = _data()
    X["x"] = rng.uniform(low, high, N)
    turn = sg.s("x", k=8, period=high - low, boundary=(low, high), extrapolation="wrap")
    model = _fit([turn], X=X, y=np.sin(X["x"]) + rng.normal(0, 0.1, N))
    rows = pd.DataFrame({"x": [np.nextafter(high, np.inf), low, high, high + 1, low - 9]})
    got = _scored(model, rows, tmp_path, within=within)
    assert np.max(np.abs(got - model.predict(rows))) < (within or 1e-12)


@needs_cc
def test_grouped_levels_and_a_named_group_for_new_ones(tmp_path):
    """A merged level would lose its group's effect, or a new one the group it is sent to."""
    X = _data()[0]
    grouping = sg.collapse_levels(X["area"], groups={"coast": ["east", "west"]})
    model = _fit([sg.s("x", k=8), sg.cat("area", grouping=grouping, unseen="coast")])
    rows = X.assign(area=X["area"].where(X.index % 3 > 0, "nowhere"))
    _same(_scored(model, rows, tmp_path), model.predict(rows))


@needs_cc
@pytest.mark.parametrize("unseen", ["error", "base"])
def test_a_level_named_like_no_other_is_not_what_a_new_one_reads(unseen, tmp_path):
    """The label asked for to learn what a new level reads would be one of the model's own."""
    X, _, rng = _data()
    X["area"] = X["area"].replace("east", "\0 any other level")
    y = 5.0 * (X["area"] == "\0 any other level") + rng.normal(0, 0.1, N)
    model = _fit([sg.cat("area", unseen=unseen, base="north")], X=X, y=y)
    got = _call(model.to_c(), [[99]], tmp_path)
    new = pd.DataFrame({"area": ["nowhere"]})
    if unseen == "error":
        assert np.isnan(got).all()
    else:
        _same(got, model.predict(new))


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
    with pytest.raises(NotImplementedError, match="x:area.*look-up table.*Leave within= out"):
        model.to_c(within=0.1)


@needs_cc
@pytest.mark.parametrize("flat", [False, True])
def test_a_level_held_past_its_last_claim(flat, tmp_path):
    """The curve of a level with no claims past a value would run on instead of holding there.

    A stretch where its curve is flat bends the way back to none.
    """
    X, _, rng = _data()
    X = pd.concat([X] * 5, ignore_index=True).assign(x=rng.uniform(0, 10, 5 * N))
    y = rng.poisson(np.exp(0.4 * np.sin(X["x"]))).astype(float)
    y[(X["area"] == "west") & (X["x"] > 6)] = 0.0
    rule = sg.Constraint.fit.flat.within(7.5, 8.5).with_interactions if flat else None
    curve, area = sg.s("x", k=9, constraint=rule), sg.cat("area", base="north")
    crossed = sg.interaction(curve.below(9.5) if flat else curve, area)
    model = _fit([curve, area, crossed], "poisson", None, X, y)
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
@pytest.mark.parametrize("within", [None, 0.01])
def test_an_offset_is_the_last_argument_and_a_term_on_it_reads_it(within, tmp_path):
    """The offset would be left out, or the smooth of the offset read something else."""
    X, lift, rng = _data()
    offset = rng.normal(0, 0.5, N)
    y = rng.poisson(np.exp(0.3 * lift + offset)).astype(float)
    model = _fit([sg.s("x", k=6), sg.offset_smooth(k=6)], "poisson", None, X, y, offset)
    got = _scored(model, X, tmp_path, offset, within=within)
    want = model.predict(X, offset=offset)
    assert np.max(np.abs(np.log(got) - np.log(want))) < (within or 1e-12)
    text = model.to_c(within=within)
    assert "double score(double x, double offset)" in text
    assert re.search(r'offset: "\(offset\)", added to the linear predictor.* curve fitted', text)
    assert np.isnan(_call(text, [np.zeros(3), [np.inf, -np.inf, np.nan]], tmp_path)).all()


@needs_cc
@pytest.mark.parametrize("within", [None, 0.05])
@pytest.mark.parametrize("past", ["error", "wrap"])
def test_a_smooth_of_the_offset_stops_or_turns_and_the_offset_does_not(past, within, tmp_path):
    """An offset ``predict`` refuses would score, or one read round the circle be added so."""
    X, lift, rng = _data()
    offset = rng.uniform(0, 5, N)
    ends = {"period": 5, "boundary": (0, 5)} if past == "wrap" else {}
    smooth = sg.offset_smooth(k=6, extrapolation=past, **ends)
    y = rng.poisson(np.exp(0.3 * lift + 0.3 * offset)).astype(float)
    model = _fit([sg.s("x", k=6), smooth], "poisson", None, X, y, offset)
    asked = np.array([offset.min(), 2.5, offset.max(), -2.5, offset.min() - 1e-4, 5.0001, 7.5])
    rows, want = X.head(1), []
    for value in asked:
        try:
            want.append(model.predict(rows, offset=np.array([value]))[0])
        except ValueError:
            want.append(np.nan)
    assert np.isnan(want).tolist() == [False] * 3 + [past == "error"] * 4
    got = _scored(model, X.head(1).loc[[0] * 7], tmp_path, asked, within=within)
    np.testing.assert_array_equal(np.isnan(got), np.isnan(want))
    assert np.nanmax(np.abs(np.log(got) - np.log(want))) < (within or 1e-12)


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
    assert np.max(np.abs(np.log(_scored(model, rows, tmp_path, within=0.01)) - want)) < 0.01
    says = "a straight line from 0.0; below that it is level, above it carries on straight."
    assert f'x: "x", {says}' in model.to_c()


def _worst(text, X, rng, n=20_000):
    """Rows at the edges, middles and inner points of the cells the header has, and far beyond."""
    rows = X.sample(n, replace=True, random_state=2).reset_index(drop=True)
    reads = r"score_cells\((?:score_turn\()?(\w+)(?:, [^()]*\))?, ([-\d.e+]+)\)"
    for name, scale in re.findall(reads, text):
        width, low, high = 1 / float(scale), X[name].min(), X[name].max()
        edges = np.arange(np.floor(low / width) - 1, np.floor(high / width) + 3) * width
        places = [
            edges,
            np.nextafter(edges, -np.inf),
            *(edges + width * s for s in (0.2, 0.5, 0.8)),
        ]
        places += [rng.uniform(5 * low - 4 * high, 5 * high - 4 * low, 500), [0.0, -5e-324]]
        rows[name] = rng.choice(np.concatenate(places), n)
    return rows


WITHIN = {
    "jump": sg.s("x", k=8).jump(at=1),
    "straight": sg.s("x", k=8, extrapolation="extend", missing="level"),
    "closed": sg.s("x", k=8, period=8, extrapolation="wrap"),
    "cubic": sg.s("x", kind="ps", k=8, extrapolation="extend"),
}


@needs_cc
@pytest.mark.parametrize("kind", WITHIN)
@pytest.mark.parametrize("within", [1e-1, 1e-2, 1e-3, 1e-4, 1e-5])
def test_tables_are_never_further_than_they_say(kind, within, tmp_path):
    """The stated largest gap would not be the largest, on rows chosen to find it out."""
    (X, _, rng), term = _data(), WITHIN[kind]
    if kind == "straight":
        X.loc[::9, "x"] = np.nan
    model = _fit([term, sg.term("z", sg.Numeric()), sg.cat("area"), sg.re("firm")], X=X)
    text = model.to_c(within=within)
    stated = _stated(text)
    assert stated <= within
    rows = _worst(text, X, rng)
    got, want = _call(text, _arguments(text, rows), tmp_path), model.predict(rows)
    gap = np.abs(got - want)
    assert np.nanmax(gap) <= stated
    assert np.nanmax(gap) > 0.3 * stated  # and no looser than it need be
    # Only a curve that is not level past its ends has rows without an answer, past those it states.
    ends = re.search(r'"x", .* score\(\) answers from (\S+) up to (\S+), that', text)
    low, high = map(float, ends.groups()) if ends else (-np.inf, np.inf)
    past = (rows["x"] < low - 1e-4) | (rows["x"] > high + 1e-4)
    near = (rows["x"] < low + 1e-4) | (rows["x"] > high - 1e-4)
    assert past.any() == (kind in ("cubic", "straight"))
    assert np.isnan(got[past]).all() and np.isfinite(got[~near]).all()


def _stated(text):
    return float(re.search(r"never further than ([-\d.e]+)", text)[1])


@needs_cc
def test_a_line_keeps_its_bound_to_its_furthest_whole_number(tmp_path):
    """Far out, a line's product would leave its 64 bits, or its slope's rounding pass the gap."""
    model = _fit([sg.s("x", k=8), sg.term("z", sg.Numeric())])
    text = model.to_c(within=0.01)
    (ends,) = re.findall(r'"z", .* score\(\) answers from (\S+) up to (\S+), that end not', text)
    low, high = map(float, ends)
    far = [low, low / 2, np.nextafter(low, -np.inf), np.nextafter(high, 0), high / 2, high]
    rows = pd.DataFrame({"x": 0.0, "z": far})
    got = _call(text, _arguments(text, rows), tmp_path)
    assert np.isnan(got).tolist() == [False, False, True, False, False, True]
    assert np.nanmax(np.abs(got - model.predict(rows))) <= _stated(text)


@needs_cc
def test_columns_far_from_zero_are_counted_from_nearer(tmp_path):
    """A column of times would not fit 32 bits, and every row of it read the same cell."""
    X = _data()[0]
    X = X.assign(x=X["x"] + 1.7e9, z=X["z"] + 1.7e9)
    model = _fit([sg.s("x", k=8), sg.term("z", sg.Numeric())], X=X)
    text = model.to_c(within=0.001)
    assert len(re.findall(r"score_cells\(\([xz] - 1[\d.]+\),", text)) == 2
    got = _call(text, _arguments(text, X), tmp_path)
    assert np.max(np.abs(got - model.predict(X))) <= _stated(text)
    _same(_scored(model, X, tmp_path), model.predict(X))


@needs_cc
def test_the_value_closest_to_zero_is_below_a_jump_there(tmp_path):
    """The number just below 0 times a scale below 1 is 0, whose cell holds the curve past the jump."""
    X, _, rng = _data()
    y = 2.0 * (X["x"] >= 0) + rng.normal(0, 0.05, N)
    model = _fit([sg.s("x", k=8).jump(at=0)], X=X, y=y)
    text = model.to_c(within=0.4)
    assert float(re.search(r"score_cells\(x, ([\d.e-]+)\)", text)[1]) < 1.0
    rows = pd.DataFrame({"x": [-5e-324, -0.0, 0.0]})
    got = _call(text, _arguments(text, rows), tmp_path)
    assert np.max(np.abs(got - model.predict(rows))) <= _stated(text)


@needs_cc
@pytest.mark.parametrize("steps", [-2, -1, 1, 2, 3, 5])
def test_a_jump_beside_a_knot(steps, tmp_path):
    """A piece a few doubles wide has fewer numbers in it than a cubic has powers."""
    X, _, rng = _data()
    X["x"] = np.linspace(0, 1, N)
    knot = float(_fit([sg.s("x", kind="cr", k=11)], X=X)._specs["x"].fitted_knots[2])
    at = knot + steps * np.spacing(knot)
    y = 1.0 * (X["x"] >= at) + 0.5 * X["x"] + rng.normal(0, 0.01, N)
    model = _fit([sg.s("x", kind="cr", k=11).jump(at=at)], X=X, y=y)
    assert knot in model._specs["x"].fitted_knots
    rows = pd.DataFrame({"x": np.r_[knot + np.arange(-8, 9) * np.spacing(knot), X["x"]]})
    _same(_scored(model, rows, tmp_path), model.predict(rows))
    with pytest.raises(ValueError, match="jumps at 0.*larger|jumps at 0.*Refit"):
        model.to_c(within=0.01)


@needs_cc
@pytest.mark.parametrize("past", ["error", "wrap"])
def test_the_whole_number_core_says_where_it_has_no_answer(past, tmp_path):
    """The core, built on its own, would answer for a value that it cannot refuse or turn itself."""
    X = _data()[0]
    model = _fit([sg.s("x", k=8, extrapolation=past, period=8 if past == "wrap" else None)])
    text = model.to_c(within=0.05)
    (tmp_path / "score.h").write_text(text, encoding="ascii")
    source = """#include "score.h"
int core(int x, int *none);
int core(int x, int *none) { return (int)score_core(x, none); }
"""
    core, none = _built(source, tmp_path).core, ctypes.c_int()
    scale = float(re.search(r"score_cells\(.*, ([\d.e-]+)\), &no_answer", text)[1])
    unit = float(re.search(r"\(double\)sum \* ([\d.e-]+)", text)[1])
    ends = re.search(r"score_core\(\) answers from (\S+) up to (\S+), that", text).groups()
    low, high = (max(float(ends[0]), X["x"].min()), min(float(ends[1]), X["x"].max()))
    for x in np.linspace(low + 0.01, high - 0.01, 25):
        got = core(math.floor(x * scale), ctypes.byref(none)) * unit
        assert none.value == 0
        assert abs(got - model.predict(pd.DataFrame({"x": [x]}))[0]) <= _stated(text)
    for x in (float(ends[0]) - 0.01, float(ends[1]) + 0.01):
        core(math.floor(x * scale), ctypes.byref(none))
        assert none.value == 1


def _part(*rows):
    return Part("x", Input("x", "x", ""), (np.array(rows, dtype=float),))


def test_the_values_of_a_cell_are_all_counted():
    """A turn inside a cell, a knot in it or a jump at its end would be left out of its gap."""
    # 3 t - 4 t^3 turns at t = 1/2 with the value 1; a jump to 5 at 2, and level at 0 below 0.
    rows = _part([0, 0, 0, 0, 0], [0, 0, 3, 0, -4], [1, -1, 0, 1, 0], [2, 5, 0, 0, 0]).curves[0]
    low, high = c_tables.spread(rows, np.array([-1.0, 0.0, 1.0, 2.0, 3.0]))
    assert (low.tolist(), high.tolist()) == ([0, -1, -1, 5], [0, 1, 0, 5])
    low, high = c_tables.spread(rows, np.array([-2.0, 4.0]))
    assert (low.tolist(), high.tolist()) == ([-1], [5])


@needs_cc
@pytest.mark.parametrize("scale", [1.0, 1e-7, 1e7])
def test_a_plain_number_has_an_answer_on_every_row_it_was_fitted_on(scale, tmp_path):
    """A fine ``within=`` left most rows of the fit past the last whole number, with no score."""
    X = pd.DataFrame({"x": np.linspace(-1000, 1000, N) * scale})
    model = _fit([sg.term("x", sg.Numeric())], X=X, y=np.linspace(-1000, 1000, N))
    with pytest.raises(ValueError, match="finer than whole numbers of 32 bits") as refused:
        model.to_c(within=1e-5)
    least = float(re.search(r"Give (\S+) or more", str(refused.value))[1])
    assert 1e-5 < least < 1e-3
    for within in (least, 0.01):
        gap = np.abs(_scored(model, X, tmp_path, within=within) - model.predict(X))
        assert np.max(gap) <= within


def test_the_last_row_of_an_even_grid_has_an_answer():
    """The last row would have no score at the finest ``within=`` the refusal message names.

    On an even grid from 0 to 1, the mean can round to just under 1/2. The row at 1 would then lie
    one step past the last.
    """
    with pytest.raises(ValueError, match="finer than whole numbers of 32 bits") as refused:
        c_tables._unit([0.0], [0.5], 0.5, 6, 1e-12)
    least = float(re.search(r"Give (\S+) or more", str(refused.value))[1])
    places, _ = c_tables._unit([0.0], [0.5], 0.5, 6, least)
    line = c_tables._line(_part([np.nextafter(0.5, 0.0), 0, 1, 0, 0]), 2.0**-places)
    ends = np.floor((np.array([0.0, 1.0]) - line.origin) * 2.0**line.bits)
    assert line.first <= ends[0] and ends[1] <= line.last


@needs_cc
@pytest.mark.parametrize("slope", [0.5, 0.75, 1.0, 1.0 + 1e-13])
def test_one_cent_holds_on_amounts_up_to_two_hundred_thousand(slope, tmp_path):
    """``within=0.01`` would be refused, or accepted on one processor and refused on another.

    It is refused when a line's steps are counted as if each were worth half a unit. Rounding can
    put a slope just above 1 on one processor and not on another. If steps are half as wide
    above 1, it is refused only on the first processor.
    """
    X = pd.DataFrame({"x": np.linspace(0, 200_000, N)})
    model = _fit([sg.term("x", sg.Numeric())], X=X, y=slope * X["x"].to_numpy())
    gap = np.abs(_scored(model, X, tmp_path, within=0.01) - model.predict(X))
    assert np.max(gap) <= 0.01


@needs_cc
def test_a_slope_of_zero_is_level_however_far_out(tmp_path):
    """A term shrunk to nothing would have no answer past the last whole number of 32 bits."""
    X, _, rng = _data()
    model = sg.SuperGLM(family="gaussian", terms=[sg.term("x", sg.Numeric())], selection_penalty=99)
    model.fit(X[["x"]], rng.normal(size=N))
    assert model.result.beta.tolist() == [0.0]
    rows = pd.DataFrame({"x": [-1e300, -3e9, 0.0, 3e9, 1e300]})
    got = _scored(model, rows, tmp_path, within=0.05)
    assert np.max(np.abs(got - model.predict(rows))) < 0.05


def test_a_line_stops_at_the_last_whole_number():
    """A number past 32 bits is read as the largest there is, and would be scored as that."""
    for start in (0.0, 2.0**30 - 2, 2.0**30 - 1, 1 - 2.0**30, 2.0**40):
        line = Part("x", Input("x", "x", ""), (np.array([[start, 0, 0.75, 0, 0]]),), line=0.0)
        table = c_tables._line(line, 1.0)
        assert table.last - table.first == 2**31
        assert max(abs(table.first), abs(table.last)) < 2**31 - 1


@pytest.mark.parametrize("peak", [0.0, 1e-3, 0.9999, 1.0, 7.99, 1e6])
def test_sixteen_bits_hold_the_top_of_every_cell(peak):
    """A cell past an end tops the curve's own peak, and its entry would wrap to a negative number."""
    for within in (peak + 1) * np.geomspace(1e-7, 0.5, 40):
        places, kind = c_tables._unit([peak], [], peak, 3, within)
        most = 32767 if kind == "int16_t" else 2**31 - 1
        assert (peak + within) * 2.0**places <= most
        assert 3 * 2.0**-places / 2 < within / 2


def test_the_error_goes_where_it_saves_cells():
    """A steep curve given no more of the error than a flat one would need far more cells."""
    ramps = [_part([0, 0, 0, 0, 0], [0, 0, by, 0, 0], [1, by, 0, 0, 0]) for by in (1.0, 9.0, 80.0)]
    each = [[c_tables.tabulate(ramp, bits) for bits in range(13)] for ramp in ramps]
    for allowed in (0.7, 0.2, 0.03):
        kept = c_tables.share(ramps, allowed)
        assert sum(table.gap for table in kept) <= allowed
        even = [next(table for table in tables if table.gap <= allowed / 3) for tables in each]
        assert sum(len(t.middle) for t in kept) < 0.75 * sum(len(t.middle) for t in even)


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
    "INT32_MAX",
    "FP_NAN",
    "M_PI",
    "SIZE_MAX",
    "expf",
    "foo__bar",
    "last_",
    "RSI",
    "M-1",
    "M+1",
    "SIZE_WIDTH",
    "int_fast32_t",
]


@needs_cc
@pytest.mark.parametrize("within", [None, 0.05])
def test_no_column_or_level_can_break_the_file(within, tmp_path):
    """Text from a user's data would end a comment, start a line of C or clash with a word of it."""
    rng = np.random.default_rng(3)
    X = pd.DataFrame({name: rng.normal(size=N) for name in HOSTILE if name.strip()})
    X["levels"] = np.resize(HOSTILE, N)
    y = X.iloc[:, 0].to_numpy() + rng.normal(size=N)
    terms = [sg.term(name, sg.Numeric()) for name in X.columns[:-1]] + [sg.cat("levels")]
    model = _fit(terms, X=X, y=y)
    text = model.to_c(within=within)
    assert text.isascii()
    assert '"two<U+000A>lines<U+000D><U+000A>#error"' in text
    names = re.findall(r"^    (\w+) = \d+,? /\*", text, re.M)
    assert len({name[:63] for name in names}) == len(HOSTILE) == len(names)
    assert not re.search(
        r"\b\w*__\w*\b", re.sub(r"/\*.*?\*/|#ifdef __FAST_MATH__", "", text, flags=re.S)
    )
    assert "double RSI, " in text  # a name with no meaning in C is kept
    # Each level is found by its number, and each column by its place.
    codes = np.array([sorted(HOSTILE).index(level) for level in X["levels"]])
    got = _call(text, [*X.iloc[:, :-1].to_numpy().T, codes], tmp_path)
    assert np.max(np.abs(got - model.predict(X))) <= (within or 1e-12)
    assert re.sub(r"/\*.*?\*/", "", text, flags=re.S).count("#error") == 1  # the file's own


@needs_cc
@pytest.mark.skipif(CXX is None, reason="no C++ compiler (c++, g++ or clang++) here")
@pytest.mark.parametrize("within", [None, 0.01])
def test_the_header_is_cpp_too_and_two_fit_in_one_file(within, tmp_path):
    """A C++ program, or one with two models, could not include the header."""
    model = _fit([sg.s("x", k=8, period=5), sg.cat("area"), sg.term("z", sg.Numeric())])
    for name in ("score", "pure_premium"):
        text = model.to_c(within=within, name=name)
        assert f"static inline double {name}(double x, int area, double z)" in text
        (tmp_path / f"{name}.h").write_text(text, encoding="ascii")
    numbers = _fit([sg.s("x", k=8)])
    for name in ("eval", "Eval"):  # alike but for the case; errno.h may define E and capitals
        text = numbers.to_c(within=within, name=name)
        assert f"#define SUPERGLM_{name}_H" in text
        (tmp_path / f"{'lower' if name == 'eval' else 'upper'}.h").write_text(
            text, encoding="ascii"
        )
    main = "".join(f'#include "{each}.h"\n' for each in ("score", "pure_premium", "lower", "upper"))
    main += "double two(double x) { return score(x, SCORE_AREA_EAST, 1.0) + pure_premium(x, 0, 1.0); }\n"
    main += "double case_counts(double x) { return eval(x) + Eval(x); }\n"
    (tmp_path / "main.cpp").write_text(main, encoding="ascii")
    command = [CXX, "-std=c++11", *STRICT, "-fsyntax-only", "main.cpp"]
    built = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr


@needs_cc
@pytest.mark.parametrize("within", [None, 0.01])
def test_the_header_builds_where_isinf_takes_a_float(within, tmp_path):
    """No header would compile under MinGW on Windows when conversion warnings are errors.

    MinGW's ``isinf`` macro passes a ``double`` to a function taking a ``float``.
    """
    model = _fit([sg.s("x", k=8), sg.term("z", sg.Numeric())])
    (tmp_path / "score.h").write_text(model.to_c(within=within), encoding="ascii")
    source = """#include <math.h>
int of_a_float(float x);
#undef isinf
#define isinf(x) of_a_float(x)
#include "score.h"
double run(double x, double z);
double run(double x, double z) { return score(x, z); }
"""
    run = _built(source, tmp_path).run
    run.restype, run.argtypes = ctypes.c_double, [ctypes.c_double] * 2
    assert [math.isnan(run(x, 2020.0)) for x in (1.0, math.inf, -math.inf)] == [False, True, True]


@needs_cc
@pytest.mark.parametrize("within", [None, 0.01])
def test_a_build_with_fast_math_stops(within, tmp_path):
    """The compiler would take no number to be NAN, and a blank or refused row would have a score."""
    text = _fit([sg.s("x", k=8)]).to_c(within=within)
    (tmp_path / "score.h").write_text(text, encoding="ascii")
    command = [CC, "-std=c99", "-O2", "-ffast-math", "-fsyntax-only", "-x", "c", "score.h"]
    built = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
    assert built.returncode != 0 and "without -ffast-math" in built.stderr


def test_the_core_takes_its_inputs_in_the_functions_order():
    """A smooth of the offset comes last in the function, wherever it stands among the terms."""
    X, y, rng = _data()
    text = _fit([sg.offset_smooth(k=6), sg.s("x", k=6)], X=X, y=y, offset=rng.normal(size=N)).to_c(
        within=0.05
    )
    assert "double score(double x, double offset)" in text
    assert "score_core(int32_t x, int32_t offset, int *no_answer)" in text
    assert re.search(r"score_core\(score_cells\(x, .*\), score_cells\(offset, ", text)


@needs_cc
@pytest.mark.parametrize("within", [None, 0.05])
@pytest.mark.parametrize("kind", ["ps", "bs"])
def test_a_curve_on_a_column_of_one_value(kind, within, tmp_path):
    """It has no piece between its ends, which are one place."""
    X, _, _ = _data()
    X = X.assign(x=5.0)
    model = _fit([sg.s("x", kind=kind, k=6), sg.s("z", k=6)], X=X)
    rows = X.head(3).assign(x=[4.0, 5.0, 6.0])
    gap = np.abs(_scored(model, rows, tmp_path, within=within) - model.predict(rows))
    assert np.max(gap) <= (within or 1e-12)


@needs_cc
@pytest.mark.parametrize("within", [None, 0.05])
def test_a_model_moved_on_by_update_is_written_as_it_predicts(within, tmp_path):
    """It has no rows of its own; a level left the window, and reads as the base."""
    X, lift, rng = _data()
    X["day"], y = np.arange(N) // 25, lift + rng.normal(0, 0.2, N)
    old, new = X["day"] < 12, (X["day"] >= 12) & (X["area"] != "west")
    terms = [sg.s("x", k=8), sg.term("z", sg.Numeric()), sg.cat("area", base="east")]
    model = sg.SuperGLM(family="gaussian", terms=terms, cluster="day").fit_reml(X[old], y[old])
    model.update(X[new], y[new], last=8)
    gap = np.abs(_scored(model, X, tmp_path, within=within) - model.predict(X))
    assert np.max(gap) <= (within or 1e-12)


@needs_cc
def test_an_intercept_of_a_million_keeps_its_tables(tmp_path):
    """The sum would not fit 32 bits, and a fine ``within=`` be refused for a level that costs no cell."""
    X, lift, rng = _data()
    model = _fit([sg.s("x", k=8), sg.cat("area")], X=X, y=1e7 + lift + rng.normal(0, 0.1, N))
    text = model.to_c(within=0.01)
    assert re.search(r"int64_t sum = \d{10,}LL;", text) and "const int16_t score_x" in text
    gap = np.abs(_call(text, _arguments(text, X), tmp_path) - model.predict(X))
    assert np.max(gap) <= _stated(text)


def test_the_text_depends_on_the_model_alone():
    """Two exports of one model would differ, or carry the day or the machine they were made on."""
    model = _fit([sg.s("x", k=8), sg.cat("area"), sg.re("firm")])
    again = pickle.loads(pickle.dumps(model))
    for within in (None, 0.01):
        assert model.to_c(within=within) == model.to_c(within=within) == again.to_c(within=within)
    written = [float(v) for v in re.findall(r"[-\d.]+(?:e[-+]\d+)?(?=[,}])", model.to_c())]
    assert {repr(v) for v in model.result.beta[-12:].tolist()} <= {repr(v) for v in written}


@needs_cc
@pytest.mark.parametrize("term", [sg.s("day", k=6), sg.term("day", sg.Numeric())], ids=["s", "x"])
@pytest.mark.parametrize("within", [None, 0.05])
def test_a_date_in_milliseconds_is_no_date(term, within, tmp_path):
    """A time counted in the wrong unit would score as the last day of the fit, where ``predict`` stops."""
    X, _, _ = _data()
    X["day"] = pd.Timestamp("2024-01-01") + pd.to_timedelta(np.arange(N), unit="D")
    model = _fit([term], X=X)
    text, day = model.to_c(within=within), X["day"][9]
    asked = np.array([day.timestamp(), 1e3 * day.timestamp(), 253402300800.0, -253402300801.0])
    got = _call(text, [asked], tmp_path)
    assert abs(got[0] - model.predict(pd.DataFrame({"day": [day]}))[0]) < (within or 1e-12)
    for value, score in zip(asked[1:], got[1:]):
        try:
            model.predict(pd.DataFrame({"day": [value]}))
        except ValueError:
            assert np.isnan(score)
        else:
            assert value == 253402300800.0
    assert "a date, counted in 's' from 1970-01-01, or a duration in 's'" in text
    for end in re.findall(r"score\(\) answers from (\S+) up to (\S+),", text):
        assert np.max(np.abs(np.array(end, dtype=float))) <= 253402300800.0


def test_the_head_tells_two_ends_apart_far_from_zero():
    """Both ends of a column of seconds since 1970 would read 1.7e+09."""
    X = _data()[0]
    X = X.assign(x=1.7e9 + np.linspace(0, 1, N))
    says = re.search(r"fitted from (\S+) to (\S+);", _fit([sg.s("x", k=6)], X=X).to_c()).groups()
    assert np.max(np.abs(np.array(says, dtype=float) - [1.7e9, 1.7e9 + 1])) < 1e-4


@pytest.mark.parametrize("link", [None, "log"])
def test_the_percentage_is_of_the_stated_gap_and_for_a_log_link(link):
    """A within= of 1,000 on a book of large amounts would stop with an arithmetic error."""
    X, lift, rng = _data()
    y = 5e5 + 1e5 * lift if link is None else np.exp(lift)
    text = _fit([sg.s("x", k=8)], "gaussian", link, X, y).to_c(within=1000 if link is None else 0.1)
    share = re.search(r"\((\S+) per cent of the prediction\)", text)
    assert (share is None) == (link is None)
    if share:
        assert float(share[1]) == float(f"{100 * math.expm1(_stated(text)):.3g}")


def test_the_cap_holds_for_the_last_halving_too():
    """A header of twice the cells it may hold would be written."""
    steep = _part([0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [1, 1, 0, 0, 0])
    assert len(c_tables.share([steep], 1.01 * 2.0**-20)[0].middle) == 2**19 + 1
    with pytest.raises(ValueError, match="more than 1,048,576 cells"):
        c_tables.share([steep], 0.99 * 2.0**-20)


class _Shifted(sg.Categorical):
    """A user's own factor, which scores by its own code."""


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
    with pytest.raises(NotImplementedError, match="'area', a term of the class _Shifted"):
        _fit([sg.term("area", _Shifted())]).to_c()
    X, lift, rng = _data()
    surface = [sg.s("x", k=5), sg.s("z", k=5), sg.ti("x", "z")]  # Unsupported term on scale.
    spread = sg.SuperLSS(sg.GaussianLS(), scale=surface).fit_reml(X, lift + rng.normal(size=N))
    with pytest.raises(NotImplementedError, match="interaction 'x:z'.*Refit without this one"):
        spread.to_c()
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
    """A name that is not C, or an error no table of this kind can keep, would give a broken file."""
    model = _fit([sg.s("x", k=8).jump(at=1.3)])
    wrong = "2nd", "a-b", "", "double", "exp", "a" * 40, None, "expf", "INT32_MAX", "a__b", "score_"
    for name in (*wrong, "SIZE_WIDTH", "int_least8_t"):
        with pytest.raises(ValueError, match="name="):
            model.to_c(name=name)
    for within in (0, -1.0, np.nan, np.inf, True, "0.1"):
        with pytest.raises(ValueError, match="within= takes a number above 0"):
            model.to_c(within=within)
    with pytest.raises(ValueError, match="jumps at 1.3, and a cell can end there only"):
        model.to_c(within=0.001)
    smooth = _fit([sg.s("x", k=8)])
    with pytest.raises(ValueError, match="more than 1,048,576 cells for 'x'.*larger within="):
        smooth.to_c(within=2e-7)
    with pytest.raises(ValueError, match="finer than whole numbers of 32 bits.*Give"):
        smooth.to_c(within=1e-10)
    # A jump between two cells is never in the way, however large.
    y = 5.0 * (_data()[0]["x"] >= 1.0) + _data()[1]
    with pytest.raises(ValueError, match="more than 1,048,576 cells for 'x'.*larger within="):
        _fit([sg.s("x", k=8).jump(at=1.0)], y=y).to_c(within=2e-6)
    with pytest.raises(ValueError, match="jumps at 1.3, and a cell can end there only"):
        _fit([sg.s("x", k=8).jump(at=1.0).jump(at=1.3)], y=y).to_c(within=0.001)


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

        rows = _c_parts._pieces("x", read, ([0.0, 1.0], (3, int(slope > 0)), None, None), 1.0)[0]
        assert np.all(rows[[0, -1], 3:] == 0.0)
        assert np.all(rows[[0, -1], 2] == 0.0) if slope == 0.0 else np.all(rows[[0, -1], 2] > 0.29)


@pytest.mark.parametrize("does", PAST)
def test_the_head_says_where_a_curve_was_fitted_and_what_it_does_past_that(does):
    """A reader would take the curve to stop, or to run on, where it does the other."""
    x = _data()[0]["x"]
    says = re.search(r'"x", (.*)', _fit([PAST[does]]).to_c())[1]
    assert f"fitted from {x.min()} to {x.max()}; below that it {does}, above it {does}." in says
