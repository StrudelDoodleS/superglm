"""Rating tables of a model with an interaction on a stretch of a term.

Read as the sheet is read, from its printed keys: the interaction's factor is exactly
1.0 outside the stretch, and the tables multiply to what ``predict`` gives.
"""

import re

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm.diagnostics.exact_banding import exact_bands

PAIR = "DrivAge:Area"
STRATEGIES = ("exposure_quantile", "uniform", "winsorized", "exact")
BANDS = [f"B{i}" for i in range(1, 7)]


def _make_book(n):
    """Poisson, log link. Area B is 1.10 against A and a further 1.6 at 18, fading to nothing
    at 30; from 70 up it rises to a further 1.5 at 90. Ages are whole numbers."""
    rng = np.random.default_rng(20261210)
    age = np.where(rng.uniform(size=n) < 0.4, rng.integers(18, 30, n), rng.integers(30, 91, n))
    age = age.astype(float)
    area = rng.choice(["A", "B", "C"], size=n, p=[0.45, 0.35, 0.2])
    power = rng.uniform(4.0, 15.0, size=n)
    band = rng.integers(1, 7, size=n)
    eta = -0.3 + 0.8 * np.exp(-(age - 18.0) / 12.0) + 0.04 * (power - 9.5)
    eta += (area == "B") * np.log(1.10)
    eta += (area == "B") * np.log(1.6) * np.clip((30.0 - age) / 12.0, 0.0, 1.0) ** 2
    eta += (area == "B") * np.log(1.5) * np.clip((age - 70.0) / 20.0, 0.0, 1.0) ** 2
    eta += 0.06 * (power - 9.5) * (age < 26.0) + 0.2 * (area == "B") * (band <= 3)
    X = pd.DataFrame(
        {"DrivAge": age, "VehPower": power, "Area": area, "Band": [f"B{i}" for i in band]}
    )
    return X, rng.poisson(np.exp(eta)).astype(float)


@pytest.fixture(scope="module")
def book():
    return _make_book(2_500)


@pytest.fixture(scope="module")
def fitted(book):
    """A Poisson model of each list of stretches of age by area, fitted once."""
    X, y = book
    fits = {}

    def fit(*stretches):
        if stretches not in fits:
            age, area = sg.s("DrivAge", k=10), sg.cat("Area", base="A")
            pairs = [
                sg.interaction(age if s is None else getattr(age, s[0])(*s[1:]), area, name=str(s))
                for s in stretches
            ]
            model = sg.SuperGLM(family="poisson", terms=[age, area, *pairs])
            fits[stretches] = model.fit_reml(X, y)
        return fits[stretches]

    return fit


BELOW, ABOVE, WITHIN = ("below", 30), ("above", 70), ("within", 25, 70)


def _outside(stretch, values):
    """Which ``values`` a stretch leaves outside, its named ends included."""
    word, *ends = stretch
    if word == "within":
        return (values <= ends[0]) | (values >= ends[1])
    return values >= ends[0] if word == "below" else values <= ends[0]


def _payload(model, book, **options):
    X, y = book
    return model.rating_table_payload(X, y, **{"impact_bins": (), **options})


def _block(payload, name):
    return next(b for b in (*payload.main_effects, *payload.interactions) if b.name == str(name))


def _edges(block):
    """The lower bound of each printed band, and the upper bound of the last."""
    keys = [re.fullmatch(r"\[(.+), (.+)[)\]]", key).groups() for key in block.table.iloc[:, 0]]
    return np.array([float(lo) for lo, _ in keys] + [float(keys[-1][1])])


def _read(block, values, column="Relativity"):
    """The factor each value reads: the last band that starts at or below it, or the first."""
    row = np.searchsorted(_edges(block)[:-1], values, side="right") - 1
    return block.table[column].to_numpy()[np.maximum(row, 0)]


def _both_sides(*ends):
    """Each end and the doubles next to it."""
    return [v for end in ends for v in (np.nextafter(end, 0.0), end, np.nextafter(end, np.inf))]


# Ends, values between two of the frame's ages, and values past its youngest and oldest.
LOOKED_UP = np.array(
    [*_both_sides(25.0, 30.0, 70.0), 5.0, 18.0, 18.5, 27.5, 29.9, 30.1, 47.3, 70.4, 90.0, 140.0]
)


@pytest.mark.parametrize(
    "stretch, n_bins, strategy",
    [
        (stretch, (6, 150)[(i + j) % 2], strategy)
        for i, stretch in enumerate((BELOW, ABOVE, WITHIN))
        for j, strategy in enumerate(STRATEGIES)
    ],
    ids=lambda value: value[0] if isinstance(value, tuple) else str(value),
)
def test_the_factor_is_exactly_one_outside_the_stretch(book, fitted, stretch, n_bins, strategy):
    payload = _payload(fitted(stretch), book, n_bins=n_bins, bin_strategy=strategy)
    block = _block(payload, stretch)
    outside = _outside(stretch, LOOKED_UP)
    for level in "ABC":
        assert np.all(_read(block, LOOKED_UP[outside], level) == 1.0)
    inside = {"below": [18.0, 22.0], "above": [86.0, 90.0], "within": [44.0, 50.0]}[stretch[0]]
    assert np.all(np.abs(_read(block, inside, "B") - 1.0) > 0.01)
    # The main effect and the interaction carry the same bands.
    assert list(block.table.iloc[:, 0]) == list(_block(payload, "DrivAge").table.iloc[:, 0])


def _product(payload, model, frame):
    """What the tables multiply to on each row of ``frame``, with one-way keys read as printed."""
    out = np.full(len(frame), payload.base_relativity)
    for block in payload.main_effects:
        column = frame[block.name]
        if block.kind == "categorical":
            out *= block.table.set_index(block.name)["Relativity"][column].to_numpy()
        else:
            out *= _read(block, column.to_numpy())
    for block in payload.interactions:
        left, right = (
            frame[parent] for parent in model._interaction_specs[block.name].parent_names
        )
        for level in right.unique():
            rows = (right == level).to_numpy()
            out[rows] *= _read(block, left[rows].to_numpy(), str(level))
    return out


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("stretch", [BELOW, ABOVE, WITHIN], ids=lambda s: s[0])
def test_the_tables_multiply_to_the_prediction(book, fitted, stretch, strategy):
    """With a band for every age of the book the tables are the model at each, and near it
    between them, where the book has no row and the stretch's own edge leaves a band empty."""
    model = fitted(stretch)
    payload = _payload(model, book, bin_strategy=strategy, band_max_error=1e-9)
    # Below the wide band in which the winsorized strategy puts the oldest twentieth.
    ages = np.arange(18.0, 84.0)
    for at, rtol in ((ages, 1e-8), (np.array([30.2, 70.2]), 0.03)):
        frame = pd.DataFrame({"DrivAge": np.tile(at, 3), "Area": np.repeat(list("ABC"), len(at))})
        np.testing.assert_allclose(_product(payload, model, frame), model.predict(frame), rtol=rtol)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("strategy", STRATEGIES[:3])
@pytest.mark.parametrize("n_bins", [7, 40])
def test_a_stretch_adds_its_ends_to_the_bands_and_moves_none(book, fitted, n_bins, strategy):
    """Pins that a stretch adds edges only at its two endpoints without moving the underlying bands."""
    # Disable curve-variation splits so only the stretch endpoints are added.
    options = {"n_bins": n_bins, "bin_strategy": strategy, "band_max_error": 1.0}
    whole, part = (
        _edges(_block(_payload(fitted(s), book, **options), "DrivAge")) for s in (None, WITHIN)
    )
    added = [26.0, 70.0]  # the first whole age above 25, and the first past the stretch
    np.testing.assert_array_equal(part, np.union1d(whole, added))


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_the_bands_carry_every_end_of_several_stretches(book, fitted, strategy):
    """Two stretches of one pair beside the whole-term interaction: one set of bands for all."""
    stretches = (None, BELOW, WITHIN)
    model = fitted(*stretches)
    payload = _payload(model, book, n_bins=12, bin_strategy=strategy)
    blocks = [_block(payload, name) for name in ("DrivAge", *stretches)]
    assert len({tuple(block.table.iloc[:, 0]) for block in blocks}) == 1
    assert {30.0, 26.0, 70.0} <= set(_edges(blocks[0]))
    for block, stretch in zip(blocks[2:], stretches[1:]):
        assert np.all(_read(block, LOOKED_UP[_outside(stretch, LOOKED_UP)], "B") == 1.0)
    # The sheet's measured change is the change these tables make.
    X, y = book
    swept = model.discretization_impact(
        X, y, n_bins=12, bin_strategy=strategy, features=["DrivAge", *map(str, stretches)]
    )
    np.testing.assert_allclose(_product(payload, model, X), swept.predictions, rtol=1e-10)


@pytest.mark.parametrize("strategy", STRATEGIES)
@pytest.mark.parametrize("stretch, ages", [(BELOW, (18, 25)), (ABOVE, (80, 90))])
def test_a_frame_that_stops_short_of_an_end_still_has_its_edge(
    book, fitted, stretch, ages, strategy
):
    """Exported on rows that all lie inside, the tables still read 1.0, and the main
    effect's own curve, at the end and past it."""
    X, y = book
    rows = X["DrivAge"].between(*ages)
    model, end = fitted(stretch), float(stretch[1])
    payload = _payload(model, (X[rows], y[rows]), bin_strategy=strategy, n_bins=20)
    past = np.array([end, end + 20.0 if stretch == BELOW else end - 20.0])
    assert np.all(_read(_block(payload, stretch), past, "B") == 1.0)
    frame = pd.DataFrame({"DrivAge": [end, end], "Area": ["A", "B"]})
    np.testing.assert_allclose(_product(payload, model, frame), model.predict(frame), rtol=1e-10)


@pytest.fixture(scope="module")
def fractional_age_fit(book):
    X, y = book
    X = X.assign(DrivAge=X["DrivAge"] + np.where(X["DrivAge"] == 40.0, 0.5, 0.0))
    age, area = sg.s("DrivAge", k=10), sg.cat("Area", base="A")
    terms = [age, area, sg.interaction(age.above(70), area)]
    return sg.SuperGLM(family="poisson", terms=terms).fit(X, y), X, y


@pytest.mark.parametrize("strategy", STRATEGIES)
def test_a_column_that_is_not_whole_numbers_has_its_edge_just_past_the_start(
    fractional_age_fit, strategy
):
    """The start itself reads 1.0 and the next number inside does not share its band."""
    model, X, y = fractional_age_fit
    block = _block(_payload(model, (X, y), n_bins=9, bin_strategy=strategy), PAIR)
    start = next(edge for edge in _edges(block) if edge > 70.0)
    assert start - 70.0 < 1e-12
    assert np.all(_read(block, [69.9, 70.0], "B") == 1.0) and _read(block, [start], "B") != 1.0


def test_an_end_on_the_first_or_last_value_of_the_book(book, fitted):
    for stretch, end in ((("below", 90), 90.0), (("above", 18), 18.0)):
        for strategy in STRATEGIES:
            payload = _payload(fitted(stretch), book, n_bins=9, bin_strategy=strategy)
            block = _block(payload, stretch)
            past = end + 10.0 if end == 90.0 else end - 10.0
            assert np.all(_read(block, [end, past], "B") == 1.0)
            assert _edges(block)[0] == 18.0 and _edges(block)[-1] == 90.0


def test_a_budget_that_cannot_hold_the_edges_is_refused(book, fitted):
    X, y = book
    model = fitted(WITHIN)
    said = r"needs at least 3 bands on 'DrivAge'.*n_bins allows 2\. Raise n_bins"
    with pytest.raises(ValueError, match=said):
        model.rating_table_payload(X, y, n_bins=2, impact_bins=(), bin_strategy="exact")
    with pytest.warns(UserWarning, match="the limit was widened"):
        payload = _payload(model, book, n_bins=3, bin_strategy="exact")
    edges = _edges(_block(payload, "DrivAge"))
    assert edges.tolist() == [18.0, 26.0, 70.0, 90.0]


def test_exact_bands_start_at_each_break():
    """Against every banding that starts a band at each break: the fewest bands that hold the
    tolerances, then the least squared error."""
    rng = np.random.default_rng(1)
    for _ in range(100):
        n = int(rng.integers(2, 9))
        s, w = np.cumsum(rng.normal(0.0, 0.3, n)), rng.uniform(0.1, 3.0, n)
        tol = rng.uniform(0.1, 0.5, n)
        breaks = np.flatnonzero(rng.random(n) < 0.3)
        best = []
        for code in range(2 ** (n - 1)):
            starts = np.flatnonzero([1, *((code >> i) & 1 for i in range(n - 1))])
            if not np.isin(breaks, starts).all():
                continue
            bands = np.split(np.arange(n), starts[1:])
            gaps = [s[b] - np.average(s[b], weights=w[b]) for b in bands]
            if all(len(b) == 1 or np.all(np.abs(g) <= tol[b]) for b, g in zip(bands, gaps)):
                error = sum(np.sum(w[b] * g**2) for b, g in zip(bands, gaps))
                best.append((len(starts), error, starts.tolist()))
        result = exact_bands(s, w, tol, max_bands=n, breaks=breaks)
        assert result.starts.tolist() == min(best)[2]


def test_exact_bands_do_not_crowd_at_the_end():
    """The curve and its standard error fall to nothing together at 30: beside an exact main
    effect, held to that error alone, each age near the end asks for a band of its own."""
    rng = np.random.default_rng(5)
    n = 4_000
    age = np.where(rng.uniform(size=n) < 0.5, rng.uniform(18, 30, n), rng.uniform(30, 90, n))
    age[:30] = 30.0 - 10.0 ** rng.uniform(-9, -1, 30)
    area = rng.choice(["A", "B"], n)
    eta = 3.0 + 0.8 * np.exp(-(age - 18.0) / 12.0)
    eta += (area == "B") * np.log(2.2) * np.clip((30.0 - age) / 12.0, 0.0, 1.0) ** 2
    X = pd.DataFrame({"DrivAge": age, "Area": area})
    y = rng.poisson(np.exp(eta)).astype(float)
    term, by = sg.s("DrivAge", k=12), sg.cat("Area", base="A")
    terms = [term, by, sg.interaction(term.below(30), by)]
    model = sg.SuperGLM(family="poisson", terms=terms).fit(X, y)
    payload = _payload(model, (X, y), bin_strategy="exact", continuous_kind="ppform")
    edges = _edges(_block(payload, PAIR))
    assert np.count_nonzero((edges > 29.9) & (edges < 30.0)) <= 2


def test_a_held_level_is_exported_as_it_is_predicted(book):
    """B has no claim from 26 to 29: its curve is held at 25 and brought down to 1.0 at 30."""
    from superglm.diagnostics.separation import SeparationWarning

    X, y = book
    y = np.where((X["Area"] == "B") & X["DrivAge"].between(26, 29), 0.0, y)
    age, area = sg.s("DrivAge", k=10), sg.cat("Area", base="A")
    model = sg.SuperGLM(family="poisson", terms=[age, area, sg.interaction(age.below(30), area)])
    with pytest.warns(SeparationWarning, match="tapered to 1.0 at DrivAge 30"):
        model.fit(X, y)
    frame = pd.DataFrame({"DrivAge": np.arange(18.0, 60.0), "Area": "B"})
    for strategy in STRATEGIES:
        payload = _payload(model, (X, y), bin_strategy=strategy, band_max_error=1e-9)
        product = _product(payload, model, frame)
        np.testing.assert_allclose(product, model.predict(frame), rtol=1e-8)
        assert np.all(_read(_block(payload, PAIR), [30.0, 35.5, 100.0], "B") == 1.0)


# ── Ordered terms and tensors ─────────────────────────────────────────────────


def _band():
    return sg.term("Band", sg.OrderedCategorical(order=BANDS, basis=sg.Spline(k=5)))


def test_a_set_of_levels_by_levels_is_exact():
    # Needs 8,000 rows so the B1..B3 Band:Area cells stay clearly above 1.01.
    large = _make_book(8_000)
    X, y = large
    band, area = _band(), sg.cat("Area", base="A")
    model = sg.SuperGLM(
        family="poisson", terms=[band, area, sg.interaction(band.below("B3"), area)]
    )
    model.fit_reml(X, y)
    payload = _payload(model, large)
    cells = _block(payload, "Band:Area").table.set_index("Band")
    assert np.all(cells.loc[["B4", "B5", "B6"], ["A", "B", "C"]] == 1.0)
    assert np.all(cells.loc[["B1", "B2", "B3"], "B"] > 1.01)
    main, by = (_block(payload, c).table.set_index(c)["Relativity"] for c in ("Band", "Area"))
    for level in "ABC":
        predicted = model.predict(pd.DataFrame({"Band": BANDS, "Area": level}))
        product = payload.base_relativity * main[BANDS] * by[level] * cells.loc[BANDS, level]
        np.testing.assert_allclose(product, predicted, rtol=1e-10)


def _nearest(grid, x):
    """Each value's nearest printed node, a tie to the lower."""
    right = np.clip(np.searchsorted(grid, x), 1, len(grid) - 1)
    return np.where(x - grid[right - 1] <= grid[right] - x, right - 1, right)


def _cells(block, x1, x2):
    """The cells read at each of ``x1`` by each of ``x2``."""
    rows = block.table.iloc[:, 0].astype(float).to_numpy()
    columns = np.array([float(c) for c in block.table.columns[1:]])
    cells = block.table.iloc[:, 1:].to_numpy()
    return cells[np.ix_(_nearest(rows, np.asarray(x1)), _nearest(columns, np.asarray(x2)))]


@pytest.fixture(scope="module")
def tensor_stretch_fit(book):
    X, y = book
    age, power = sg.s("DrivAge", k=7), sg.s("VehPower", k=6)
    pair = sg.interaction(age.below(26), power.within(5.0, 11.3))
    return sg.SuperGLM(family="poisson", terms=[age, power, pair]).fit(X, y)


@pytest.mark.parametrize("n_bins", [4, 60])
def test_a_tensors_cells_are_exactly_one_outside_either_stretch(book, tensor_stretch_fit, n_bins):
    X, y = book
    model = tensor_stretch_fit
    block = _block(_payload(model, book, n_bins=n_bins), "DrivAge:VehPower")
    ages = np.array([*_both_sides(26.0), 10.0, 18.0, 21.5, 60.0, 120.0])
    powers = np.array([*_both_sides(5.0, 11.3), 1.0, 4.0, 7.0, 8.1, 14.9, 30.0])
    cells = _cells(block, ages, powers)
    outside = (ages >= 26.0)[:, None] | (powers <= 5.0) | (powers >= 11.3)
    assert np.all(cells[outside] == 1.0)
    # The sheet measures the cells the block prints.
    sheet = model.discretization_impact(X, y, n_bins=n_bins, features=[block.name])
    swept = sheet.interaction_tables[block.name]["relativity"]
    np.testing.assert_allclose(swept, block.table.iloc[:, 1:].to_numpy().ravel(), rtol=1e-12)
    spec = model._interaction_specs["DrivAge:VehPower"]
    beta = np.concatenate(
        [model.result.beta[g.sl] for g in model._groups if g.feature_name == block.name]
    )
    if n_bins == 60:
        own = np.exp(spec.score(np.repeat(ages, len(powers)), np.tile(powers, len(ages)), beta))
        np.testing.assert_allclose(cells, own.reshape(cells.shape), rtol=0.05)
        assert np.abs(cells - 1.0).max() > 0.1


@pytest.fixture(scope="module")
def ordered_tensor_fit(book):
    X, y = book
    band, power = _band(), sg.s("VehPower", k=6)
    pair = sg.interaction(band.within("B2", "B4"), power)
    return sg.SuperGLM(family="poisson", terms=[band, power, pair]).fit(X, y)


@pytest.mark.parametrize("n_bins", [4, 50])
def test_a_tensor_on_a_set_of_levels_reads_each_level_on_its_side(book, ordered_tensor_fit, n_bins):
    X, y = book
    model = ordered_tensor_fit
    block = _block(_payload(model, book, n_bins=n_bins), "Band:VehPower")
    scores = model._specs["Band"]._map_to_numeric(np.array(BANDS, dtype=object))
    powers = block.table.columns[1:].astype(float).to_numpy()
    assert list(block.table["Band"]) == BANDS and len(powers) == n_bins
    cells = block.table.iloc[:, 1:].to_numpy()
    assert np.all(cells[[0, 4, 5]] == 1.0)
    spec = model._interaction_specs[block.name]
    beta = np.concatenate(
        [model.result.beta[g.sl] for g in model._groups if g.feature_name == block.name]
    )
    own = np.exp(spec.score(np.repeat(scores, len(powers)), np.tile(powers, 6), beta))
    np.testing.assert_allclose(cells, own.reshape(cells.shape), rtol=1e-10)


def test_a_class_that_draws_its_own_table_is_refused(book):
    class Drawn(sg.TensorInteraction):
        pass

    X, y = book
    age, power = sg.s("DrivAge", k=7), sg.s("VehPower", k=6)
    terms = [age, power, sg.interaction(age.below(30), power)]
    model = sg.SuperGLM(family="poisson", terms=terms).fit(X, y)
    model._interaction_specs["DrivAge:VehPower"].__class__ = Drawn
    with pytest.raises(NotImplementedError, match="table of a Drawn has no edge at a stretch end"):
        model.rating_table_payload(X, y)
