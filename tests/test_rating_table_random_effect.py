"""Rating-table export for RandomEffect terms: one factor per fitted level and a trailing unlisted-level row."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from openpyxl import load_workbook

import superglm as sg
from superglm.export.rating_tables import ANY_OTHER, build_rating_table_payload

NEW_REGION, NEW_BROKER = "R7", 129


def _book(n=3_000):
    """Return a synthetic book with text and integer group labels, plus a mask holding out one level of each."""
    rng = np.random.default_rng(20261225)
    X = pd.DataFrame(
        {
            "area": rng.choice(["A", "B", "C"], n),
            "region": rng.choice([f"R{i}" for i in range(8)], n),
            "broker": rng.integers(100, NEW_BROKER + 1, n),
        }
    )
    region, broker = rng.normal(0, 0.4, 8), rng.normal(0, 0.3, 30)
    eta = (
        -0.3 + 0.3 * (X.area == "B") + region[X.region.str[1].astype(int)] + broker[X.broker - 100]
    )
    seen = ((X.region != NEW_REGION) & (X.broker != NEW_BROKER)).to_numpy()
    return X, rng.poisson(np.exp(eta)).astype(float), seen


def _poisson(unseen="population"):
    X, y, seen = _book()
    terms = [sg.cat("area"), sg.re("region", unseen=unseen), sg.re("broker", unseen=unseen)]
    return sg.SuperGLM(family="poisson", terms=terms).fit_reml(X[seen], y[seen]), X, y, seen


def _read(sheet):
    """Return the base relativity and each block from a saved sheet as ``{term: [(level, factor, weight), ...]}``."""
    rows = list(sheet.iter_rows(values_only=True))
    starts = [at for at, header in enumerate(rows[6]) if header == "Relativity"]
    blocks = {
        rows[6][at - 1]: [row[at - 1 : at + 2] for row in rows[7:] if row[at] is not None]
        for at in starts
    }
    return rows[1][2], blocks


def _rate(sheet, X):
    """Rate ``X`` from a saved sheet, sending any unlisted level to ``ANY_OTHER``."""
    base, blocks = _read(sheet)
    product = np.full(len(X), base)
    for term, rows in blocks.items():
        factor = {level: value for level, value, _ in rows}
        product *= [factor[value if value in factor else ANY_OTHER] for value in X[term]]
    return product


@pytest.mark.parametrize("centering", ["native", "mean"])
def test_the_saved_workbook_rates_a_new_level_and_a_listed_one_as_predict_does(tmp_path, centering):
    """A saved workbook would disagree with predict() on fitted or unseen random-effect levels, or misreport weights."""
    model, X, y, seen = _poisson()
    w = np.random.default_rng(1).uniform(0.2, 3, len(X))
    path = model.export_rating_tables(
        tmp_path / "t.xlsx", X, y, sample_weight=w, centering=centering
    )

    sheet = load_workbook(path)["Rating Tables"]
    np.testing.assert_allclose(_rate(sheet, X), model.predict(X), rtol=1e-13)
    _, blocks = _read(sheet)
    assert [level for level, *_ in blocks["region"]] == [*(f"R{i}" for i in range(7)), ANY_OTHER]
    assert [level for level, *_ in blocks["broker"]] == [*range(100, NEW_BROKER), ANY_OTHER]
    for term, new in (("region", NEW_REGION), ("broker", NEW_BROKER)):
        weight = dict((level, weight) for level, _, weight in blocks[term])
        assert weight[ANY_OTHER] == pytest.approx(np.sum(w[X[term] == new]))
        assert sum(weight.values()) == pytest.approx(np.sum(w))


def test_a_mean_centred_table_of_an_edited_random_effect_moves_the_last_row_too():
    """Mean-centring a hand-edited random effect would leave the unlisted-level row out of step with predict()."""
    # Fitted random effects sum to zero, so shift by hand to produce a non-zero mean-centring offset.
    model, X, y, seen = _poisson()
    edited = model.result._mutable_copy()
    edited.beta[next(g.sl for g in model._groups if g.name == "region")] += 0.25
    model._result = model._solver_result = edited

    payload = build_rating_table_payload(model, X, y, centering="mean")
    region = payload.main_effects[1]
    assert region.centering_shift == pytest.approx(0.25)
    assert region.table.Relativity.iloc[-1] == pytest.approx(np.exp(-0.25), rel=1e-14)
    factors = [dict(zip(b.table[b.name], b.table.Relativity)) for b in payload.main_effects]
    product = payload.base_relativity * factors[0]["A"] * factors[1][ANY_OTHER]
    new = pd.DataFrame({"area": ["A"], "region": ["new"], "broker": [0]})
    assert product * factors[2][ANY_OTHER] == pytest.approx(model.predict(new)[0], rel=1e-13)


def test_a_random_effect_that_refuses_a_new_level_lists_no_row_for_one():
    """An unseen='error' workbook would still list an unlisted-level row that predict() refuses."""
    model, X, y, seen = _poisson(unseen="error")
    with pytest.raises(ValueError, match=NEW_REGION):
        model.predict(X)

    payload = build_rating_table_payload(model, X[seen], y[seen])
    for block in payload.main_effects[1:]:
        assert ANY_OTHER not in set(block.table[block.name])
        assert "unseen='error'" in block.note


def test_a_level_with_the_last_rows_name_is_refused_as_one_name_would_have_two_factors():
    """Exporting a fitted level literally named '(any other level)' would write duplicate keys under unseen='population'."""
    X, y, seen = _book()
    X = X[seen].replace({"region": {"R1": ANY_OTHER}})
    models = {
        unseen: sg.SuperGLM(family="poisson", terms=[sg.re("region", unseen=unseen)])
        for unseen in ("population", "error")
    }
    for model in models.values():
        model.fit_reml(X, y[seen])

    # Checked on the model before validating X/y length, so a truncated y still raises this error first.
    with pytest.raises(ValueError, match=r"'region' .* a level '\(any other level\)'"):
        build_rating_table_payload(models["population"], X, y[:1])
    fam = sg.GammaLS()
    model = sg.SuperLSS(fam, fam.mean(sg.re("region")), fam.scale()).fit_reml(X, y[seen] + 0.5)
    assert repr(ANY_OTHER) in model.rating_table_payload(X).omitted["mean"]
    # Under unseen="error" there is no trailing row, so a fitted level may carry this label.
    (block,) = build_rating_table_payload(models["error"], X, y[seen]).main_effects
    assert list(block.table["region"]).count(ANY_OTHER) == 1


@pytest.mark.parametrize("family", ["gamma", "negative binomial"])
def test_every_parameter_of_a_distribution_has_the_same_last_row(tmp_path, family):
    """A SuperLSS workbook would omit the unlisted-level row, misstate its note, or disagree with predict_parameters()."""
    X, y, seen = _book()
    fam = sg.GammaLS() if family == "gamma" else sg.NegativeBinomialLS()
    spread = fam.scale if family == "gamma" else fam.theta
    mean = fam.mean(sg.cat("area"), sg.re("region"), sg.re("broker"))
    model = sg.SuperLSS(fam, mean, spread(sg.re("region")))
    y = y + 0.5 if family == "gamma" else y
    model.fit_reml(X[seen], y[seen])

    w = np.random.default_rng(1).uniform(0.2, 3, len(X))
    book = load_workbook(model.export_rating_tables(tmp_path / "t.xlsx", X, sample_weight=w))
    parameters = model.predict_parameters(X)
    for sheet, truth in zip(book.worksheets, parameters.items(), strict=False):
        name, values = truth
        rated = _rate(sheet, X)
        rated = 1 / rated if name == "theta" else rated
        np.testing.assert_allclose(rated, values, rtol=1e-13)
        _, blocks = _read(sheet)
        new = pytest.approx(np.sum(w[X.region == NEW_REGION]))
        assert blocks["region"][-1] == (ANY_OTHER, 1.0, new)
    # Integer codes keep their raw type: string "100" falls through to ANY_OTHER, matching predict().
    text = X.astype({"broker": str})
    rated = _rate(book.worksheets[0], text)
    np.testing.assert_allclose(rated, model.predict_parameters(text).iloc[:, 0], rtol=1e-13)


@pytest.mark.parametrize("kind", ["SuperGLM", "SuperLSS"])
def test_each_row_weighs_the_policies_a_prediction_gives_its_factor(kind):
    """Row weights would drop float-cast integers, misplace string codes, or count blanks under the unlisted-level row."""
    X, y, seen = _book()
    y, w = y + 0.5, np.random.default_rng(1).uniform(0.2, 3, len(X))
    if kind == "SuperGLM":
        model, response = sg.SuperGLM(family="gamma", terms=[sg.re("broker")]), (y,)
    else:
        fam, response = sg.GammaLS(), ()
        model = sg.SuperLSS(fam, fam.mean(sg.re("broker")), fam.scale())
    model.fit_reml(X[seen], y[seen])

    def weights(broker):
        payload = model.rating_table_payload(X.assign(broker=broker), *response, sample_weight=w)
        (block,) = getattr(payload, "parameters", [payload])[0].main_effects
        return block.table.Weight

    row = X.broker.to_numpy() - 100  # Hold-out broker level maps to the trailing row's index.
    # Pandas casts integer columns with blanks to float; 100.0 still matches fitted level 100.
    labelled = X.broker.astype(float).astype(object).mask(X.broker == NEW_BROKER, "unknown")
    np.testing.assert_allclose(weights(labelled), np.bincount(row, w))
    # String codes do not match integer fitted levels in predict(), so all rows weigh on the trailing row.
    np.testing.assert_allclose(weights(X.broker.astype(str)), [*np.zeros(row.max()), w.sum()])
    if kind == "SuperLSS":
        # SuperLSS export accepts blank levels, which are excluded from every row's weight.
        blank = np.arange(len(X)) < 100
        priced = np.bincount(row[~blank], w[~blank])
        np.testing.assert_allclose(weights(X.broker.mask(blank)), priced)


@pytest.mark.parametrize(
    "engine, unseen",
    [("native", "base"), ("mean", "base"), ("mean", "north"), ("SuperLSS", "base")],
)
def test_a_categorical_that_prices_a_new_level_has_a_row_and_a_column_for_it(engine, unseen):
    """A ``Categorical`` term that predicts unseen levels (``unseen='base'`` or a named group) would lack an ``(any other level)`` row and matching interaction column in the rating workbook."""
    X, y, seen = _book()
    groups = sg.collapse_levels(X.region[seen], groups={"north": ["R1", "R2"]})
    grouping = {"grouping": groups} if unseen == "north" else {}
    region, area = sg.cat("region", unseen=unseen, **grouping), sg.cat("area")
    terms = [region, area, sg.interaction(area, region)]
    if engine == "SuperLSS":
        model = sg.SuperLSS(sg.GammaLS(), mean=terms).fit_reml(X[seen], y[seen] + 1.0)
        payload = model.rating_table_payload(X).parameters[0]
    else:
        model = sg.SuperGLM(family="poisson", terms=terms).fit(X[seen], y[seen])
        payload = model.rating_table_payload(X, y, impact_bins=(), centering=engine)
    main = {block.name: block.table.set_index(block.name) for block in payload.main_effects}
    pair = payload.interactions[0].table.set_index("area")
    new = X[X.region == NEW_REGION].iloc[:20]
    factor = main["area"].loc[new.area, "Relativity"].to_numpy() * pair.loc[new.area, ANY_OTHER]
    factor *= payload.base_relativity * main["region"].loc[ANY_OTHER, "Relativity"]
    with pytest.warns(UserWarning, match="unseen at fit"):
        np.testing.assert_allclose(factor, model.predict(new), rtol=1e-12)
    assert main["region"].loc[ANY_OTHER, "Weight"] == np.sum(X.region == NEW_REGION)


def _rate_pair(path, X, names, spell):
    """Predict ``X`` by looking up two main-effect blocks and their interaction in the first sheet of ``path``."""
    rows = list(load_workbook(path).worksheets[0].iter_rows(values_only=True))
    end = next(at for at in range(7, len(rows)) if not any(v is not None for v in rows[at]))
    title = next(at for at in range(end, len(rows)) if rows[at][0] is not None)
    header, *cells = rows[title + 2 :]
    pair = {row[0]: dict(zip(header[1:], row[1:], strict=True)) for row in cells}
    main = {
        rows[6][at - 1]: {row[at - 1]: row[at] for row in rows[7:end] if row[at] is not None}
        for at, title in enumerate(rows[6])
        if title == "Relativity"
    }
    one, two = names
    keys = ([k if k in main[name] else ANY_OTHER for k in map(spell, X[name])] for name in names)
    return [rows[1][2] * main[one][a] * main[two][b] * pair[a][b] for a, b in zip(*keys)]


_LEVELS = {
    "grouped": ["A", "B", "C", "D"],
    "whole numbers": [1, 2, 3, 4],
    "days": list(pd.date_range("2025-01-01", periods=4)),
    "month ends": [
        *(pd.date_range("2025-02-01", periods=2, freq="MS") - pd.Timedelta("1us")),
        *pd.date_range("2025-02-01", periods=2, freq="MS"),
    ],
    "number beside its text": [1, "1", "2", "3"],
}
_NEW = {"grouped": "North", "whole numbers": 9, "days": pd.Timestamp("2030-01-01")}
_NEW["month ends"] = _NEW["days"]


@pytest.mark.parametrize("down", [True, False], ids=["down the side", "across the top"])
@pytest.mark.parametrize("engine", ["SuperGLM", "SuperLSS"])
@pytest.mark.parametrize("kind", _LEVELS)
def test_a_saved_pair_of_factors_rates_fitted_and_new_levels_as_predict_does(
    tmp_path, kind, engine, down
):
    """A workbook loader reading grouped factors, numeric codes, dates, sub-millisecond timestamps or mixed-type labels would miss a cell or pick the wrong prediction."""
    levels, lss = _LEVELS[kind], engine == "SuperLSS"
    at, cover = np.repeat(np.arange(4), 100), np.tile([0, 1], 200)
    name = "code" if lss else 2  # Exercise an integer column name in SuperGLM.
    code = pd.Series([levels[i] for i in at], name=name)
    X = pd.DataFrame({name: code, "cover": np.array(["P", "Q"])[cover]})
    y = np.array([[6.0, 9.0], [2.0, 8.0], [4.0, 1.0], [3.0, 5.0]])[at, cover]
    options = {"base": levels[1]}
    if kind == "grouped":
        options = {"base": "C", "grouping": sg.collapse_levels(code, groups={"North": ["A", "B"]})}
    one, two = sg.cat(name, unseen="base", **options), sg.cat("cover")
    terms = [one, two, sg.interaction(one, two) if down else sg.interaction(two, one)]
    # Export with float-typed whole-number codes to verify keys keep their fitted spelling.
    frame = X.astype({name: float}) if kind == "whole numbers" else X
    path = tmp_path / "t.xlsx"
    if lss:
        model = sg.SuperLSS(sg.PoissonLS(), mean=terms).fit(X, y)
        if kind in ("grouped", "number beside its text"):
            with pytest.raises(ValueError, match="groups levels|would both read"):
                model.export_rating_tables(path, frame)
            return
        model.export_rating_tables(path, frame)
    else:
        model = sg.SuperGLM(family="poisson", terms=terms, selection_penalty=0).fit(X, y)
        model.export_rating_tables(path, frame, y, impact_bins=())
    new = pd.DataFrame({name: [_NEW.get(kind, "new")] * 2, "cover": ["P", "Q"]})
    quotes = pd.concat([X, new], ignore_index=True)
    spell = str if lss else (lambda v: str(v) if getattr(v, "microsecond", 0) else v)
    names = (name, "cover") if down else ("cover", name)
    with pytest.warns(UserWarning, match="unseen at fit"):
        expected = model.predict(quotes)
    np.testing.assert_allclose(_rate_pair(path, quotes, names, spell), expected, rtol=1e-12)


def test_a_level_named_as_the_new_level_row_is_refused_inside_a_group():
    """A fitted level named ``(any other level)`` hidden inside a group would export two rows under that key instead of being refused."""
    X = pd.DataFrame({"g": np.repeat([ANY_OTHER, "b", "c"], 40)})
    groups = sg.collapse_levels(X.g, groups={"North": [ANY_OTHER, "b"]})
    term, y = sg.cat("g", unseen="base", base="c", grouping=groups), np.arange(120) % 5
    model = sg.SuperGLM(family="poisson", terms=[term]).fit(X, y)
    with pytest.raises(ValueError, match=r"both read '\(any other level\)'"):
        model.rating_table_payload(X, y, impact_bins=())
