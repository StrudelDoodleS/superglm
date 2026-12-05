"""Assess on a splice: every check reads the whole spliced law (stage 5b, T6).

The references are the splice's own public answers (``residuals``, ``predict_quantile``,
``actual_expected``, ``predict``, :func:`superglm.crps_by_threshold`, :func:`superglm.compare`,
:func:`superglm.mean_reliability`), SciPy's gamma and generalized Pareto laws, and the public
:mod:`superglm.stats` levels. The held-out replicates are rebuilt here from each piece's own
posterior draws, on the three streams of ``SeedSequence(42).spawn(3)``.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import warnings

import numpy as np
import pandas as pd
import pytest
from scipy import special, stats

import superglm as sg
from superglm.distributional.posterior import posterior_draws, posterior_parameters
from superglm.distributional.residuals import _residual_rng
from superglm.editor import checks, edit, mean_checks
from superglm.editor.checks import (
    CHECK_REPORTS,
    GRAPH_ARGUMENTS,
    check_body,
    check_input_kinds,
    check_inputs,
    null_replicates,
    offered_checks,
)
from superglm.editor.evaluation import EvaluationDataset
from superglm.editor.lss.validation import UNSEEN_LEVELS
from superglm.editor.splice.rows import AMOUNTS, COUNTS
from superglm.inference.checks import _coefficient_shifts
from superglm.stats import binomial_cell_level, monte_carlo_level, order_statistic_level
from tests._splice_editor_cases import U, book, gg_body_case, layer_case, split_case

CASES = {"split": split_case, "layer": layer_case}
METHODS = ("split", "layer")
#: The arguments each graph check reads here.
GRAPH_INPUTS = {
    "check_residual_map": ("age", "group"),
    "check_worm": ("group",),
    "check_exceedance": ("20000",),
    "check_compare": (),
    "check_threshold_calibration": (),
}
#: The checks a split's rows can refuse, each read without an edit to compare.
READS_ROWS = [r for r in (*CHECK_REPORTS, *GRAPH_ARGUMENTS) if r != "check_compare"]


@functools.cache
def _held() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Held-out rows from the cases' generator, with their counts (some zero, some two)."""
    return book(800, seed=7)


def _open(kind: str):
    case = CASES[kind]()
    return edit(case.splice, train_data=case.train_data, validation_data=_held(), with_se=False)


@functools.cache
def _opened(kind: str):
    """A session left as opened, for the tests that read and never edit."""
    return _open(kind)


def _split(kind: str, name: str) -> EvaluationDataset:
    return _opened(kind)._evaluation_data[name]


def _inputs(session) -> list[str]:
    return check_inputs(session.model, session.terms)


def _body(report, model, dataset, session, **kwargs):
    kwargs.setdefault("graph_inputs", GRAPH_INPUTS.get(report, ()))
    return check_body(report, model, dataset, inputs=_inputs(session), **kwargs)


def _counted(dataset) -> tuple[np.ndarray, np.ndarray]:
    """The counted rows' positions and their whole counts."""
    counts = np.asarray(dataset.sample_weight, dtype=np.float64)
    kept = np.flatnonzero(counts > 0)
    return kept, counts[kept].astype(np.int64)


# --------------------------------------------------------------------------- offered checks


@pytest.mark.parametrize("kind", METHODS)
def test_a_splice_is_offered_every_check_and_reads_its_pieces_inputs(kind):
    """Every default check and every check a user adds is offered on a splice, opened or raw.
    The inputs are each piece's one-column terms by column, and a column is read by level where
    any piece reads it so: ``region`` only by the chance above. Mutation check: levels read from
    the body's terms alone make ``region`` a number."""
    session = _opened(kind)
    expected = [*CHECK_REPORTS, *GRAPH_ARGUMENTS]
    assert offered_checks(session.model) == expected
    assert offered_checks(session.model.splice) == expected
    columns = ["age", "group", "region"] if kind == "split" else ["age", "group"]
    assert _inputs(session) == columns
    kinds = {"age": "number", "group": "levels", "region": "levels"}
    assert check_input_kinds(session.model, session.terms) == [
        {"name": name, "kind": kinds[name]} for name in columns
    ]
    # Inputs follow the terms asked, in their order, each column once.
    asked = ["tail.scale:group", "body.mean:age", "body.mean:group"]
    assert check_inputs(session.model, asked) == ["group", "age"]


# --------------------------------------------------------------------------- A12


def _quantile_residuals(splice, dataset) -> np.ndarray:
    return splice.residuals(dataset.X, dataset.y, sample_weight=dataset.sample_weight)


def _occurrences(values, dataset) -> np.ndarray:
    """``values``, one per counted row, repeated by its count."""
    _, counts = _counted(dataset)
    return np.repeat(np.asarray(values), counts)


def _same_table(table, library, *, levels: bool) -> None:
    for name in ("actual", "expected", "ratio", "ratio_se", "weight"):
        np.testing.assert_allclose(table[name], getattr(library, name), rtol=1e-12, atol=0)
    assert table["n"] == library.n.tolist()
    if levels:
        assert list(table["levels"]) == [str(level) for level in library.levels]


@pytest.mark.parametrize("name", ["train", "validation"])
@pytest.mark.parametrize("kind", METHODS)
def test_each_default_check_reads_the_whole_spliced_law(kind, name):
    """A12: each default check's numbers are the splice's own on the split, every count
    read as that many rows. PIT and Q-Q from ``splice.residuals``; quantile calibration from
    ``predict_quantile``; actual over expected from ``actual_expected``; residuals by input from
    the quantile residuals; Mean reliability from ``mean_reliability`` of the splice. Mutation
    check: ``_fitted_core`` reading the body's fit gives every check the body's law."""
    session = _opened(kind)
    splice, view = session.model.splice, session.model
    dataset = _split(kind, name)
    X, y, weights = dataset.X, np.asarray(dataset.y), dataset.sample_weight
    kept, counts = _counted(dataset)
    bodies = {report: _body(report, view, dataset, session) for report in CHECK_REPORTS}
    assert all(body["available"] for body in bodies.values()), bodies
    for body in bodies.values():
        json.dumps(body, allow_nan=False)
    level = "known" if name == "train" else "simulated"
    assert {body["level_source"] for body in bodies.values()} == {level}

    pit = splice.residuals(X, y, kind="pit", sample_weight=weights)
    pit = np.clip(pit, 1e-12, 1.0 - 1e-12)
    histogram, _ = np.histogram(_occurrences(pit, dataset), bins=20, range=(0.0, 1.0))
    assert bodies["check_pit"]["counts"] == histogram.tolist()
    assert bodies["check_pit"]["n_rows"] == counts.sum()

    residuals = _quantile_residuals(splice, dataset)
    ordered = np.sort(_occurrences(residuals, dataset))
    qq = bodies["check_qq"]
    np.testing.assert_allclose(qq["observed"], ordered[qq["index"]], rtol=1e-9, atol=1e-9)

    table = bodies["check_calibration"]["quantiles"]
    for p, realised in zip(table["p"], table["realised_exceedance"], strict=True):
        quantile = splice.predict_quantile(X, p)
        share = np.sum(counts * (y[kept] > quantile[kept])) / counts.sum()
        assert realised == pytest.approx(share, rel=1e-12, abs=0)

    tables = bodies["check_ae"]["tables"]
    assert [t["by"] for t in tables] == ["band", *(["input"] * len(_inputs(session)))]
    mean = splice.predict(X)
    library = splice.actual_expected(X, y, mean, sample_weight=weights, n_bins=10)
    _same_table(tables[0], library, levels=False)
    for table in tables[1:]:
        library = splice.actual_expected(X, y, table["covariate"], sample_weight=weights, n_bins=10)
        _same_table(table, library, levels=table["covariate"] != "age")
    overall = bodies["check_ae"]["overall"]
    assert overall["expected"] == pytest.approx(np.sum(counts * mean[kept]), rel=1e-12)

    panels = {panel["name"]: panel for panel in bodies["check_residuals"]["panels"]}
    group = _occurrences(np.asarray(X["group"], dtype=object)[kept], dataset)
    z = _occurrences(residuals, dataset)
    reference = pd.Series(z).groupby(group).agg(["count", "mean", "std"])
    panel = panels["group"]
    assert list(panel["levels"]) == reference.index.tolist()
    assert panel["n"] == reference["count"].tolist()
    np.testing.assert_allclose(panel["mean"], reference["mean"], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(panel["sd"], reference["std"], rtol=1e-8, atol=0)

    reliability = bodies["check_mean"]["reliability"]
    library = sg.mean_reliability(splice, X, y, sample_weight=weights, n_redraws=99, seed=42)
    library = library.to_json()
    # The card says how it reads the counts in its own words.
    assert (library["weight_reading"], library["unit"]) == (
        "frequency",
        "per unit of sample weight",
    )
    library.update(notes=[], weight_reading="repeated rows", unit="per unit of weight")
    if name == "train":
        # The model law at the splice's own parameters, drawn as the library draws it.
        assert reliability == library
    else:
        # Held out, the band is the fit's posterior's: the staircase itself is the library's.
        assert reliability["score"] == library["score"]
        assert reliability["blocks"]["recalibrated"] == library["blocks"]["recalibrated"]


def test_an_unedited_splice_has_no_edit_to_compare():
    """The view's fitted core is the splice's one reading, so the opened splice compared with
    its own reading is no edit. Mutation check: a fresh reading per call compares two."""
    session = _opened("split")
    view = session.model
    body = _body(
        "check_compare", view, _split("split", "validation"), session, against=view.fit_in_force
    )
    assert body["available"] is False
    assert body["reason"] == mean_checks._NO_EDIT


def test_a_generalized_gamma_body_is_assessed():
    """A splice with a generalized gamma body answers every default check on its rows."""
    case = gg_body_case()
    session = edit(case.splice, train_data=case.train_data, with_se=False)
    train = session._evaluation_data["train"]
    for report in CHECK_REPORTS:
        body = _body(report, session.model, train, session)
        assert body["available"], body
        json.dumps(body, allow_nan=False)


# --------------------------------------------------------------------------- A13


def _seeds(seed: int) -> list[int]:
    return [int(child.generate_state(1)[0]) for child in np.random.SeedSequence(seed).spawn(3)]


def _piece_draws(model, X, count: int, seed: int) -> np.ndarray:
    fitted = model._require_fitted()
    draws = posterior_draws(fitted, count, covariance="fixed", seed=seed)
    blocks = posterior_parameters(fitted, X, draws, name_levels=False)
    return np.concatenate([block for _, block in blocks], axis=1)


def _gamma(body: np.ndarray):
    k = 1.0 / body[..., 1] ** 2
    return stats.gamma(k, scale=body[..., 0] / k)


def _chance(splice, X, body: np.ndarray, shifts: np.ndarray | None) -> np.ndarray:
    """``P(Y > u)``: the chance above's own, shifted on its logit, or the body's survival."""
    if splice.method == "layer":
        return _gamma(body).sf(U)
    logit = special.logit(splice.exceedance_.predict(X))
    return special.expit(logit if shifts is None else logit + shifts)


def _quantile(p, body, tail, q, method):
    """SciPy's spliced quantile: the body (truncated at ``u`` in the split method) below
    ``1 - q``, and ``u`` plus the generalized Pareto excess above it."""
    law = _gamma(body)
    with np.errstate(divide="ignore", invalid="ignore"):
        inner = p * law.cdf(U) / (1.0 - q) if method == "split" else p
        excess = stats.genpareto.isf((1.0 - p) / q, tail[..., 1], scale=tail[..., 0])
    return np.where(p <= 1.0 - q, law.ppf(inner), U + excess)


def _cdf(y, body, tail, q, method):
    law = _gamma(body)
    below = (1.0 - q) * law.cdf(y) / law.cdf(U) if method == "split" else law.cdf(y)
    above = 1.0 - q * stats.genpareto.sf(y - U, tail[..., 1], scale=tail[..., 0])
    return np.where(y <= U, below, above)


@pytest.mark.parametrize("kind", METHODS)
def test_held_out_levels_are_barnards_over_each_pieces_draws(kind):
    """A13: on held-out rows of one count each, the replicates are rebuilt here: 99 draws of
    each piece from its own posterior on its own stream of ``SeedSequence(42).spawn(3)`` (the
    chance above's linear predictor shifted by its own coefficient draw, or the body draw's own
    survival at ``u``), each row's response drawn at the checks' uniforms through SciPy's
    spliced quantile. The PIT and Q-Q levels are the public ``monte_carlo_level`` of each
    replicate's statistic under the fitted law. Mutation checks (``splice_law``): the chance
    kept at its fitted value, or one seed for every piece, moves the responses."""
    session = _opened(kind)
    splice, view = session.model.splice, session.model
    X, y, _ = book(600, seed=11)
    dataset = EvaluationDataset(name="validation", label="Validation", X=X, y=y)
    count, n = 99, len(y)
    body_seed, tail_seed, chance_seed = _seeds(42)
    body = _piece_draws(splice.body_, X, count, body_seed)
    tail = _piece_draws(splice.tail_, X, count, tail_seed)
    shifts = None
    if kind == "split":
        rng = np.random.default_rng(chance_seed)
        shifts = _coefficient_shifts(splice.exceedance_, X, count, rng)
    q = _chance(splice, X, body, shifts)
    uniforms = _residual_rng(42, checks._RESPONSE_STREAM).uniform(1e-12, 1.0 - 1e-12, (count, n))
    responses = _quantile(uniforms, body, tail, q, kind)
    np.testing.assert_allclose(
        checks._replicate_responses(view, dataset), responses, rtol=1e-9, atol=0
    )

    fitted_body = splice.body_.predict_parameters(X)[["mean", "scale"]].to_numpy()
    fitted_tail = splice.tail_.predict_parameters(X)[["scale", "shape"]].to_numpy()
    fitted_q = _chance(splice, X, fitted_body, None)
    transforms = np.clip(
        _cdf(responses, fitted_body, fitted_tail, fitted_q, kind), 1e-12, 1.0 - 1e-12
    )
    pit = [
        binomial_cell_level(np.histogram(row, bins=20, range=(0.0, 1.0))[0], n, 1 / 20)
        for row in transforms
    ]
    qq = [order_statistic_level(np.sort(row)) for row in transforms]

    replicates = null_replicates(view, dataset, inputs=_inputs(session))
    assert (replicates.n_draws, replicates.note) == (count, None)
    expected = {
        "check_pit": monte_carlo_level(np.asarray(pit), alpha=0.05),
        "check_qq": monte_carlo_level(np.asarray(qq), alpha=0.05),
    }
    for report, level in expected.items():
        assert replicates.levels[report] == pytest.approx(level, rel=1e-6, abs=0)
        body = _body(report, view, dataset, session, replicates=replicates)
        assert (body["level_source"], body["n_draws"]) == ("simulated", count)
        assert body["local_level"] == replicates.levels[report]


# --------------------------------------------------------------------------- A14


def _library(model, rows, **kwargs):
    payload = sg.crps_by_threshold(
        model, rows.X, rows.y, sample_weight=rows.sample_weight, **kwargs
    ).to_json()
    payload["notes"] = []
    return payload


@pytest.mark.parametrize("name", ["train", "validation"])
@pytest.mark.parametrize("kind", METHODS)
def test_calibration_by_threshold_reads_the_whole_spliced_law(kind, name):
    """A14: Calibration by threshold is ``crps_by_threshold`` of the splice itself, split into
    MCB, DSC and UNC at 200 thresholds with the luck line of 39 redraws from its own law (rows
    of several counts keep that law on held-out rows). Mutation check: the bounded-fit refusal
    read from the body's own fit, which the split method truncates at ``u``, refuses it."""
    session = _opened(kind)
    dataset = _split(kind, name)
    body = _body("check_threshold_calibration", session.model, dataset, session)
    assert body["available"], body
    library = _library(session.model.splice, dataset, decompose=True, n_redraws=39, seed=42)
    assert body["scores"] == library
    assert library["totals"]["a"]["luck_source"] == "model_law"
    assert body["level_source"] == "known"


# --------------------------------------------------------------------------- A15


def _edited(kind: str):
    """A session with an edit on every piece's ``group`` term (level ``B`` up by 0.1), and the
    edited splice."""
    session = _open(kind)
    for key in [key for key in session.terms if key.endswith(":group")]:
        session.select_indices(key, [1])
        session.shift(key, 0.1)
    assert session.terms["body.mean:group"].levels[1] == "B"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return session, session.to_model()


@pytest.mark.parametrize("kind", METHODS)
def test_edit_against_fit_compares_the_edited_splice_with_the_opened_one(kind):
    """A15: the mean mode is ``compare(edited, opened)``'s, edit minus fit; the By threshold
    facet is ``crps_by_threshold(edited, b=opened)`` with ``compare(..., which="crps")``'s
    overall. Mutation check: compared against the edited splice twice, there is no edit."""
    session, edited = _edited(kind)
    splice, view = session.model.splice, session.model
    dataset = session._evaluation_data["validation"]
    X, y, weights = dataset.X, dataset.y, dataset.sample_weight
    asked = {"posterior": view.fit_in_force, "against": view.fit_in_force}
    body = _body("check_compare", edited, dataset, session, **asked)
    assert body["available"], body
    library = sg.compare(edited, splice, X, y, sample_weight=weights, murphy="mean").to_json()
    assert body["mean"] == {**library["murphy"], "unit": "per unit of weight"}
    assert body["overall"] == library["overall"]
    assert body["threshold_mode"] == {"available": True, "reason": None}
    facet = _body("check_compare_threshold", edited, dataset, session, **asked)
    assert facet["available"], facet
    assert facet["scores"] == _library(edited, dataset, b=splice)
    crps = sg.compare(edited, splice, X, y, sample_weight=weights, which="crps").to_json()
    assert facet["overall"] == crps["overall"]


@pytest.mark.parametrize("kind", METHODS)
def test_an_edited_splices_held_out_band_draws_around_its_edit(kind):
    """The mean cards' held-out replicates of an edited splice are the fit's draws moved by the
    edit, with the fit's random numbers: the body Mean and the tail scale of every row of
    level ``B`` times ``e^0.1``, its chance above's logit (split) up by 0.1, every other row
    as drawn for the fit. Mutation check: drawing from the opened fit's reading shifted by the
    edit is refused, since a splice's stacked parameters take no shift."""
    session, edited = _edited(kind)
    view = session.model
    dataset = session._evaluation_data["validation"]
    fit = view.fit_in_force
    opened = mean_checks.replicate_source(view, None, dataset)
    moved = mean_checks.replicate_source(edited, fit, dataset)
    assert (opened.kind, moved.kind) == ("holdout_predictive", "holdout_predictive")
    kept, _ = _counted(dataset)
    b_rows = np.asarray(dataset.X["group"], dtype=object)[kept] == "B"
    for draw in (0, 50, 98):
        before, after = opened.theta(draw), moved.theta(draw)
        for column in (0, 2):  # the body Mean, the tail scale
            ratio = after[:, column] / before[:, column]
            np.testing.assert_allclose(ratio[b_rows], np.exp(0.1), rtol=1e-10)
            np.testing.assert_allclose(ratio[~b_rows], 1.0, rtol=1e-10)
        if kind == "split":
            gap = special.logit(after[:, 4]) - special.logit(before[:, 4])
            np.testing.assert_allclose(gap[b_rows], 0.1, rtol=1e-8)
            np.testing.assert_allclose(gap[~b_rows], 0.0, atol=1e-8)
    body = _body("check_mean", edited, dataset, session, posterior=fit)
    assert (body["available"], body["level_source"]) == (True, "simulated")


# --------------------------------------------------------------------------- rows refused


def _refused(session, dataset, reason) -> None:
    for report in READS_ROWS:
        body = _body(report, session.model, dataset, session)
        assert (body["available"], body["reason"]) == (False, reason), report
    replicates = null_replicates(session.model, dataset, inputs=_inputs(session))
    assert replicates.n_draws == 0
    assert all(level is None for level in replicates.levels.values())


def test_a_split_the_splice_cannot_score_is_refused_in_its_sentence():
    """A split whose counts are not whole, or whose counted rows hold an amount that is not
    positive, or a level the chance above never saw in a column only it reads, is refused by
    every check in the splice's own sentence, and nothing is simulated for it. An amount on a
    row of count zero is never read. Mutation checks: each refusal deleted in turn, and the
    chance above left out of the pieces whose labels are asked."""
    session = _opened("split")
    validation = _split("split", "validation")
    kept, _ = _counted(validation)
    first = kept[0]

    counts = np.asarray(validation.sample_weight, dtype=np.float64).copy()
    counts[first] = 1.5
    fractional = dataclasses.replace(validation, sample_weight=counts)
    _refused(session, fractional, COUNTS.format(split="Validation"))

    y = np.asarray(validation.y, dtype=np.float64).copy()
    y[first] = 0.0
    _refused(
        session, dataclasses.replace(validation, y=y), AMOUNTS.format(split="Validation", rows=1)
    )
    y = np.asarray(validation.y, dtype=np.float64).copy()
    y[np.flatnonzero(np.asarray(validation.sample_weight) == 0)[0]] = -5.0
    unread = dataclasses.replace(validation, y=y)
    assert _body("check_pit", session.model, unread, session)["available"]

    X = validation.X.assign(region=np.asarray(validation.X["region"], dtype=object))
    X.loc[X.index[first], "region"] = "R9"
    unseen = UNSEEN_LEVELS.format(job="The Validation split", term="region", levels="['R9']")
    _refused(session, dataclasses.replace(validation, X=X), unseen)
