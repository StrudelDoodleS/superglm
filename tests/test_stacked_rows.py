"""NEON: ``cluster=`` for models with several link predictors: the rows, their sums, the search.

Every reference is dense: label sums of the ``K`` by ``K`` curvatures (``tests/_stacked_reference``),
closed forms of a row's curvature, or the search's own rule read at its answer.
"""

from __future__ import annotations

from dataclasses import replace
from functools import cache

import numpy as np
import pandas as pd
import pytest
from scipy.linalg import eigh
from scipy.special import digamma, polygamma

import superglm as sg
from superglm.distributional.family import ObservationContract
from superglm.distributional.observation import ResponseBounds
from superglm.distributional.prediction_design import DesignRows
from superglm.distributional.solver.derivatives import (
    _with_the_same_total,
    require_cluster_curvature,
)
from superglm.distributional.solver.packing import packed_pairs
from superglm.group_matrix import DenseGroupMatrix, DesignMatrix
from superglm.model.cluster_finish import Finished, Predictor, shared_noise_of
from superglm.model.cluster_search import Start, curves_of, settle
from superglm.reml import cluster_mode
from superglm.reml.cluster_noise import Clusters, measure, shares
from superglm.reml.stacked_rows import StackedRows, row_factor, stacked_mode
from tests._stacked_reference import Stacked, StackedFit

LABELS = 30
PARAMETERS = {
    "GaussianLS": ("location", "scale"),
    "GammaLS": ("mean", "scale"),
    "NegativeBinomialLS": ("mean", "theta"),
    "GeneralizedParetoLSS": ("scale", "shape"),
    "StudentTLSS": ("mean", "scale"),
    "TweedieLSS": ("mean", "dispersion"),
}


@cache
def _book():
    """NEON: Labels of 4 to 40 rows, a column with one value a label, one that changes from row to
    row, and a response for each family whose rows of a label share noise."""
    rng = np.random.default_rng(3)
    label = np.repeat(np.arange(LABELS), rng.integers(4, 40, LABELS))
    count = len(label)
    frame = pd.DataFrame({"day": rng.random(LABELS)[label], "row": rng.random(count)})
    shared, noise = rng.standard_normal(LABELS)[label], rng.standard_normal(count)
    level = np.sin(6 * frame["day"]) + 0.8 * np.cos(5 * frame["row"])
    wide = np.exp(0.5 * np.cos(6 * frame["day"]) + 0.5 * np.sin(6 * frame["row"]))
    mean = np.exp(level + 0.3 * shared)
    counts = rng.poisson(3 * mean * rng.gamma(2, 0.5, count))
    claims = [rng.gamma(2 * k, 0.5) if k else 0.0 for k in rng.poisson(mean)]
    response = {
        "GaussianLS": level + wide * (0.5 * shared + noise),
        "GammaLS": mean * rng.gamma(3, 1 / 3, count),
        "NegativeBinomialLS": counts,
        "GeneralizedParetoLSS": mean * (rng.random(count) ** -0.2 - 1) / 0.2,
        "StudentTLSS": level + wide * (0.5 * shared + rng.standard_t(5, count)),
        "TweedieLSS": claims,
    }
    return label, frame, {name: np.asarray(y, dtype=float) for name, y in response.items()}


@cache
def _fitted(name, reml=False):
    """NEON: ``StackedFit`` of ``name`` with both curves on two of its parameters."""
    _, frame, response = _book()
    floor = {"scale_floor": 0.0} if name in ("GaussianLS", "StudentTLSS") else {}
    family = getattr(sg, name)(**floor)
    terms = {each: [sg.s("day", k=5), sg.s("row", k=9)] for each in PARAMETERS[name]}
    model = sg.SuperLSS(family, **terms)
    if reml:
        return StackedFit(model.fit_reml(frame, response[name]))
    return StackedFit(model.fit(frame, response[name], lambdas=3.0))


def _clusters():
    return Clusters(_book()[0].astype(np.intp), LABELS)


def _apart(found, wanted):
    """NEON: the largest difference of two covariances, in standard errors."""
    size = np.sqrt(np.diag(wanted))
    return np.max(np.abs(found - wanted) / size / size[:, None])


# ── the rows and their sums ───────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "horizon"), [*((name, 1) for name in PARAMETERS), ("GaussianLS", 3)]
)
def test_noise_and_errors_match_dense_sums_over_labels(name, horizon):
    """NEON: over labels, and over runs of ``2 * horizon`` of them for responses that overlap."""
    fit, clusters = _fitted(name), replace(_clusters(), horizon=horizon)
    lambdas = dict.fromkeys(fit.lambdas, 3.0)
    mode = fit.mode(fit.beta, lambdas)
    dense = Stacked(fit, fit.beta, lambdas, _book()[0], horizon)
    parts = [curve.whole for curve in curves_of(fit.design, fit.penalties, fit.unseen(mode))]
    noise, left = measure(mode, clusters.repeated(len(fit.links)), parts, leave_out=True)
    wanted = [dense.judged(dense.root(part)) for part in fit.penalties]
    found = np.column_stack([noise.factor, noise.clusters, noise.absorbed])
    np.testing.assert_allclose(found, wanted, rtol=1e-9)
    covariance = dense.raw @ left.covariance[1:, 1:] @ dense.raw.T
    assert _apart(covariance, dense.left_out()) < 1e-9
    assert not np.any(left.covariance[0])


def _mixed_fit(**options):
    """NEON: one fit with a number, a factor, a random effect and curves, on both parameters."""
    label, frame, response = _book()
    frame = frame.assign(kind=np.array(list("abc"))[label % 3], who=np.arange(len(label)) % 7)
    location = [sg.s("day", k=5), sg.cat("kind"), sg.term("row", sg.Numeric())]
    model = sg.SuperLSS(sg.GaussianLS(), location=location, scale=[sg.re("who")], **options)
    return StackedFit(model.fit(frame, response["GaussianLS"], lambdas=3.0))


@pytest.mark.parametrize("discrete", [False, True])
def test_rows_read_in_pieces_are_the_rows_of_the_whole(discrete, monkeypatch):
    fit = _mixed_fit(discrete=discrete)
    factor, _ = row_factor(*fit.rows_at(fit.beta))
    design = StackedRows(fit.layout, factor)
    whole = []
    for k, state in enumerate(fit.layout.predictors):
        own, columns = np.sum(factor[:, k] ** 2, axis=1), state.design.toarray()
        columns = columns - own @ columns / own.sum()
        columns = np.hstack([np.ones((len(own), 1)), columns])
        whole.append(factor[:, k, :, None] * columns[:, None])
    whole = np.concatenate(whole, axis=2).reshape(design.shape)
    np.testing.assert_allclose(design.toarray(), whole, rtol=0, atol=1e-12)
    rng = np.random.default_rng(0)
    some = rng.integers(0, design.n, 200)
    assert np.array_equal(design.row_subset(some).toarray(), design.toarray()[some])
    v = rng.standard_normal(design.n)
    np.testing.assert_allclose(design.rmatvec(v), whole.T @ v, rtol=0, atol=1e-10)
    monkeypatch.setattr(cluster_mode, "_BATCH_BYTES", 16 * design.p * 100)
    pieces = list(design.pieces())
    assert len(pieces) > 5
    assert np.array_equal(np.vstack(pieces), design.toarray())


def test_a_score_without_curvature_and_a_response_in_small_units_keep_their_digits():
    """NEON: the pseudo-rows give back ``W`` and ``u``: in any unit of the response (a location's
    curvature is one over its square), where one direction has no curvature, and for empty rows."""
    unit, residual = np.array([1.0, 1e9, 1e-9]), np.array([0.3, -1.2, 2.0])
    score = np.column_stack([unit * residual, residual**2 - 1])
    curvature = np.column_stack([unit**2, unit * residual, residual**2 + 1])
    # A direction without curvature, (1, -1), that has a score; and a row of no weight.
    score = np.vstack([score, [2.0, 1.0], [0.0, 0.0]])
    curvature = np.vstack([curvature, [1.0, 1.0, 1.0], [0.0, 0.0, 0.0]])
    factor, r = row_factor(score, curvature)
    size = np.column_stack([np.append(unit, [1.0, 1.0]), np.ones(5)])
    kept = np.einsum("ikm,im->ik", factor, r)
    np.testing.assert_allclose(kept / size, score / size, atol=1e-9)
    square = np.einsum("ikm,ilm->ikl", factor, factor) / size[:, :, None] / size[:, None]
    wanted = curvature / np.column_stack([size[:, 0] ** 2, size[:, 0], size[:, 1]])
    np.testing.assert_allclose(square[:, [0, 0, 1], [0, 1, 1]], wanted, atol=2e-12)
    assert not np.any(factor[-1])


def test_the_origin_of_a_column_changes_no_error():
    """NEON: a number like a time stamp, far from 0: without its own centre its slope is lost."""
    fit = _mixed_fit()
    lambdas = dict.fromkeys(fit.lambdas, 3.0)
    first, *others = fit.layout.predictors
    *kept, number = first.design.group_matrices
    far = DesignMatrix(
        [*kept, DenseGroupMatrix(number.toarray() + 1e6)], first.design.n, first.design.p
    )
    layout = replace(fit.layout, predictors=(replace(first, design=far), *others))
    rows, penalty = fit.rows_at(fit.beta), fit.layout.penalty_matrix(lambdas)
    found = [
        measure(
            stacked_mode(each, *rows, fit.beta, penalty),
            _clusters().repeated(2),
            [],
            leave_out=True,
        )[1]
        for each in (layout, fit.layout)
    ]
    assert _apart(*(each.covariance[1:, 1:] for each in found)) < 1e-7


# ── the curvature ─────────────────────────────────────────────────────────────


def _parameters(fit):
    from superglm.distributional.layout import predictor_values

    states = fit.layout.predictors
    eta = [predictor_values(s, fit.beta[s.coefficient_slice]) + s.offset for s in states]
    return [link.inverse(each) for link, each in zip(fit.links, eta)]


def test_a_gaussian_rows_curvature_is_a_sum_of_squares():
    """NEON: ``(a, r)(a, r)' + (0, 1)(0, 1)'``, with ``a`` one over the spread and ``r`` the
    standardised residual: the mean of the observed and the expected curvature."""
    fit = _fitted("GaussianLS")
    mean, spread = _parameters(fit)
    a, r = 1 / spread, (fit.y - mean) / spread
    score, curvature = fit.rows_at(fit.beta)
    np.testing.assert_allclose(score, np.column_stack([a * r, r**2 - 1]), atol=1e-12)
    wanted = np.column_stack([a**2, a * r, r**2 + 1])
    np.testing.assert_allclose(curvature, wanted, rtol=0, atol=1e-12 * np.max(wanted))


def test_a_gamma_rows_curvature_averages_its_closed_forms():
    fit = _fitted("GammaLS")
    mean, spread = _parameters(fit)
    shape, ratio = spread**-2.0, fit.y / mean
    slope = np.log(shape) + 1 - digamma(shape) + np.log(ratio) - ratio
    expected = 4 * shape**2 * (polygamma(1, shape) - 1 / shape)
    wanted = np.column_stack(
        [shape * (1 + ratio) / 2, shape * (ratio - 1), expected - 2 * shape * slope]
    )
    whole = wanted[:, 0] * wanted[:, 2] > wanted[:, 1] ** 2
    found = fit.rows_at(fit.beta)[1]
    np.testing.assert_allclose(found[whole], wanted[whole], rtol=1e-8)
    assert np.mean(whole) > 0.5


def _expected(fit):
    """NEON: every row's packed expected curvature at the fit."""
    theta = np.column_stack(_parameters(fit))
    slope = [link.deriv_inverse(link.link(own)) for link, own in zip(fit.links, theta.T)]
    natural = fit.family.expected_information_natural(theta, fit.plan)
    a, b = np.array(packed_pairs(len(slope))).T
    return natural * np.array(slope)[a].T * np.array(slope)[b].T


@pytest.mark.parametrize("name", ["NegativeBinomialLS", "GeneralizedParetoLSS", "StudentTLSS"])
def test_a_family_with_a_size_or_a_tail_keeps_expected_curvature(name):
    fit = _fitted(name)
    wanted = _expected(fit)
    np.testing.assert_allclose(fit.rows_at(fit.beta)[1], wanted, atol=1e-9 * np.max(wanted))


@pytest.mark.parametrize(
    ("name", "theta", "link"),
    [
        ("GaussianLS", [0.0, 1.0], None),
        ("GaussianLS", [0.0, 0.0102], None),  # The spread's link is the log of what is over 0.01.
        ("GaussianLS", [0.05, 1.0], "log"),
        ("GammaLS", [1.0, 3.0], sg.PowerLink(-2.0)),
        ("LogNormalLS", [3.0, 2.0], None),
        ("BetaLSS", [0.03, 8.0], sg.CauchitLink()),
        ("LomaxLSS", [2.0, 5.0], None),
        ("TwoPieceNormalLSS", [0.0, 1.0, 0.3], None),
        ("SHASHLSS", [0.0, 1.0, 0.2, 0.9], None),
        ("BoxCoxTLSS", [3.0, 0.3, 0.3, 8.0], None),
    ],
)
def test_rows_add_up_to_the_information_their_family_has(name, theta, link):
    """NEON: A link's own bend, or a tail beside a spread, makes the mean of observed and expected
    curvature negative on many rows. Taking their nearest matrices one by one added information
    that no row has, up to a hundredfold, and errors came out as much as 40 times too small."""
    law, ranks = getattr(sg, name)(), (np.arange(2000) + 0.5) / 2000
    y = law.quantile(ranks, np.tile(theta, (len(ranks), 1)))
    first, *others = (each.name for each in law.parameters)
    lead = getattr(law, first)(link=link)
    model = sg.SuperLSS(law, lead, **{each: [] for each in others})
    fit = StackedFit(model.fit(pd.DataFrame({"x": ranks}), y))
    a, b = np.array(packed_pairs(len(theta))).T
    found, wanted = np.empty((2, len(theta), len(theta)))
    for total, rows in ((found, fit.rows_at(fit.beta)[1]), (wanted, _expected(fit))):
        total[a, b] = total[b, a] = np.sum(rows, axis=0)
    size = np.sqrt(np.diag(wanted))
    ratio = eigh(found / size / size[:, None], wanted / size / size[:, None], eigvals_only=True)
    assert 0.95 < ratio[0] and ratio[-1] < 1.05


def test_a_tweedie_parameter_keeps_its_total_observed_curvature():
    """NEON: against central differences of the score."""
    fit, step = _fitted("TweedieLSS"), 1e-4
    total = np.sum(fit.rows_at(fit.beta)[1], axis=0)[[0, 3]]
    for k, state in enumerate(fit.layout.predictors[:2]):
        up, down = np.array([fit.beta, fit.beta])
        up[state.intercept_index] += step
        down[state.intercept_index] -= step
        fall = fit.rows_at(down)[0][:, k] - fit.rows_at(up)[0][:, k]
        assert total[k] == pytest.approx(np.sum(fall) / (2 * step), rel=1e-5)


@pytest.mark.parametrize("name", PARAMETERS)
def test_no_rows_curvature_is_negative(name):
    curvature = _fitted(name).rows_at(_fitted(name).beta)[1]
    width = len(_fitted(name).links)
    blocks, (a, b) = np.empty((len(curvature), width, width)), np.triu_indices(width)
    blocks[:, a, b] = blocks[:, b, a] = curvature
    values = np.linalg.eigvalsh(blocks)
    assert np.all(values[:, 0] >= -1e-12 * values[:, -1])


def _in_unit(fit, unit):
    """NEON: ``fit`` with its response in another unit: an identity location and a log spread."""
    scaled = StackedFit.__new__(StackedFit)
    scaled.__dict__.update(fit.__dict__, y=unit * fit.y, beta=np.array(fit.beta))
    mean, spread = (state.coefficient_slice for state in fit.layout.predictors[:2])
    scaled.beta[mean] *= unit
    scaled.beta[spread.start] += np.log(unit)
    scaled.plan = fit.family.bind_likelihood(scaled.y, fit.plan.weights, fit.plan.observation)
    return scaled


def test_the_responses_unit_does_not_move_the_curvature():
    """NEON: Some rows of a log-normal have negative curvature and take their nearest matrix: nearest
    whatever the response, and so the root of its mean, is measured in."""
    _, frame, response = _book()
    law, unit = sg.LogNormalLS(), 1e6
    mean = law.mean(sg.s("day", k=5), link=sg.PowerLink(0.5))
    model = sg.SuperLSS(law, mean, scale=[sg.s("row", k=5)])
    fit = StackedFit(model.fit(frame, response["GammaLS"], lambdas=3.0))
    scaled = StackedFit.__new__(StackedFit)
    scaled.__dict__.update(fit.__dict__, y=unit * fit.y, beta=np.array(fit.beta))
    scaled.beta[fit.layout.predictors[0].coefficient_slice] *= unit**0.5
    scaled.plan = fit.family.bind_likelihood(scaled.y, fit.plan.weights, fit.plan.observation)
    found, wanted = scaled.rows_at(scaled.beta)[1], fit.rows_at(fit.beta)[1]
    size = np.array([1 / unit, unit**-0.5, 1.0])
    np.testing.assert_allclose(found / size, wanted, rtol=0, atol=1e-9 * np.max(wanted))


def test_a_direction_in_which_every_row_is_negative_is_left_empty():
    """NEON: The power of a Tweedie fit may end where the likelihood bends up along it."""
    rows = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, -2.0], [1.0, 0.0, 0.0, 1.0, 0.0, -1.0]])
    np.testing.assert_allclose(_with_the_same_total(rows), rows * [1, 1, 1, 1, 1, 0], atol=1e-12)


def test_leaving_a_label_out_of_a_constant_spread_is_right_to_second_order():
    """NEON: a label ``x`` rougher than the rest, times its share, moves a constant log spread by
    ``-log(1 - x) / 2``. The step gives ``x / (2 - x)``, the same to ``x**2``."""
    size = np.exp(np.random.default_rng(1).normal(0, 0.4, 20))
    y = np.outer(size, np.tile([1.0, -1.0], 4)).ravel()
    model = sg.SuperLSS(sg.GaussianLS(scale_floor=0.0), location=[], scale=[])
    fit = StackedFit(model.fit(pd.DataFrame({"x": np.arange(len(y))}), y))
    mode = fit.mode(fit.beta, {})
    clusters = Clusters(np.repeat(np.arange(20), 8), 20).repeated(2)
    left = measure(mode, clusters, [], leave_out=True)[1]
    x = (size**2 / np.mean(size**2) - 1) / 19
    wanted = 19 / 20 * np.sum((x / (2 - x)) ** 2)
    assert left.covariance[2, 2] == pytest.approx(wanted, rel=1e-8)
    assert wanted == pytest.approx(19 / 20 * np.sum(np.log(1 - x) ** 2) / 4, rel=0.01)


@pytest.mark.parametrize(
    "name", ["GB2LSS", "LogLogisticLSS", "GammaMixtureLSS", "ZIP", "ZINB", "ZIT", "Hurdle"]
)
def test_a_family_without_expected_curvature_is_named(name):
    given = [sg.GammaLS()] if name == "Hurdle" else []
    with pytest.raises(ValueError, match=name):
        require_cluster_curvature(getattr(sg, name)(*given), object())


def test_truncated_rows_are_refused_by_name():
    fit = _fitted("GammaLS")
    count = len(fit.y)
    bounds = ResponseBounds.from_arrays(np.zeros(count), np.full(count, np.inf), np.zeros(count))
    plan = replace(fit.plan, observation=ObservationContract("censored_truncated", 1, bounds))
    with pytest.raises(ValueError, match="truncated or censored.*GammaLS"):
        require_cluster_curvature(fit.family, plan)


# ── the search ────────────────────────────────────────────────────────────────


def _moves(fit, beta, lambdas, factors=None):
    """NEON: the rule's step for each curve in logs, and the df left in its bent part, from dense
    sums; ``factors`` False takes every noise factor as 1."""
    dense, found = Stacked(fit, beta, lambdas, _book()[0]), []
    for part in fit.penalties:
        root, weight = dense.root(part), lambdas[part.name]
        left = len(root) - weight * np.sum(root @ dense.B * root)
        factor = dense.judged(root)[0] if factors is None else 1.0
        found.append((np.log(factor * left / np.sum((root @ beta) ** 2) / weight), left))
    return np.array(found).T


@cache
def _settled(name):
    fit = _fitted(name, reml=True)
    return fit, settle(fit, Start(fit.lambdas, fit.beta, set(fit.lambdas)), _clusters())


@pytest.mark.parametrize("name", ["GaussianLS", "NegativeBinomialLS"])
def test_the_search_stops_where_its_step_stands_still(name):
    fit, found = _settled(name)
    assert found.settled and found.steps > 1
    move, left = _moves(fit, found.fit, found.lambdas)
    neutral, bent = _moves(fit, fit.beta, fit.lambdas, factors=False)
    still = np.abs(move - np.where(bent > 0.01, np.clip(neutral, -1, 1), 0.0)) < 0.01
    assert np.all(still | (left < 0.011))
    assert np.count_nonzero(left > 0.5) >= 2


@pytest.mark.parametrize("start", ["bent", "straight"])
def test_a_limited_curve_is_never_smoothed_less_than_at_the_start(start):
    """NEON: the curve bends in truth, so the search leaves both starts unless it is held."""
    fit, name = _fitted("GaussianLS"), "scale:row#wiggle"
    lambdas = dict.fromkeys(fit.lambdas, 3.0)
    given = Start(lambdas, fit.beta, set(lambdas), converged=False)
    free = settle(fit, given, _clusters()).lambdas[name]
    high = 20 * free if start == "bent" else 1e12
    given = replace(given, lambdas={**lambdas, name: high})
    held = settle(fit, replace(given, limited=frozenset([name])), _clusters())
    assert held.settled and held.lambdas[name] == pytest.approx(high, rel=1e-12)
    again = settle(fit, given, _clusters()).lambdas[name]
    assert np.log(again) == pytest.approx(np.log(free), abs=0.05)


def test_a_smoothing_parameter_the_user_gave_is_left_alone():
    fit = _fitted("GaussianLS")
    lambdas = dict.fromkeys(fit.lambdas, 3.0)
    assert settle(fit, Start(lambdas, fit.beta, set()), _clusters()) is None
    found = settle(fit, Start(lambdas, fit.beta, {"location:day#wiggle"}), _clusters())
    moved = {name for name in lambdas if found.lambdas[name] != lambdas[name]}
    assert moved == {"location:day#wiggle"}


# ── what each predictor's readers get ─────────────────────────────────────────


def _predictors(fit, design):
    """NEON: one ``Predictor`` a link predictor, whose public intercept is the layout's own."""
    found = []
    for k, (state, compiled) in enumerate(zip(fit.layout.predictors, fit.compiled)):
        at, own = state.coefficient_slice, state.intercept_index is not None
        columns = (1 + at.start) * own, slice(1 + own + at.start, 1 + at.stop)
        terms = state.design, state.groups, compiled.specs, compiled.interaction_specs
        numbers = -design.middles[k], design.own_curvature(k), frozenset(), design.weight(k)
        found.append(Predictor(*columns, *terms, *numbers))
    return found


@pytest.mark.parametrize("name", ["GaussianLS", "GeneralizedParetoLSS", "StudentTLSS"])
def test_each_predictor_reads_its_own_part_of_the_joint_fit(name):
    """NEON: its block of the joint covariance, its curves' noise, and the equal labels behind its
    means, by how far a label moves them when this predictor moves on its rows."""
    fit = _fitted(name)
    lambdas = dict.fromkeys(fit.lambdas, 3.0)
    mode, dense = fit.mode(fit.beta, lambdas), Stacked(fit, fit.beta, lambdas, _book()[0])
    predictors = _predictors(fit, mode.design)
    whole = Finished.measured(fit, mode, _clusters(), predictors, lambdas, searched=False)
    judged = {part.name: dense.judged(dense.root(part)) for part in fit.penalties}
    covariance = dense.left_out() + dense.B @ dense.S @ dense.B
    for k, its in enumerate(predictors):
        at = slice(its.intercept - 1, its.slopes.stop - 1)
        shared = shared_noise_of(whole, its, "label", None, 0)
        own = f"{fit.layout.predictors[k].name}:"
        assert shared.factors == pytest.approx(
            {part: each[0] for part, each in judged.items() if part.startswith(own)}, rel=1e-9
        )
        assert set(shared.owned) == {part.split("#")[0] for part in shared.factors}
        assert _apart(shared.tests, covariance[at, at]) < 1e-9
        rows = np.ones((8, 1))
        if its.design.p:
            rows = np.hstack([rows, its.design.toarray()[:8]])
        wide = np.zeros((8, len(covariance)))
        wide[:, at] = rows
        own = [np.abs(wide @ dense.B @ h[:, at.start]) for h in dense.Hg]
        squares = np.sum(np.square(own), axis=0)
        behind = squares**2 / np.sum(np.power(own, 4), axis=0)
        behind = np.maximum(np.sum(own, axis=0) / squares, behind)
        read = DesignRows(rows, np.arange(rows.shape[1]), (), rows.shape[1])
        np.testing.assert_allclose(shared.means.shares.clusters(read), behind, rtol=1e-8)


@pytest.mark.parametrize("unit", [1.0, 1e8, 1e-8])
def test_what_one_label_alone_settles_is_named_in_its_own_predictor(unit):
    """NEON: a level seen under one label has no error in the location, whatever the response's
    unit; the spread's own numbers all have one."""
    label, frame, response = _book()
    frame = frame.assign(kind=np.where(label == 0, "one", np.where(label % 2, "a", "b")))
    model = sg.SuperLSS(
        sg.GaussianLS(scale_floor=0.0),
        location=[sg.cat("kind", base="a")],
        scale=[sg.s("day", k=5)],
    )
    fit = StackedFit(model.fit(frame, response["GaussianLS"], lambdas=3.0))
    fit = _in_unit(fit, unit)
    mode = fit.mode(fit.beta, fit.lambdas)
    predictors = _predictors(fit, mode.design)
    whole = Finished.measured(fit, mode, _clusters(), predictors, fit.lambdas, searched=False)
    location, spread = (shared_noise_of(whole, its, "label", None, 0) for its in predictors)
    names = [name.split(":")[1] for name in fit.layout.coefficient_names[:3]]
    assert names[1:] == ["kind[0]", "kind[1]"]
    assert location.silent.tolist() == [False, False, True]
    assert not np.any(spread.silent)


def test_a_predictor_without_an_intercept_reads_its_slopes():
    """NEON: behind another predictor, its columns do not follow the mode's empty first one."""
    label, frame, response = _book()
    family = sg.GaussianLS(scale_floor=0.0)
    scale = family.scale(sg.s("row", k=9), intercept=False)
    model = sg.SuperLSS(family, scale, location=[sg.s("day", k=5)])
    fit = StackedFit(model.fit(frame, response["GaussianLS"], lambdas=3.0))
    mode, dense = fit.mode(fit.beta, fit.lambdas), Stacked(fit, fit.beta, fit.lambdas, label)
    predictors = _predictors(fit, mode.design)
    whole = Finished.measured(fit, mode, _clusters(), predictors, fit.lambdas, searched=False)
    shared = shared_noise_of(whole, predictors[1], "label", None, 0)
    at = fit.layout.predictors[1].coefficient_slice
    covariance = dense.left_out() + dense.B @ dense.S @ dense.B
    assert _apart(shared.tests[1:, 1:], covariance[at, at]) < 1e-9
    assert not np.any(shared.tests[0])


def test_the_labels_shares_of_a_mean_add_up_to_its_own_predictor():
    fit = _fitted("StudentTLSS")
    mode = fit.mode(fit.beta, dict.fromkeys(fit.lambdas, 3.0))
    for k, state in enumerate(fit.layout.predictors):
        weight = mode.design.weight(k)
        pull, _ = shares(mode, _clusters().repeated(3), weight=weight)
        wanted = np.zeros(1 + mode.design.p)
        wanted[1 + state.intercept_index] = 1.0
        np.testing.assert_allclose(np.sum(pull, axis=0), wanted, atol=1e-9)
