"""Every compiled route against its array route and mpmath at the edges of its inputs.

``tests/_route_edges.py`` holds the sweep and each route's grid, each distilled from a search on
ten times as fine a walk.  Each test here forces its event: a limit test asks for a row
past the limit, and a mutation test puts an entry of a compiled row off by ``1e-7`` near one edge,
which the sweep must report.
"""

from __future__ import annotations

from dataclasses import replace
from unittest import mock

import numpy as np
import pytest

pytest.importorskip("mpmath")

from superglm.distributional.kernels._declared_bounds import gpd_window_jets  # noqa: E402
from tests import _route_edges as edges  # noqa: E402
from tests._oracle_store import read_or_run  # noqa: E402
from tests._route_edges import _reference_choices  # noqa: E402

BY_NAME = {route.name: route for route in edges.ROUTES}
# What mpmath may spend per route: these laws cost most per reference.
REFERENCES = {
    "two_piece_mean": 30,
    "generalized_gamma_location": 20,
    "generalized_gamma_mean": 30,
    "tweedie_prior": 12,
    "tweedie_frequency": 12,
    "tweedie_predictor_prior": 12,
    "tweedie_predictor_frequency": 12,
}
MUTATED = 1.0 + 1e-7

_references = read_or_run(
    "compiled_route_edges", lambda name, row, unit: _reference_choices(BY_NAME[name], row, unit)
)


def _sweep(route, columns, **kwargs):
    by_name = lambda route, row, unit: _references(route.name, row, unit)  # noqa: E731
    with mock.patch.object(edges, "_reference_choices", by_name):
        return edges.sweep(route, columns, **kwargs)


@pytest.mark.parametrize("route", edges.ROUTES, ids=lambda route: route.name)
def test_a_compiled_row_reads_as_well_as_its_array_row(route):
    """The rule of ``tests/_route_edges.py``, over the route's grid: a row that fails names itself."""
    columns = route.grid(False)
    failures, counts = _sweep(
        route, columns, max_references=REFERENCES.get(route.name, 40), audit=10
    )
    assert not failures, failures[:5]
    assert counts["compiled"] >= 0.3 * counts["rows"], counts


def _served(route_name: str, *row: float) -> bool:
    route = BY_NAME[route_name]
    columns = tuple(np.array([value]) for value in row)
    k = len(route.units(columns))
    return bool(edges.compiled_rows(route, columns, k, k * (k + 1) // 2)[1][0])


@pytest.mark.parametrize(
    ("skew", "compiled"),
    [
        (0.0, True),
        (0.99, True),
        (-0.99, True),
        (np.nextafter(0.99, 1.0), False),
        (np.nextafter(-0.99, -1.0), False),
        (1.0 - 1e-12, False),
        (-1.0 + 1e-12, False),
    ],
)
def test_a_two_piece_mean_row_past_its_skew_limit_is_the_array_routes(skew, compiled):
    assert _served("two_piece_mean", 1.0, 1.0, 0.5, skew, 1.0) is compiled


@pytest.mark.parametrize(
    ("shape", "compiled"),
    [(0.0, True), (0.5, True), (1.0, True), (-1e-12, False), (-0.5, False), (-1.0, False)],
)
def test_a_pareto_row_below_its_familys_shape_domain_is_the_array_routes(shape, compiled):
    assert _served("generalized_pareto", 0.3, 1.2, shape, 1.0) is compiled


@pytest.mark.parametrize(
    ("scale", "compiled"),
    [(1.0, True), (1e-4, True), (np.nextafter(1e-4, 0.0), False), (1e-8, False), (1e-18, False)],
)
def test_a_two_piece_mean_row_below_its_scale_limit_is_the_array_routes(scale, compiled):
    assert _served("two_piece_mean", 1.0, 1.0, scale, -0.6, 1.0) is compiled


def test_a_row_at_a_tiny_scale_reads_the_same_beside_any_other_row():
    """The reviewed row: at ``scale = 1e-18`` the compiled value read ``-9588``, and ``41.4``, the
    array route's, once an unrelated row past the range gate sent its chunk to the array route."""

    def rows(*columns):
        y, mean, scale, skew = (np.array(column) for column in columns)
        return edges.two_piece_kernel.mean_rows(
            y, mean, scale, skew, np.ones_like(y), derivative_order=2
        )

    alone = rows([1.0], [1.0], [1e-18], [-0.6])
    beside = rows([1.0, 2.0**201], [1.0, 2.0**201], [1e-18, 0.1], [-0.6, 0.0])
    assert alone.optimizing_log_likelihood[0] == beside.optimizing_log_likelihood[0]
    assert np.array_equal(alone.score[0], beside.score[0])
    assert np.array_equal(alone.hessian_packed[0], beside.hessian_packed[0])


def test_a_pareto_row_next_to_a_negative_shape_endpoint_keeps_its_scale_entries():
    """The reviewed rows: at ``shape = -1`` the exact scale score is ``-1/scale`` and the exact
    scale curvature ``1/scale^2``, whatever the response.  The compiled route read ``0.7458`` for
    ``0.6944`` at a gap of ``1e-5``, and ``30.0`` for ``-0.8333`` at a gap of ``1e-9``."""
    scale = 1.2

    def row(gap):
        return BY_NAME["generalized_pareto"].call(
            tuple(np.array([v]) for v in (scale * (1.0 - gap), scale, -1.0, 1.0))
        )

    assert row(1e-5).hessian_packed[0, 0] == pytest.approx(1.0 / scale**2, rel=1e-5)
    assert row(1e-9).score[0, 0] == pytest.approx(-1.0 / scale, rel=1e-6)


@pytest.mark.parametrize(
    ("eta_mean", "eta_phi", "compiled"),
    [
        (100.0, -100.0, True),
        (-100.0, 100.0, True),
        (float(np.nextafter(100.0, 101.0)), 0.0, False),
        (0.0, float(np.nextafter(-100.0, -101.0)), False),
    ],
)
def test_a_tweedie_zero_row_past_its_window_is_the_natural_routes(eta_mean, eta_phi, compiled):
    assert _served("tweedie_predictor_prior", 0.0, eta_mean, eta_phi, 0.0, 1.0) is compiled


@pytest.mark.parametrize("order", (0, 2))
@pytest.mark.parametrize(
    ("eta_mean", "eta_phi"),
    [
        (0.5, -746.0),
        (0.5, -740.0),
        (0.5, 710.0),
        (0.5, float("inf")),
        (0.5, float("-inf")),
        (0.5, float("nan")),
        (-746.0, 0.5),
        (-740.0, 0.5),
        (710.0, 0.5),
        (float("inf"), 0.5),
        (float("-inf"), 0.5),
        (float("nan"), 0.5),
    ],
)
def test_a_tweedie_positive_row_past_the_normal_range_is_the_natural_routes(
    eta_mean, eta_phi, order
):
    """Declined at both orders, where a value would hide the natural route's refusal and a
    derivative would divide by a dispersion of zero. Mutation check: drop the test from the kernel."""
    y, weight = np.array([2.0]), np.ones(1)
    rows = edges.tweedie_kernel.tweedie_predictor_rows(y, weight, "prior", edges._POWER_LINK, False)
    stack = np.empty((9, 1))
    stack[:3, 0] = eta_mean, eta_phi, 0.0
    assert rows.evaluate(0, 0, 1, stack, order) == (False, 0.0)


@pytest.mark.parametrize("order", (0, 2))
@pytest.mark.parametrize(
    ("count", "eta_mean", "eta_theta", "weight"),
    [
        (0.0, 320.0, 0.0, 1.0),
        (0.0, -320.0, 0.0, 1.0),
        (2.0, 0.0, -320.0, 1.0),
        (0.0, 0.0, 0.0, 2.0**-460),
        (0.0, 320.0, 0.0, 2.0**-100),
        (0.0, 70.0, 320.0, 2.0**-460),
        (0.0, 280.0, 348.0, 1.0),
        (0.0, 0.0, 710.0, 1.0),
        (1.0, 710.0, 0.0, 1.0),
        (1.0, float("nan"), 0.0, 1.0),
        (0.0, 0.0, float("nan"), 1.0),
        (0.0, 0.0, float("inf"), 1.0),
        (1.0, float("-inf"), 0.0, 1.0),
    ],
    ids=(
        "mean",
        "small_mean",
        "size",
        "weight",
        "mean_scaled_into_the_domain",
        "weight_of_a_poisson_limit",
        "poisson_surrogate",
        "size_overflow",
        "mean_overflow",
        "nan_mean",
        "nan_size",
        "infinite_size",
        "zero_mean",
    ),  # fmt: skip
)
def test_a_negative_binomial_row_past_its_domain_is_the_natural_routes(
    count, eta_mean, eta_theta, weight, order
):
    """Declined at both orders where the natural route refuses the row: a parameter, weight or
    Poisson surrogate outside the kernel's domain, or a predictor its link leaves infinite or
    undefined. Mutation check: drop the size's test from the rows, or a domain test from the
    count-0 closed form."""
    rows = edges.nb_kernel.negative_binomial_predictor_rows(
        np.array([count]), np.array([weight]), "prior", 0.0
    )
    stack = np.empty((7, 1))
    stack[:2, 0] = eta_mean, eta_theta
    assert rows.evaluate(0, 0, 1, stack, order) == (False, 0.0)
    route = BY_NAME["negative_binomial_predictor_prior"]
    columns = tuple(np.array([v]) for v in (count, eta_mean, eta_theta, weight))
    with np.errstate(all="ignore"):
        assert not edges.array_rows(route, columns, 2, 3)[1][0]


@pytest.mark.parametrize(
    "eta_power", [37.0, -38.0, 40.0, -40.0, float("inf"), float("-inf"), float("nan")]
)
@pytest.mark.parametrize("y", [0.0, 2.0], ids=("zero", "positive"))
def test_a_tweedie_row_with_its_power_on_a_wall_is_the_natural_routes_to_refuse(y, eta_power):
    """The family's power is strictly inside its walls: the natural route refuses this row, so a
    trial reaching it is rejected, and a compiled number there would accept it."""
    route = BY_NAME["tweedie_predictor_prior"]
    columns = tuple(np.array([v]) for v in (y, 0.5, 0.2, eta_power, 1.0))
    with np.errstate(all="ignore"):
        assert not _served("tweedie_predictor_prior", y, 0.5, 0.2, eta_power, 1.0)
        assert not edges.array_rows(route, columns, 3, 6)[1][0]


def test_a_tweedie_row_whose_weighted_value_overflows_is_the_natural_routes_to_refuse():
    """The series finishes at about ``-1e304``, and a frequency of ``2^53`` takes it past float64."""
    row = (5e-324, 0.0, -700.0, -10.0)

    def value_trial(weight):
        y, weights = np.array([row[0]]), np.array([weight])
        rows = edges.tweedie_kernel.tweedie_predictor_rows(
            y, weights, "frequency", edges._POWER_LINK, False
        )
        stack = np.empty((9, 1))
        stack[:3, 0] = row[1:]
        return rows.evaluate(0, 0, 1, stack, 0)

    finished, value = value_trial(1.0)
    assert finished and -1e305 < value < -1e303
    assert value_trial(2.0**53) == (False, 0.0)
    with pytest.raises(edges.tweedie_kernel.TweedieNumericalRefusal):
        edges.tweedie_kernel.evaluate_tweedie_rows(
            np.array([row[0]]),
            np.ones(1),
            np.exp(np.array([row[2]])),
            edges._POWER_LINK.inverse(np.array([row[3]])),
            np.array([2.0**53]),
            "frequency",
            derivative_order=0,
        )


def test_positive_shape_rows_are_compiled_up_to_their_finite_limits():
    """The limit takes no row of the family's domain: a shape of zero or one, ties and far tails."""
    for shape in (0.0, 1e-50, 1e-8, 0.5, 1.0):
        for y in (0.0, 1e-30, 1.0, 1e30):
            assert _served("generalized_pareto", y, 1.0, shape, 1.0)


def test_a_pareto_shape_past_the_family_domain_takes_the_array_route():
    """The reviewed row: ``scale/y = 1e-120`` underflows the tail engine's square of it before a
    shape of ``1e50`` scales it back, which read a scale curvature of ``-2e70`` for ``-1e70``."""
    assert not _served("generalized_pareto", 1e60, 1e-60, 1e50, 1.0)
    assert not _served("generalized_pareto", 1.0, 1.0, float(np.nextafter(1.0, 2.0)), 1.0)
    row = BY_NAME["generalized_pareto"].call(tuple(np.array([v]) for v in (1e60, 1e-60, 1e50, 1.0)))
    assert row.hessian_packed[0, 0] == pytest.approx(-1e70, rel=1e-3)


@pytest.mark.parametrize("shape", [-0.2, 2.0])
def test_a_narrow_pareto_window_outside_the_family_domain_reads_its_tails(shape):
    """The density kernel marks such a shape, and the window must not read that mark as its value:
    ``log(S(lower) - S(upper))`` against mpmath, on a window the quadrature would otherwise take."""
    mp = pytest.importorskip("mpmath")
    lower, upper, scale = 1.0, 1.0 + 1e-4, 2.0
    value = gpd_window_jets(
        np.array([lower]),
        np.array([upper]),
        np.array([scale]),
        np.array([shape]),
        order=2,
    )[0][0]
    with mp.workdps(60):
        survival = [
            (1 + mp.mpf(shape) * mp.mpf(y) / mp.mpf(scale)) ** (-1 / mp.mpf(shape))
            for y in (lower, upper)
        ]
        exact = float(mp.log(survival[0] - survival[1]))
    assert value == pytest.approx(exact, rel=1e-9)


def _edge_rows(name: str):
    """The rows of one route's grid at one edge, where its conditioning leaves ``MUTATED`` visible."""
    route = BY_NAME[name]
    columns = route.grid(False)
    inside = _EDGES[name][0](columns) & (route.conditioning(columns) <= 1e3)
    return route, tuple(c[inside] for c in columns)


def _off_jets(original, edge_of):
    def density_rows(*args, **kwargs):
        jets = original(*args, **kwargs)
        if jets is None:
            return None
        inside = edge_of(args[2], *args[3])
        jets[2][inside, :] *= MUTATED
        return jets

    return density_rows


def _off_evaluation(original, edge_of):
    def evaluated(*args, **kwargs):
        rows = original(*args, **kwargs)
        if rows is None:
            return None
        hessian = np.array(rows.hessian_packed)
        hessian[edge_of(*args)] *= MUTATED
        return replace(rows, hessian_packed=hessian)

    return evaluated


def _off_negative_binomial(original, edge_of):
    def compiled_rows(counts, continuous, prior, order):
        rows = original(counts, continuous, prior, order)
        if rows is None:
            return None
        hessian = np.array(rows.hessian_packed)
        hessian[edge_of(counts, *continuous)] *= MUTATED
        return replace(rows, hessian_packed=hessian)

    return compiled_rows


def _off_predictor_rows(original, edge_of):
    """The row kernel takes its rows through ``stack``, so the off entries are made there."""

    def rows(y, weight, mode, row_start, first, last, stack, *args):
        inside = edge_of(y[row_start + first], *stack[:3, first], weight[row_start + first])
        result = original(y, weight, mode, row_start, first, last, stack, *args)
        if inside:
            stack[:6, first:last] *= MUTATED
        return result

    return rows


def _off_negative_binomial_predictor_rows(original, edge_of):
    """The row kernel takes its rows through ``stack``, so the off entries are made there."""

    def rows(counts, weights, prior, row_start, first, last, stack, *args):
        row = row_start + first
        inside = edge_of(float(counts[row]), *stack[:2, first], weights[row])
        result = original(counts, weights, prior, row_start, first, last, stack, *args)
        if inside:
            stack[:3, first:last] *= MUTATED
        return result

    return rows


def _column(index, test):
    return lambda columns: test(columns[index])


# Per route: the grid's edge, the attribute to replace and how, and the edge in that callee's terms.
_EDGES = {
    "gamma_prior": (
        _column(2, lambda cv: cv <= 1e-10),
        (edges.gamma_kernel, "density_rows", _off_jets, lambda y, mean, cv: cv <= 1e-10),
    ),
    "gamma_frequency": (
        _column(2, lambda cv: cv >= 1e10),
        (edges.gamma_kernel, "density_rows", _off_jets, lambda y, mean, cv: cv >= 1e10),
    ),
    "generalized_pareto": (
        _column(2, lambda xi: xi == 0.0),
        (edges.pareto_kernel, "density_rows", _off_jets, lambda y, psi, xi: xi == 0.0),
    ),
    "log_normal_mean": (
        _column(2, lambda s: s >= 1e5),
        (edges.log_normal_kernel, "density_rows", _off_jets, lambda y, m, s: s >= 1e5),
    ),
    "two_piece_location": (
        _column(3, lambda e: np.abs(e) >= 0.999),
        (edges.two_piece_kernel, "density_rows", _off_jets, lambda y, mu, s, e: np.abs(e) >= 0.999),
    ),
    "two_piece_mean": (
        _column(3, lambda e: np.abs(e) >= 0.9),
        (edges.two_piece_kernel, "density_rows", _off_jets, lambda y, m, s, e: np.abs(e) >= 0.9),
    ),
    "negative_binomial_prior": (
        _column(0, lambda c: c >= 256.0),
        (edges.nb_kernel, "_compiled_rows", _off_negative_binomial, lambda c, m, t, w: c >= 256),
    ),
    "negative_binomial_frequency": (
        _column(2, lambda t: t >= 1e30),
        (edges.nb_kernel, "_compiled_rows", _off_negative_binomial, lambda c, m, t, w: t >= 1e30),
    ),
    "generalized_gamma_location": (
        _column(3, lambda q: np.abs(q) <= 1e-12),
        (
            edges.gg_kernel,
            "_compiled_rows",
            _off_evaluation,
            lambda y, first, s, q, m, **_: np.abs(q) <= 1e-12,
        ),
    ),
    "generalized_gamma_mean": (
        _column(3, lambda q: q <= -3.0),
        (edges.gg_kernel, "_compiled_rows", _off_evaluation, lambda y, m, s, q, w, **_: q <= -3.0),
    ),
    "tweedie_prior": (
        _column(3, lambda p: p >= 1.95 - 1e-9),
        (
            edges.tweedie_kernel,
            "evaluate_tweedie_rows",
            _off_evaluation,
            lambda y, m, d, p, *_, **__: p >= 1.95 - 1e-9,
        ),
    ),
    "tweedie_frequency": (
        _column(3, lambda p: p <= 1.05 + 1e-9),
        (
            edges.tweedie_kernel,
            "evaluate_tweedie_rows",
            _off_evaluation,
            lambda y, m, d, p, *_, **__: p <= 1.05 + 1e-9,
        ),
    ),
    "tweedie_predictor_prior": (
        _column(3, lambda eta_power: eta_power <= -10.0),
        (
            edges.tweedie_kernel._compiled,
            "_tweedie_predictor_rows",
            _off_predictor_rows,
            lambda y, eta_mean, eta_phi, eta_power, w: eta_power <= -10.0,
        ),
    ),
    "tweedie_predictor_frequency": (
        _column(1, lambda eta_mean: np.abs(eta_mean) >= 50.0),
        (
            edges.tweedie_kernel._compiled,
            "_tweedie_predictor_rows",
            _off_predictor_rows,
            lambda y, eta_mean, eta_phi, eta_power, w: abs(eta_mean) >= 50.0,
        ),
    ),
    "negative_binomial_predictor_prior": (
        lambda columns: (columns[0] == 0.0) & (columns[1] <= -50.0),
        (
            edges.nb_kernel._compiled,
            "predictor_rows",
            _off_negative_binomial_predictor_rows,
            lambda count, eta_mean, eta_theta, w: count == 0.0 and eta_mean <= -50.0,
        ),
    ),
    "negative_binomial_predictor_frequency": (
        _column(2, lambda eta_theta: eta_theta >= 50.0),
        (
            edges.nb_kernel._compiled,
            "predictor_rows",
            _off_negative_binomial_predictor_rows,
            lambda count, eta_mean, eta_theta, w: eta_theta >= 50.0,
        ),
    ),
}


@pytest.mark.parametrize("name", sorted(_EDGES))
def test_the_sweep_fails_a_compiled_entry_off_by_a_small_factor_near_an_edge(name):
    route, columns = _edge_rows(name)
    assert len(columns[0]) > 0
    module, attribute, wrap, edge_of = _EDGES[name][1]
    with mock.patch.object(module, attribute, wrap(getattr(module, attribute), edge_of)):
        # Two references check the worst-gap row plus one random draw.
        failures, _ = _sweep(route, columns, max_references=2)
    assert failures, "a Hessian off by 1e-7 near this edge went unreported"


def _flip_negative_binomial_mean_curvature(original, edge_of):
    """The mean curvature's sign flipped, through ``stack`` as in the entries above."""

    def rows(counts, weights, prior, row_start, first, last, stack, *args):
        row = row_start + first
        inside = edge_of(float(counts[row]), *stack[:2, first], weights[row])
        result = original(counts, weights, prior, row_start, first, last, stack, *args)
        if inside:
            stack[0, first:last] *= -1.0
        return result

    return rows


def _rows_at(count, eta_mean, eta_theta, weight):
    return lambda c: (c[0] == count) & (c[1] == eta_mean) & (c[2] == eta_theta) & (c[3] == weight)


# Per route: grid rows where one curvature entry is well conditioned beside an entry that cancels,
# and a mutation of that entry alone, which an allowance sized to the row's worst entry passes.
_SINGLE_ENTRIES = {
    "negative_binomial_predictor_frequency": (
        _rows_at(1.0, -50.0, -50.0, 1.0),
        (
            edges.nb_kernel._compiled,
            "predictor_rows",
            _flip_negative_binomial_mean_curvature,
            lambda count, eta_mean, eta_theta, w: (count, eta_mean, eta_theta) == (1, -50, -50),
        ),
    ),
}


@pytest.mark.parametrize("name", sorted(_SINGLE_ENTRIES))
def test_the_sweep_fails_one_well_conditioned_entry_of_the_wrong_sign(name):
    """The reviewed row: count 1, both predictors at ``-50`` and a unit weight, whose mean
    curvature ``mu theta/T^2 (1 + theta)`` is ``1/4`` to rounding, while its size curvature sums
    terms of order one down to the size's order. Each entry is held to its own scale, so a mean
    curvature of ``-1/4`` is reported."""
    route = BY_NAME[name]
    columns = route.grid(False)
    columns = tuple(c[_SINGLE_ENTRIES[name][0](columns)] for c in columns)
    assert len(columns[0]) > 0
    module, attribute, wrap, edge_of = _SINGLE_ENTRIES[name][1]
    with mock.patch.object(module, attribute, wrap(getattr(module, attribute), edge_of)):
        failures, _ = edges.sweep(route, columns, max_references=6)
    assert failures, "a well-conditioned curvature of the wrong sign went unreported"
