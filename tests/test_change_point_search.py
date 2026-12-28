"""The search for change points, with a table of criteria in place of the fits.

A table gives each combination of positions the rise of its criterion above the base fit's.
"""

from itertools import permutations, product

import numpy as np
import pytest

from superglm.solvers.change_point_search import Refit, on_refit, search

D = 3.84
TIE = 1e-6 * D  # the most two criteria can differ by and tie, at a dispersion of 1


def look(table, *, states=None, stretches=None, unasked=None, scale=1.0, blocks=None):
    """Search ``table``; ``unasked`` is the fit with a nested point's stronger rule given no stretch.

    ``blocks`` groups coupled change-point indices; defaults to one block containing all points.
    """
    states = states or {}
    blocks = blocks or [tuple(range(len(next(iter(table)))))]
    return search(
        {points: {tuple(c[i] for i in points) for c in table} for points in blocks},
        lambda c: Refit(states.get(c, "converged"), table[c], fit=c),
        stretches=stretches or {},
        unasked=unasked or (lambda c, point: Refit("converged", table[c])),
        cutoff=D,
        scale=scale,
        tolerance=1e-6,
    )


def line(rises, first=1):
    """One change point: a criterion per position, from ``first`` up."""
    return {(first + i,): rise for i, rise in enumerate(rises)}


def level_above(c):
    """The length of a level stretch from the position to 12."""
    return 12 - c[0]


# the best fit


@pytest.mark.parametrize("base", [0.0, 1e6, -1e6])
def test_the_deeper_of_two_dips_wins(base):
    out = look(line([base + j for j in (9.0, 1.0, 5.0, 8.0, 0.0, 6.0)]))
    assert out.chosen == out.reference == (5,)
    assert out.about_as_well == ((2,), (5,))


def test_every_position_is_refitted_so_the_one_a_quick_score_passes_over_wins():
    """The review's Poisson spline: the criterion after one step ranks position 6 fourth."""
    table = line([47.03141, 47.83841, 47.83841, 47.83841, 46.85424, 43.04251])
    seen = []

    def refit(c):
        seen.append(c)
        return Refit("converged", table[c])

    out = search(
        {(0,): table}, refit, stretches={}, unasked=None, cutoff=D, scale=1.0, tolerance=1e-6
    )
    assert sorted(seen) == sorted(table)
    assert out.chosen == (6,)
    assert out.about_as_well == ((5,), (6,))
    assert out.excess[(1,)] - D == pytest.approx(0.1489, abs=1e-4)


def test_two_change_points_are_chosen_together():
    """The review's two related terms: one at a time stops at (1, 4), 2.917 above the best."""
    rows = [
        [915.604, 986.903, 986.903, 902.289],
        [915.604, 1041.207, 1041.207, 1041.207],
        [915.604, 1041.207, 1041.207, 1041.207],
        [899.372, 1041.207, 1041.207, 1041.207],
    ]
    out = look({(i + 1, j + 1): rows[i][j] for i, j in product(range(4), repeat=2)})
    assert out.chosen == (4, 1)
    assert out.about_as_well == ((1, 4), (4, 1))
    # each point's profile holds the other where it was found, so (1, 4) is in neither
    assert out.profiles == (
        ((1, 1), (2, 1), (3, 1), (4, 1)),
        ((4, 1), (4, 2), (4, 3), (4, 4)),
    )


# Change points across several terms


def valleys(a, b, c):
    """Return a synthetic surface with two valleys in ``a`` (the deeper far from the middle) coupled to ``b`` and ``c``."""
    deep, shallow = 6.0 * (a - 13) ** 2, 40.0 + 6.0 * (a - 6) ** 2
    return min(deep, shallow) + 3.0 * (b - (12 - a) / 2) ** 2 + 5.0 * (c - 3 - a / 4) ** 2


def test_blocks_are_searched_for_the_choice_of_the_whole_product():
    """Heuristic search over 2,184 combinations finds the global optimum, profiles and ties in far fewer fits."""
    table = {c: valleys(*c) for c in product(range(14), range(12), range(13))}
    whole, told = look(table), []
    token = on_refit.set(lambda i, n: told.append((i, n)))
    try:
        out = look(table, blocks=[(0,), (1,), (2,)])
    finally:
        on_refit.reset(token)
    assert (out.chosen, out.reference) == (whole.chosen, whole.reference)
    assert out.profiles == whole.profiles and out.tied == whole.tied
    assert len(out.refits) < len(table) / 4
    assert [i for i, _ in told] == [*range(1, len(out.refits) + 1)]
    assert all(i <= n for i, n in told) and told[-1][1] == len(out.refits)


def test_a_search_of_two_curves_leaves_a_worse_valley():
    """Two-term search escapes a shallower valley reached from the middle to find the deeper minimum."""
    table = {
        (a, b): float(
            min(
                h + 7 * (a - i) ** 2 + 7 * (b - j) ** 2 + 9 * (a - i) * (b - j)
                for i, j, h in ((2, 18, 10), (6, 8, 60))
            )
        )
        for a, b in product(range(24), repeat=2)
    }
    out = look(table, blocks=[(0,), (1,)])
    assert table[out.chosen] == min(table.values()) == 10.0
    assert len(out.refits) < len(table)


def test_the_change_points_of_two_curves_move_at_once():
    """Paired diagonal moves find both the global optimum and the longest acceptable stretch along a correlated valley."""
    table = {
        (a, b): 9.0 * (a - b) ** 2 + (0.9 if a < 20 else 5.0) * abs(a - 20)
        for a, b in product(range(26), repeat=2)
    }
    out = look(table, blocks=[(0,), (1,)], stretches={0: lambda c: 26.0 - c[0]})
    assert (out.reference, out.chosen) == ((20, 20), (16, 16))
    assert len(out.refits) < len(table)


@pytest.mark.parametrize("places", [20, 26])
def test_every_combination_is_refitted_up_to_the_limit(places):
    """Two-term grids up to 500 combinations are fitted exhaustively; larger grids use heuristic search."""
    table = {(a, b): float((a + b - 9) ** 2 + a) for a, b in product(range(places), range(25))}
    out = look(table, blocks=[(0,), (1,)])
    assert (len(out.refits) == len(table)) == (len(table) <= 500)
    assert out.chosen == (0, 9)


def test_the_change_points_of_one_curve_move_together():
    """Two change points on the same curve are evaluated as one coupled block so joint moves find the optimum."""
    table = {
        (a, b, c): 9.0 * abs(a - c - 2) + 0.1 * (a - 11) ** 2 + (b - 3) ** 2 + 0.2 * a * b
        for a, b, c in product(range(12), range(11), range(12))
    }
    whole, out = look(table), look(table, blocks=[(0, 2), (1,)])
    assert out.chosen == whole.chosen and len(out.refits) < len(table) / 2


def test_a_search_goes_on_until_a_fit_meets_its_rules_or_gives_up():
    """Search keeps exploring when early candidates fail and stops around 500 fits if no candidate succeeds."""
    table = {c: float(sum(c)) for c in product(range(30), repeat=2)}
    failed = {c: "failed" for c in table if c[0] > 3 or c[1] > 4}
    blocks = [(0,), (1,)]
    out = look(table, states=failed, blocks=blocks)
    assert out.chosen == (0, 0) and len(out.refits) < 400
    out = look(table, states=dict.fromkeys(table, "failed"), blocks=blocks)
    assert out.chosen is None and 500 <= len(out.refits) < 600


# ties


def test_positions_that_tie_go_to_the_lowest_whatever_order_they_come_in():
    table = line([2e-17, 0.0, 1e-17, 2e-3], first=5)
    for order in permutations(table):
        out = look({c: table[c] for c in order})
        assert out.chosen == out.reference == (5,)
        assert out.tied == ((5,), (6,), (7,))
        assert tuple(out.refits) == ((5,), (6,), (7,), (8,))


def test_a_run_of_near_ties_does_not_chain():
    """Each position is within the tolerance of the next, and only 7 is within it of the best."""
    table = line([2.4 * TIE, 1.6 * TIE, 0.8 * TIE, 0.0], first=5)
    for order in permutations(table):
        out = look({c: table[c] for c in order})
        assert out.chosen == (7,)
        assert out.tied == ((7,), (8,))


# the positions that fit about as well


@pytest.mark.parametrize("scale, scaled, unit", [(2.0, True, 2.0), (0.0, False, 1.0)])
def test_the_set_is_measured_in_units_of_the_dispersion(scale, scaled, unit):
    """A fit with no dispersion is compared unscaled, and the outcome says so."""
    out = look(line([0.0, 3.8 * unit, 3.9 * unit]), scale=scale)
    assert out.about_as_well == ((1,), (2,))
    assert out.excess == pytest.approx({(1,): 0.0, (2,): 3.8, (3,): 3.9})
    assert out.scaled is scaled


def test_the_set_is_measured_from_the_best_and_not_from_the_one_chosen():
    """5.0 is within the cut-off of the 1.65 chosen, and not of the best."""
    out = look(line([5.0, 1.65, 0.0]), stretches={0: level_above})
    assert (out.chosen, out.reference) == ((2,), (3,))
    assert out.about_as_well == ((2,), (3,))


# fits that fail or stop short


def test_a_fit_that_fails_cannot_win_and_one_that_stops_short_can():
    """A fit outside its rules has the criterion of a fit without them, the lowest of all."""
    states = {(1,): "failed", (2,): "not_converged"}
    out = look(line([-50.0, 0.0, 1.0]), states=states)
    assert out.chosen == out.reference == (2,)
    assert out.about_as_well == ((2,), (3,))
    assert (1,) not in out.excess
    states_read = [out.refits[c].state for c in out.profiles[0]]
    assert states_read == ["failed", "not_converged", "converged"]


def test_when_no_fit_meets_its_rules_nothing_is_found():
    table = line([0.0, 1.0, 2.0])
    out = look(table, states=dict.fromkeys(table, "failed"), stretches={0: level_above})
    assert out.chosen is None and out.reference is None
    assert out.about_as_well == () and out.profiles == () and out.costs == {}
    assert [r.state for r in out.refits.values()] == ["failed"] * 3


# the longest stretch


def test_a_knee_takes_the_longest_stretch_within_the_cutoff():
    table = line([35.7, 9.19, 1.65, 0.02, 0.02, 0.02, 0.0], first=5)
    out = look(table, stretches={0: level_above})
    assert out.chosen == (7,)
    assert out.reference == (11,)
    assert out.about_as_well == ((7,), (8,), (9,), (10,), (11,))


def test_a_rule_below_the_point_takes_its_longest_stretch_upwards():
    out = look(line([0.0, 0.4, 1.0, 3.0, 5.0]), stretches={0: lambda c: c[0]})
    assert out.chosen == (4,)


@pytest.mark.parametrize("shift, scale", [(0, 1), (100, 1), (0, 1000)])
@pytest.mark.parametrize("moved", [0, 1])
def test_two_nested_points_take_their_longest_in_turn(moved, shift, scale):
    """The first declared takes its longest, the second its own among what is left.

    (30, 40) has the longest two stretches put together, 60 and 40 against 70 and 20.
    """
    rises = {(30, 10): 0, (30, 20): 1, (30, 40): 2, (20, 10): 3, (20, 20): 3.5, (20, 40): 9}

    def units(c):
        return tuple(x * scale + shift if i == moved else x for i, x in enumerate(c))

    (_, zero), (top, _) = units((0, 0)), units((90, 0))
    out = look(
        {units(c): j for c, j in rises.items()},
        stretches={0: lambda c: top - c[0], 1: lambda c: c[1] - zero},
    )
    assert out.chosen == units((20, 20))


@pytest.mark.parametrize("shift, scale", [(0, 1), (100, 1), (0, 0.1), (2000, 1)])
def test_stretches_of_the_same_length_go_to_the_better_fit(shift, scale):
    """Two spans of equally spaced knots differ in the last bit, which must not choose."""
    knots = (np.linspace(18.0, 90.0, 14)[1:-1] + shift) * scale
    starts = range(len(knots) - 2)
    lengths = {float(knots[i + 2] - knots[i]) for i in starts}
    assert len(lengths) > 1
    out = look(
        {(knots[i], knots[i + 2]): float(abs(i - 6)) for i in starts},
        stretches={0: lambda c: c[1] - c[0], 1: lambda c: c[1] - c[0]},
    )
    assert out.chosen == (knots[6], knots[8])


@pytest.mark.parametrize("shift", [0.0, 1e15])
def test_a_shorter_stretch_is_not_called_the_same_length(shift):
    """The check's two stretches, 1.5 and 1 long; the shorter fits better."""
    out = look(
        {(shift, shift + 1.5): 2.0, (shift + 2.0, shift + 3.0): 0.0},
        stretches={0: lambda c: c[1] - c[0]},
    )
    assert out.chosen == (shift, shift + 1.5)


def test_what_is_left_is_settled_among_those_left():
    """The check's two-by-two table, and a third column that ties with its second.

    The longer stretch leaves (1, 1) and (1, 2), neither of which ties with the best of all.
    """
    table = {(0, 0): 0.0, (0, 1): 7.0, (0, 2): 7.0, (1, 0): 5.0, (1, 1): 3.0 + TIE / 2, (1, 2): 3.0}
    out = look(table, stretches={0: lambda c: c[0]})
    assert out.reference == (0, 0)
    assert out.chosen == (1, 1)
    assert out.tied == ((1, 1), (1, 2))


def test_a_knee_no_stretch_fits_about_as_well_as_takes_none():
    """The level stretch from 12 has no length, so the point takes it and asks nothing."""
    table = line([128.4, 128.2, 127.9, 0.0], first=9)
    out = look(table, stretches={0: level_above})
    assert out.chosen == out.reference == (12,)
    assert out.about_as_well == ((12,),)


# the cost


def never(c, point):
    raise AssertionError("that fit is one of those searched")


@pytest.mark.parametrize("scale", [1.0, 2.0])
def test_the_cost_is_the_chosen_stretch_s_above_no_stretch(scale):
    """Whether or not no stretch is the best fit; it stopped short of it here."""
    table = line([x * scale for x in (9.0, 1.65, 0.0, 0.4)], first=9)
    out = look(table, stretches={0: level_above}, unasked=never, scale=scale)
    assert out.chosen == (10,)
    assert out.costs == {0: ((10,), pytest.approx(1.25))}


def test_the_cost_of_a_point_that_takes_no_stretch_is_the_shortest_one_s():
    """The shortest that was fitted: 11's failed."""
    table = line([128.4, 12.3, 5.0, 0.0], first=9)
    out = look(table, states={(11,): "failed"}, stretches={0: level_above}, unasked=never)
    assert out.chosen == (12,)
    assert out.costs == {0: ((10,), pytest.approx(12.3))}


def test_a_search_kept_from_the_end_is_compared_with_the_fit_there():
    asked = []

    def unasked(c, point):
        asked.append((c, point))
        return Refit("not_converged", -53.4)

    out = look(line([9.0, 1.65, 0.0]), stretches={0: level_above}, unasked=unasked)
    assert out.chosen == (2,)
    assert asked == [((2,), 0)]
    assert out.costs == {0: ((2,), pytest.approx(55.05))}


def test_each_cost_holds_the_other_point_where_it_was_found():
    """(2, 1) and (1, 2) are each one point's shortest, beside the other's choice."""
    table = {(1, 1): 9.0, (1, 2): 8.0, (2, 1): 7.0, (2, 2): 0.0}
    none_at_2 = {i: lambda c, i=i: 2 - c[i] for i in range(2)}
    out = look(table, stretches=none_at_2, unasked=never)
    assert out.chosen == (2, 2)
    assert out.costs == {0: ((1, 2), 8.0), 1: ((2, 1), 7.0)}


def test_a_cost_is_never_negative():
    """A fit with no stretch that stopped short of the criterion it can reach."""
    short = Refit("not_converged", 1.2)
    out = look(line([1.0, 0.0]), stretches={0: level_above}, unasked=lambda *_: short)
    assert out.costs == {0: ((1,), 0.0)}


def test_a_cost_whose_second_fit_failed_is_not_known():
    """Two change points, the second of them nested."""
    table = {(1, 1): 0.0, (1, 2): 1.0, (2, 1): 2.0}
    out = look(table, stretches={1: lambda c: 3 - c[1]}, unasked=lambda *_: Refit("failed"))
    assert out.costs == {1: ((1, 1), None)}


def test_no_stretch_fitted_has_no_cost():
    table = line([1.0, 0.0], first=11)
    out = look(table, states={(11,): "failed"}, stretches={0: level_above}, unasked=never)
    assert out.chosen == (12,)
    assert out.costs == {}
