"""Tests for LinearConstraintSet type and GroupInfo constraint extensions."""

from dataclasses import replace

import numpy as np
import pytest

from superglm.types import GroupInfo, LinearConstraintSet


class TestLinearConstraintSet:
    def test_create(self):
        A = np.array([[1, -1, 0], [0, 1, -1]])
        b = np.zeros(2)
        cs = LinearConstraintSet(A=A, b=b)
        assert cs.A.shape == (2, 3)
        assert cs.b.shape == (2,)

    def test_n_constraints(self):
        A = np.array([[1, -1, 0], [0, 1, -1]])
        b = np.zeros(2)
        cs = LinearConstraintSet(A=A, b=b)
        assert cs.n_constraints == 2

    def test_n_params(self):
        A = np.array([[1, -1, 0], [0, 1, -1]])
        b = np.zeros(2)
        cs = LinearConstraintSet(A=A, b=b)
        assert cs.n_params == 3

    def test_check_feasibility(self):
        A = np.array([[1, -1, 0], [0, 1, -1]])
        b = np.zeros(2)
        cs = LinearConstraintSet(A=A, b=b)
        # [3, 2, 1] satisfies both constraints (1>=0, 1>=0)
        assert cs.is_feasible(np.array([3.0, 2.0, 1.0]))
        # [1, 2, 3] violates both (-1>=0 fails)
        assert not cs.is_feasible(np.array([1.0, 2.0, 3.0]))

    def test_compose_with_projection(self):
        """A_solver = A_raw @ P maps constraints into projected space."""
        A_raw = np.array([[1, -1, 0, 0], [0, 1, -1, 0], [0, 0, 1, -1]])
        b = np.zeros(3)
        P = np.random.default_rng(42).standard_normal((4, 3))
        cs_raw = LinearConstraintSet(A=A_raw, b=b)
        cs_proj = cs_raw.compose(P)
        np.testing.assert_allclose(cs_proj.A, A_raw @ P)
        np.testing.assert_array_equal(cs_proj.b, b)
        assert cs_proj.n_params == 3


def _row_across(owner: str, other: str, n_rows: int = 2, seed: int = 0):
    """Two groups, ``owner`` of width 3 and ``other`` of width 2, and rows that sit on both."""
    from superglm.types import GroupSlice

    rng = np.random.default_rng(seed)
    own, part, bound = (
        rng.normal(size=(n_rows, 3)),
        rng.normal(size=(n_rows, 2)),
        rng.normal(size=n_rows),
    )
    rows = LinearConstraintSet(own, bound, linked=((other, part),))
    return {owner: GroupSlice(owner, 0, 3, constraints=rows), other: GroupSlice(other, 3, 5)}, rows


class TestRowsAcrossGroups:
    """A row whose columns sit in more than one group (``LinearConstraintSet.linked``)."""

    def test_feasibility_reads_every_group_the_row_sits_on(self):
        """``u + v >= 0`` is decided by both coefficients, not by the owning group's alone.

        Mutation: reading ``A @ theta`` only passes (1, -2) and fails (-1, 2).
        """
        rows = LinearConstraintSet(np.ones((1, 1)), np.zeros(1), linked=(("v", np.ones((1, 1))),))
        assert not rows.is_feasible(np.array([1.0]), linked={"v": np.array([-2.0])})
        assert rows.is_feasible(np.array([-1.0]), linked={"v": np.array([2.0])})
        with pytest.raises(ValueError, match="also sit on group 'v'"):
            rows.is_feasible(np.array([1.0]))

    def test_compose_maps_the_owning_group_and_keeps_the_rest(self):
        _, rows = _row_across("t", "t:z")
        P = np.random.default_rng(1).normal(size=(3, 2))
        mapped = rows.compose(P)
        np.testing.assert_array_equal(mapped.A, rows.A @ P)
        assert mapped.linked == rows.linked

    @pytest.mark.parametrize("owner_first", [True, False])
    def test_stack_puts_each_part_at_its_own_group(self, owner_first):
        """The stacked row is the same whichever of its groups comes first in the vector."""
        from superglm.types import GroupSlice, stack_group_constraints

        groups, rows = _row_across("t", "t:z")
        if not owner_first:
            groups = {"t:z": GroupSlice("t:z", 0, 2), "t": replace(groups["t"], start=2, end=5)}
        free = GroupSlice("free", 5, 6)
        plain = LinearConstraintSet(np.eye(2), np.array([0.5, -0.5]))
        last = GroupSlice("last", 6, 8, constraints=plain)
        A, b, held = stack_group_constraints([*groups.values(), free, last], 9, offset=1)
        expected = np.zeros((4, 9))
        expected[:2, 1 + groups["t"].start : 1 + groups["t"].end] = rows.A
        expected[:2, 1 + groups["t:z"].start : 1 + groups["t:z"].end] = rows.linked[0][1]
        expected[2:, 7:9] = plain.A
        np.testing.assert_array_equal(A, expected)
        np.testing.assert_array_equal(b, np.concatenate([rows.b, plain.b]))
        assert held == [slice(0, 2), slice(2, 4)]

    def test_stack_without_links_is_the_per_group_embedding(self):
        """Groups whose rows stay inside them stack to the arrays a loop over them builds."""
        from superglm.types import GroupSlice, stack_group_constraints

        rng = np.random.default_rng(2)
        widths, counts = (3, 2, 4, 1), (2, None, 0, 3)
        groups, start = [], 0
        for i, (width, count) in enumerate(zip(widths, counts, strict=True)):
            rows = (
                None
                if count is None
                else LinearConstraintSet(rng.normal(size=(count, width)), rng.normal(size=count))
            )
            groups.append(GroupSlice(f"g{i}", start, start + width, constraints=rows))
            start += width
        blocks, bounds = [], []
        for g in groups:
            if g.constraints is not None:
                block = np.zeros((g.constraints.n_constraints, start))
                block[:, g.sl] = g.constraints.A
                blocks.append(block)
                bounds.append(g.constraints.b)
        A, b, held = stack_group_constraints(groups, start)
        np.testing.assert_array_equal(A, np.vstack(blocks))
        np.testing.assert_array_equal(b, np.concatenate(bounds))
        assert A.dtype == np.float64 and A.flags.c_contiguous
        assert held == [slice(0, 2), slice(2, 2), slice(2, 5)]
        nothing = stack_group_constraints([groups[1]], 2)
        assert nothing[0].shape == (0, 2) and nothing[1].shape == (0,) and nothing[2] == []

    def test_stack_refuses_a_part_that_does_not_fit_its_group(self):
        """A part is never broadcast into a group or dropped with a group that is absent."""
        from superglm.types import GroupSlice, stack_group_constraints

        groups, rows = _row_across("t", "t:z")
        narrow = replace(rows, linked=(("t:z", np.ones((2, 1))),))
        with pytest.raises(ValueError, match=r"group 't:z'.*2 rows on 2 columns"):
            stack_group_constraints([replace(groups["t"], constraints=narrow), groups["t:z"]], 5)
        with pytest.raises(ValueError, match="group 't:z', which is not among"):
            stack_group_constraints([groups["t"], GroupSlice("other", 3, 5)], 5)


class TestGroupInfoConstraints:
    """GroupInfo carries optional constraint metadata."""

    def test_default_no_constraints(self):
        info = GroupInfo(columns=None, n_cols=5)
        assert info.constraints is None
        assert info.monotone_engine is None

    def test_with_constraints(self):
        A = np.eye(3)
        b = np.zeros(3)
        cs = LinearConstraintSet(A=A, b=b)
        info = GroupInfo(
            columns=None,
            n_cols=3,
            constraints=cs,
            monotone_engine="qp",
        )
        assert info.constraints is not None
        assert info.monotone_engine == "qp"

    def test_raw_to_solver_map(self):
        info = GroupInfo(
            columns=None,
            n_cols=3,
            raw_to_solver_map=np.eye(4, 3),
        )
        assert info.raw_to_solver_map.shape == (4, 3)
