"""The debug work ledger: what it records, what it flags, and that it leaves nothing behind."""

from __future__ import annotations

import functools
import importlib
import inspect
import sys
import threading
import types
import weakref
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import scipy.linalg

import superglm.diagnostics.work_ledger as work_ledger_module
from superglm import Categorical, PSpline, SuperGLM
from superglm.diagnostics.work_ledger import TARGETS, work_ledger
from superglm.solvers.constrained_qp import solve_constrained_qp
from tests.bound_predictor_fixtures import model_from_templates


def _spd(n, seed):
    rng = np.random.default_rng(seed)
    factor = rng.normal(size=(n, n))
    return factor @ factor.T + n * np.eye(n)


def _capped_problem(p=40, seed=0):
    """A coefficient vector with every entry capped: the active set grows one row at a time."""
    rng = np.random.default_rng(seed)
    H = np.eye(p) + 0.5 * np.ones((p, p)) / p
    A = np.vstack([np.eye(p), -np.eye(p)])
    b = np.full(2 * p, -0.35)
    g = H @ rng.normal(0.0, 0.6, p)
    return H, g, A, b


def _bindings():
    """Every binding the ledger may replace: the declared entry points and the names that alias them."""
    import sys

    seen = {}
    for name, module in list(sys.modules.items()):
        if name.startswith(("superglm", "numpy.linalg", "scipy.linalg")) and module is not None:
            seen.update({(name, key): value for key, value in vars(module).items()})
    return seen


def test_qp_saddle_solves_are_counted_with_the_iterations_and_flagged_as_updates(monkeypatch):
    # The primal loop's solves, which the dual method would leave none of.
    monkeypatch.setattr("superglm.solvers.constrained_qp._dual_active_set", lambda *args: None)
    H, g, A, b = _capped_problem()
    with work_ledger() as ledger:
        result = solve_constrained_qp(H, g, A, b, max_iter=200)

    solves = ledger.find("numpy.linalg.solve")
    equilibrations = ledger.find("scipy.linalg.lapack.dsyequb")
    assert result.n_iter > 10
    # One saddle solve per iteration that took a step, plus at most the final certificate.
    assert result.n_iter - 3 <= sum(row.count for row in solves) <= result.n_iter + 1
    assert sum(row.count for row in equilibrations) == sum(row.count for row in solves)
    # Each equilibrated system differs from the last by the one constraint row entering or leaving.
    flagged = sum(row.update_candidates for row in equilibrations)
    assert flagged >= sum(row.count for row in equilibrations) - 2
    assert all(row.caller.endswith("_solve_saddle_direct") for row in solves + equilibrations)


def test_an_exact_repeat_is_flagged_and_distinct_inputs_are_not():
    first, second = _spd(8, 1), _spd(8, 2)
    with work_ledger() as ledger:
        for matrix in (first, second, first.copy(), first, second.copy()):
            np.linalg.cholesky(matrix)
        scipy.linalg.cholesky(first)  # another operation: its own history

    (row,) = ledger.find("numpy.linalg.cholesky")
    assert (row.count, row.repeated) == (5, 3)
    assert ledger.find("scipy.linalg.cholesky")[0].repeated == 0
    assert [flagged.operation for _, flagged in ledger.flagged()] == ["numpy.linalg.cholesky"]


def test_mode_and_other_arguments_make_inputs_distinct():
    matrix = np.random.default_rng(3).normal(size=(9, 5))
    with work_ledger() as ledger:
        np.linalg.qr(matrix, mode="reduced")
        np.linalg.qr(matrix, mode="r")

    assert ledger.find("numpy.linalg.qr")[0].repeated == 0


class _Setting:
    """An object argument: a design or a settings record, whose state the ledger does not read."""


def _repeats_of_calls_with_objects(monkeypatch, collide):
    import superglm.solvers.rank as rank

    monkeypatch.setattr(rank, "decompose_gram", lambda matrix, setting: None)
    if collide:  # every setting object lands on one address: the strongest case of address reuse
        monkeypatch.setattr(
            work_ledger_module,
            "id",
            lambda obj: 0 if isinstance(obj, _Setting) else id(obj),
            raising=False,
        )
    matrix = _spd(5, 27)
    kept, other = _Setting(), _Setting()
    with work_ledger() as ledger:
        rank.decompose_gram(matrix, kept)
        rank.decompose_gram(matrix.copy(), kept)  # equal arrays, the same object: a repeat
        rank.decompose_gram(matrix, other)  # equal arrays, another live object
        rank.decompose_gram(_spd(5, 28), kept)  # another array
        gone = _Setting()
        rank.decompose_gram(matrix, gone)
        del gone
        rank.decompose_gram(matrix, _Setting())  # a new object where the last one was freed
    return ledger.count("decompose_gram"), sum(
        row.repeated for row in ledger.find("decompose_gram")
    )


@pytest.mark.parametrize("collide", [False, True], ids=["real ids", "one id for every object"])
def test_a_repeat_is_equal_arrays_and_the_same_objects_whatever_address_they_have(
    monkeypatch, collide
):
    # Only the second call repeats: a freed object's successor is a new object.
    assert _repeats_of_calls_with_objects(monkeypatch, collide) == (6, 1)


SCALARS = {
    "int64": (np.int64(0), np.int64(1), np.int64(0)),
    "uint8": (np.uint8(1), np.uint8(2), np.uint8(1)),
    "bool": (np.bool_(True), np.bool_(False), np.bool_(True)),
    "float32": (np.float32(0.5), np.float32(0.25), np.float32(0.5)),
    "complex": (1j, 2j, complex(0, 1)),
    "bytes": (b"a", b"b", bytes([97])),
    "slice": (slice(0, 3), slice(0, 4), slice(0, 3)),
}


@pytest.mark.parametrize("case", SCALARS)
def test_a_scalar_is_compared_by_value_whatever_its_type(case):
    # first, second, first (a repeat), a new instance equal to first (a repeat)
    assert _repeats_of_calls()[case] == (4, 2, 0)


def test_two_tolerances_that_decide_a_rank_differently_are_two_inputs():
    matrix = np.diag([1.0, 0.1])
    tolerances = [np.int64(t) for t in (0, 1, 0)]  # three live objects: no address is reused
    with work_ledger() as ledger:
        ranks = [np.linalg.matrix_rank(matrix, tol=tol) for tol in tolerances]

    assert ranks == [2, 0, 2]
    assert ledger.find("numpy.linalg.matrix_rank")[0].repeated == 1  # only the third call


class _Design:
    """What the Gram pass's cost reads of a design."""

    n = p = 5


class _Slotted:
    """An object a weak reference cannot name."""

    __slots__ = ("value",)


UNIDENTIFIABLE = {
    "dict": {"order": 1},
    "bytearray": bytearray(b"x"),
    "slotted object": _Slotted(),
    "nesting beyond the depth read": [[[[1, 2]]]],
}


@functools.cache
def _repeats_of_calls():
    """Return ``(count, repeated, uncounted)`` per call-signature case from one ledger."""
    import superglm.solvers.rank as rank

    calls = {}
    for seed, (case, (first, second, equal)) in enumerate(SCALARS.items(), 100):
        calls[case] = [(_spd(5, seed), setting) for setting in (first, second, first, equal)]
    for seed, (case, setting) in enumerate(UNIDENTIFIABLE.items(), 200):
        # The very same argument twice, with no way to tell it from another; then one that can
        # be identified, and its repeat.
        calls[case] = [(_spd(5, seed), given) for given in (setting, setting, 1, 1)]
    matrix, other = _spd(5, 33), _spd(5, 34)
    calls["nested"] = [
        (matrix, [(slice(0, 2), matrix, 1.0)]),
        (matrix, [(slice(0, 2), matrix.copy(), 1.0)]),  # equal: a repeat
        (matrix, [(slice(0, 2), other, 1.0)]),  # another array inside
        (matrix, [(slice(0, 3), matrix, 1.0)]),  # another slice inside
    ]

    def totals():
        rows = ledger.find("decompose_gram")
        return np.sum([(0, 0, 0)] + [(r.count, r.repeated, r.uncounted) for r in rows], axis=0)

    found = {}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(rank, "decompose_gram", lambda matrix, setting: None)
        with work_ledger() as ledger:
            for case, arguments in calls.items():
                before = totals()
                for each in arguments:
                    rank.decompose_gram(*each)
                found[case] = tuple(totals() - before)
    return found


@pytest.mark.parametrize("case", UNIDENTIFIABLE)
def test_a_call_with_an_argument_that_cannot_be_identified_is_never_counted_as_a_repeat(case):
    assert _repeats_of_calls()[case] == (4, 1, 2)


def test_nested_lists_and_tuples_are_read_to_the_arrays_inside_them():
    assert _repeats_of_calls()["nested"] == (4, 1, 0)


def test_a_carrier_that_is_new_at_every_call_does_not_hide_a_repeat(monkeypatch):
    """The exact route hands every Gram pass a new ``rejected`` and a new centring state."""
    import superglm._group_matrix._group_matrix_centered as centered

    monkeypatch.setattr(
        centered,
        "packed_centered_gram_rhs",
        lambda *, dm, W, z_centered, state=None, rejected=None: None,
    )
    design, other_design = _Design(), _Design()
    W, z = _spd(5, 35), _spd(5, 36)
    with work_ledger() as ledger:
        pass_ = centered.packed_centered_gram_rhs
        pass_(dm=design, W=W, z_centered=z, state=_Setting(), rejected=_Setting())
        pass_(dm=design, W=W.copy(), z_centered=z, state=_Setting(), rejected=_Setting())
        pass_(dm=other_design, W=W, z_centered=z, state=_Setting(), rejected=_Setting())
        pass_(dm=design, W=z, z_centered=z, state=_Setting(), rejected=_Setting())
        pass_(dm=design, W=W, z_centered=z, state=None, rejected=None)

    (row,) = ledger.find("packed_centered_gram_rhs")
    assert ledger.errors == []
    # The second and fifth calls repeat the first; another design or other weights do not.
    assert (row.count, row.repeated, row.uncounted) == (5, 2, 0)


def test_a_gram_pass_that_declines_costs_no_flops_and_one_that_serves_costs_a_pass(monkeypatch):
    import superglm._group_matrix._group_matrix_centered as centered

    answers = iter([None, "a result", None])
    monkeypatch.setattr(
        centered,
        "packed_centered_gram_rhs",
        lambda *, dm, W, z_centered, state=None, rejected=None: next(answers),
    )
    design, W, z = _Design(), _spd(5, 37), _spd(5, 38)
    with work_ledger() as ledger:
        for _ in range(3):
            centered.packed_centered_gram_rhs(dm=design, W=W, z_centered=z)

    (row,) = ledger.find("packed_centered_gram_rhs")
    assert ledger.errors == []
    assert (row.count, row.repeated) == (3, 2)  # a decline still counts as a call
    assert row.flops == design.n * design.p * (design.p + 1)  # the one that served


@pytest.mark.pins_behaviour
def test_a_gram_pass_whose_raw_moments_were_rejected_is_charged_the_pass_it_made(monkeypatch):
    # Mutation check: pricing every ``None`` at zero fails this.
    import superglm._group_matrix._group_matrix_centered as centered

    monkeypatch.setattr(
        centered,
        "packed_centered_gram_rhs",
        lambda *, dm, W, z_centered, state=None, rejected=None: None,
    )
    design, W, z = _Design(), _spd(5, 37), _spd(5, 38)
    with work_ledger() as ledger:
        centered.packed_centered_gram_rhs(
            dm=design, W=W, z_centered=z, rejected=SimpleNamespace(source="factored")
        )
    (row,) = ledger.find("packed_centered_gram_rhs")
    assert ledger.errors == []
    assert row.flops == design.n * design.p * (design.p + 1)


def test_every_declared_carrier_is_an_argument_of_its_entry_point():
    carrying = [target for target in TARGETS if target.carriers]
    for target in carrying:
        holder = work_ledger_module._resolve(target.owner)
        function = (
            holder.__dict__[target.name]
            if isinstance(holder, type)
            else getattr(holder, target.name)
        )
        parameters = inspect.signature(function).parameters
        assert set(target.carriers) <= set(parameters), (target.kind, target.carriers)
        assert target.input not in target.carriers
    assert {target.kind for target in carrying} >= {
        "packed_centered_gram_rhs",
        "build_centered_system",
    }


@pytest.mark.pins_behaviour
def test_the_ledger_does_not_keep_the_objects_it_numbers_alive(monkeypatch):
    import superglm.solvers.rank as rank

    monkeypatch.setattr(rank, "decompose_gram", lambda matrix, setting: None)
    setting = _Setting()
    watcher = weakref.ref(setting)
    with work_ledger():
        rank.decompose_gram(_spd(5, 29), setting)
        del setting
        assert watcher() is None


def _flagged_update(ledger, first, second):
    """Update-candidate increment when ``second`` is factored after ``first``; callers pass fresh
    matrices per pair so the shared ledger does not count them as repeats."""

    def flagged():
        rows = ledger.find("numpy.linalg.eigvalsh")
        return sum(row.update_candidates for row in rows)

    for matrix in (first, second):
        before = flagged()
        np.linalg.eigvalsh(matrix)
    return flagged() - before


def test_a_one_row_or_one_border_change_is_an_update_candidate_and_a_rebuild_is_not():
    base = _spd(12, 4)
    row_changed = base.copy()
    row_changed[3, :] += 1.0
    row_changed[:, 3] = row_changed[3, :]

    def bordered(matrix):
        return np.block([[matrix, np.ones((12, 1))], [np.ones((1, 12)), np.full((1, 1), 50.0)]])

    with work_ledger() as ledger:
        assert _flagged_update(ledger, base, row_changed) == 1
        assert _flagged_update(ledger, _spd(12, 14), bordered(_spd(12, 14))) == 1
        assert _flagged_update(ledger, bordered(_spd(12, 24)), _spd(12, 24)) == 1
        assert _flagged_update(ledger, _spd(12, 34), _spd(12, 5)) == 0
        assert _flagged_update(ledger, _spd(12, 44), _spd(12, 44) * 1.0001) == 0


def test_dropping_or_inserting_an_interior_row_and_column_is_an_update_candidate():
    """The saddle system ``[[H, -A'], [A, 0]]`` loses a constraint that is not the last one."""
    p = 8
    H = np.eye(p) + 0.5 * np.ones((p, p)) / p  # constant diagonal

    def saddle(rows):
        return np.block([[H, -rows.T], [rows, np.zeros((len(rows), len(rows)))]])

    def flat(level):  # every diagonal entry equal, without and with a third row
        matrix = np.full((6, 6), level) + (2.0 - level) * np.eye(6)
        inserted = np.insert(np.insert(matrix, 2, 0.0, axis=0), 2, 0.0, axis=1)
        inserted[2, 2] = 2.0
        return matrix, inserted

    dropped, added = (np.random.default_rng(seed).normal(size=(3, p)) for seed in (30, 31))
    with work_ledger() as ledger:
        assert _flagged_update(ledger, saddle(dropped), saddle(dropped[[0, 2]])) == 1
        assert _flagged_update(ledger, saddle(added[[0, 2]]), saddle(added)) == 1
        assert _flagged_update(ledger, *flat(0.1)) == 1
        assert _flagged_update(ledger, *flat(0.2)[::-1]) == 1


def test_calls_inside_a_library_routine_are_not_counted_again():
    matrix = _spd(10, 6)
    with work_ledger() as ledger:
        scipy.linalg.cholesky(matrix)
        scipy.linalg.eigh(matrix)

    assert {row.operation for row in ledger.rows()} == {
        "scipy.linalg.cholesky",
        "scipy.linalg.eigh",
    }


def test_only_the_last_input_of_each_call_site_is_kept_and_dropped_on_exit():
    with work_ledger() as ledger:
        for seed in range(30):
            np.linalg.cholesky(_spd(40, seed))
            np.linalg.eigvalsh(_spd(40, seed))
        assert len(ledger._last) == 2
        assert ledger._last_bytes == sum(kept.nbytes for kept in ledger._last.values())

    assert (ledger._last, ledger._last_bytes, ledger._seen) == ({}, 0, {})
    assert ledger.count("numpy.linalg.cholesky") == 30  # the rows stay


def test_the_input_budget_evicts_the_oldest_site_and_an_oversize_input_is_not_copied(monkeypatch):
    monkeypatch.setattr(work_ledger_module, "_INPUT_BYTES", 14_000)  # holds four 20x20 copies
    matrix = _spd(20, 0)
    with work_ledger() as ledger:
        for name in ("cholesky", "eigvalsh", "eigh", "svd", "inv", "qr"):
            getattr(np.linalg, name)(matrix)  # looked up inside the block, where it is wrapped
        kept = {site[0] for site in ledger._last}
        assert ledger._last_bytes <= 14_000
        assert kept == {f"numpy.linalg.{name}" for name in ("eigh", "svd", "inv", "qr")}

    with work_ledger() as oversize:
        np.linalg.cholesky(_spd(40, 1))  # 12,800 bytes, over a quarter of the budget
        assert oversize._last == {}
    assert oversize.find("numpy.linalg.cholesky")[0].untracked == 1


def test_a_call_site_is_compared_with_its_own_previous_input_not_a_neighbour_in_the_function():
    def one_row_changed(matrix):
        changed = matrix.copy()
        changed[2, :] += 1.0
        changed[:, 2] = changed[2, :]
        return changed

    def two_sites(first, second):
        np.linalg.eigvalsh(first)
        np.linalg.eigvalsh(second)

    first, second = _spd(10, 20), _spd(10, 21)
    with work_ledger() as ledger:
        two_sites(first, second)
        two_sites(one_row_changed(first), one_row_changed(second))

    assert ledger.find("numpy.linalg.eigvalsh")[0].update_candidates == 2


def test_the_same_value_under_another_keyword_is_another_input():
    matrix = _spd(6, 22)
    with work_ledger() as ledger:
        scipy.linalg.cholesky(matrix.copy(), lower=True)
        scipy.linalg.cholesky(matrix.copy(), overwrite_a=True)

    assert ledger.find("scipy.linalg.cholesky")[0].repeated == 0


def test_an_r_only_qr_costs_half_of_one_that_forms_q_and_syrk_reads_trans_by_position():
    matrix = np.random.default_rng(23).normal(size=(60, 6))

    def flops(call):
        before = ledger.total_flops()
        call()
        return ledger.total_flops() - before

    with work_ledger() as ledger:
        assert flops(lambda: np.linalg.qr(matrix)) == 2 * flops(
            lambda: np.linalg.qr(matrix, mode="r")
        )
        assert flops(lambda: scipy.linalg.blas.dsyrk(1.0, matrix, 0.0, np.zeros((6, 6)), 1)) == (
            60 * 6 * 7
        )


def test_every_declared_entry_point_resolves_and_is_put_back_after_an_exception():
    before = _bindings()
    with pytest.raises(ZeroDivisionError):
        with work_ledger() as ledger:
            assert np.linalg.cholesky is not before[("numpy.linalg", "cholesky")]
            raise ZeroDivisionError
    after = _bindings()

    assert ledger.skipped == []
    assert len(TARGETS) > 40
    assert {key for key in before if before[key] is not after.get(key)} == set()
    assert work_ledger_module._ACTIVE is None
    with work_ledger():  # a new ledger starts cleanly
        pass


def test_one_ledger_records_at_a_time():
    with work_ledger():
        with pytest.raises(RuntimeError, match="already recording"):
            with work_ledger():
                pass


def _glm_frame():
    rng = np.random.default_rng(7)
    n = 150
    frame = pd.DataFrame({"x": rng.uniform(size=n), "g": rng.choice(list("abcd"), n)})
    y = rng.poisson(np.exp(0.3 + np.sin(3 * frame["x"]))).astype(float)
    return frame, y


def test_a_superglm_fit_is_recorded_and_unchanged_by_the_ledger():
    frame, y = _glm_frame()

    def fit():
        model = SuperGLM(family="poisson", features={"x": PSpline(n_knots=6), "g": Categorical()})
        return model.fit_reml(frame, y)

    plain = fit().result.beta
    with work_ledger() as ledger:
        recorded = fit().result.beta

    np.testing.assert_array_equal(recorded, plain)
    assert ledger.errors == []
    assert ledger.count("centered_gram_rhs") + ledger.count("MatrixExecutionPlan.moments") > 0
    assert ledger.count("numpy.linalg.cholesky") + ledger.count("scipy.linalg.cholesky") > 0


def test_a_superlss_fit_is_recorded_and_unchanged_by_the_ledger():
    from superglm.distributional.families.gaussian import GaussianLS
    from superglm.distributional.predictor import Predictor
    from superglm.features import Spline

    rng = np.random.default_rng(8)
    x = rng.uniform(size=120)
    response = np.sin(3 * x) + np.exp(-1.0 + 0.5 * x) * rng.normal(size=120)
    frame = pd.DataFrame({"x": x})

    def fit():
        model = model_from_templates(
            family=GaussianLS(),
            predictors=(
                Predictor("location", {"x": Spline(n_knots=5)}),
                Predictor("scale", {"x": Spline(n_knots=4)}),
            ),
        )
        return model.fit_reml(frame, response).coef_

    plain = dict(fit())
    with work_ledger() as ledger:
        recorded = dict(fit())

    assert ledger.errors == []
    assert recorded.keys() == plain.keys()
    np.testing.assert_array_equal(list(recorded.values()), list(plain.values()))
    assert ledger.count("_evaluate_state_unmeasured") > 0
    assert ledger.count("_assemble_dense_geometry_from_matrices") > 0
    assert "numpy.linalg.eigh" in {row.operation for row in ledger.rows()}


def test_the_report_names_each_operation_once_per_caller():
    with work_ledger() as ledger:
        for seed in range(3):
            np.linalg.cholesky(_spd(6, seed))
    text = ledger.report()

    assert text.count("numpy.linalg.cholesky") == 1
    assert "repeat" in text and "update" in text
    assert ledger.as_dict()["rows"][0]["count"] == 3


def test_a_routine_reached_through_the_warm_get_funcs_cache_is_recorded():
    """SciPy memoizes ``get_blas_funcs``; a lookup before the block holds the original routine."""
    matrix = np.random.default_rng(9).normal(size=(30, 6))
    scipy.linalg.get_blas_funcs("syrk", (matrix,))  # warms the cache outside the block

    with work_ledger() as ledger:
        scipy.linalg.get_blas_funcs("syrk", (matrix,))(1.0, matrix.T)

    assert ledger.count("scipy.linalg.blas.dsyrk") == 1


def test_no_wrapper_stays_in_the_get_funcs_cache_after_the_block():
    """A first lookup inside the block must not leave the wrapper in SciPy's memo for the process."""
    memos = (scipy.linalg.get_lapack_funcs.memo, scipy.linalg.get_blas_funcs.memo)
    saved = [dict(memo) for memo in memos]
    a = np.eye(3) * 2.0
    try:
        for memo in memos:
            memo.clear()
        with work_ledger():
            scipy.linalg.cholesky(a)
            scipy.linalg.get_blas_funcs("syrk", (a,))
        assert not [v for memo in memos for v in memo.values() if hasattr(v, "__wrapped__")]
    finally:
        for memo, original in zip(memos, saved, strict=True):
            memo.clear()
            memo.update(original)


def test_a_warm_get_funcs_cache_is_back_after_the_block():
    matrix = np.random.default_rng(24).normal(size=(30, 6))
    syrk = scipy.linalg.get_blas_funcs("syrk", (matrix,))
    with work_ledger():
        scipy.linalg.get_blas_funcs("syrk", (matrix,))
    assert scipy.linalg.get_blas_funcs("syrk", (matrix,)) is syrk


def test_a_module_imported_during_the_block_does_not_keep_the_wrapper(tmp_path, monkeypatch):
    (tmp_path / "late_ledger_module.py").write_text("from numpy.linalg import cholesky\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    original = np.linalg.cholesky
    try:
        with work_ledger():
            late = importlib.import_module("late_ledger_module")
            assert late.cholesky is not original
        assert late.cholesky is original
    finally:
        sys.modules.pop("late_ledger_module", None)


def test_bookkeeping_on_worker_threads_is_not_taken_from_the_wall_clock():
    matrix = np.random.default_rng(25).normal(size=(5000, 1))
    with work_ledger() as ledger:
        threads = [
            threading.Thread(target=np.linalg.qr, args=(matrix,), kwargs={"mode": "r"})
            for _ in range(8)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

    assert ledger.count("numpy.linalg.qr") == 8
    assert ledger.bookkeeping > 0 and ledger.main_bookkeeping == 0
    assert ledger.errors == []


def test_exclusive_seconds_leave_out_the_listed_operations_inside(monkeypatch):
    import superglm.solvers.rank as rank

    clock = [0.0]
    monkeypatch.setattr(
        work_ledger_module, "time", types.SimpleNamespace(perf_counter=lambda: clock[0])
    )

    def eigh(matrix):
        clock[0] += 2.0

    def decompose_gram(matrix):
        clock[0] += 1.0
        np.linalg.eigh(matrix)
        clock[0] += 4.0

    monkeypatch.setattr(np.linalg, "eigh", eigh)
    monkeypatch.setattr(rank, "decompose_gram", decompose_gram)
    with work_ledger() as ledger:
        rank.decompose_gram(_spd(5, 26))

    assert ledger.find("decompose_gram")[0].seconds == 5.0
    assert ledger.find("numpy.linalg.eigh")[0].seconds == 2.0
    assert ledger.elapsed == 7.0
