"""Regression tests for the second search when ``fit_reml`` stops in a higher basin."""

from __future__ import annotations

import warnings
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

import superglm as sg
from superglm._debug import set_debug_level
from superglm.model import fit_ops, reml_execute
from superglm.model.reml_debug import list_reml_debug_run_ids, load_reml_debug_run
from superglm.model.state_ops import coef_covariance


def _book(n: int = 150):
    """Return data with a fast wave in ``x`` under equal-scale noise and a line in ``z``."""
    r = np.random.default_rng(0)
    x, z = r.uniform(size=(2, n))
    wave = 0.6 * np.sin(8 * np.pi * x)
    return pd.DataFrame({"x": x, "z": z}), wave, wave + z + r.normal(0, 0.8, n)


def _fit(frame, y, family="gaussian", *, link=None, discrete=False, z=None, numbers=(), **kwargs):
    """Fit splines for ``frame``; ``numbers`` enter as numerics and ``z`` adds a rule on ``z``."""
    features = {name: sg.Spline(kind="cr", k=12) for name in frame}
    features |= {name: sg.Numeric() for name in numbers}
    if z is not None:
        features["z"] = sg.Spline(kind="cr", k=12, constraint=z)
    model = sg.SuperGLM(family=family, link=link, features=features, discrete=discrete)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit_reml(frame, y, **kwargs)


@pytest.mark.parametrize("discrete", [False, True])
def test_a_default_fit_ends_as_low_as_a_fit_from_another_start(discrete):
    """Match a heavily smoothed start whose optimum sits 2.7 units below the first search."""
    frame, _, y = _book()
    default = _fit(frame, y, discrete=discrete)
    other = _fit(frame, y, discrete=discrete, lambda2_init={"x": 1e4, "z": 1e4})
    seen = default.reml_diagnostics()
    assert seen["converged"] and seen["objective"] <= other.reml_diagnostics()["objective"] + 0.01
    np.testing.assert_allclose(default.predict(frame), other.predict(frame), atol=5e-3)
    assert seen["second_search"] and seen["second_search_kept"]


def test_with_a_shape_rule_the_fits_under_the_rule_are_compared(monkeypatch):
    """Keep the first fit: the second is 1.4 lower unconstrained but 2.3 higher under the rule."""
    r = np.random.default_rng(32)
    x, z = r.uniform(size=(2, 150))
    wave = np.sin(8 * np.pi * x)
    frame = pd.DataFrame({"x": x, "z": z + 0.25 * wave})
    y = 0.6 * wave + frame["z"] + r.normal(0, 0.8, 150)
    assert _fit(frame, y).reml_diagnostics()["second_search_kept"]
    other, _, response = _book()
    lower = _fit(other, response, z=sg.Constraint.fit.increasing).reml_diagnostics()
    assert lower["second_search_kept"]
    model = _fit(frame, y, z=sg.Constraint.fit.convex)
    seen = model.reml_diagnostics()
    assert seen["second_search"] and not seen["second_search_kept"]
    monkeypatch.setattr(reml_execute, "_SECOND_SEARCH_MAX_COEFFICIENTS", 0)
    never = _fit(frame, y, z=sg.Constraint.fit.convex)
    np.testing.assert_array_equal(model.predict(frame), never.predict(frame))


def test_with_a_shape_rule_an_answer_that_did_not_settle_is_not_kept():
    """Keep the settled first fit when three inner rounds leave the ruled second fit unsettled."""
    r = np.random.default_rng(3)
    x, z = r.uniform(size=(2, 150))
    y = r.poisson(np.exp(0.3 + 0.42 * np.sin(8 * np.pi * x) + 0.5 * z)).astype(float)
    frame, rule = pd.DataFrame({"x": x, "z": z}), sg.Constraint.fit.convex
    few = _fit(frame, y, "poisson", z=rule, max_pirls_iter=3, pirls_tol=1e-10)
    assert few.reml_diagnostics()["converged"] and few.reml_diagnostics()["second_search"]
    assert _fit(frame, y, "poisson", z=rule).reml_diagnostics()["second_search_kept"]


@pytest.mark.parametrize(("span", "longest"), [(3600, 15), (12 * 86400, 60)])
def test_where_the_clock_starts_does_not_change_the_answer(span, longest):
    """Match 0 and 1970 fits for start/end times over an hour (<=15 s) and 12 days (<=60 s)."""
    r = np.random.default_rng(9)
    x = r.uniform(size=150)
    start = np.round(r.uniform(0, span, 150))
    lasted = np.round(r.uniform(1, longest, 150))
    wave = 0.6 * np.sin(8 * np.pi * x)
    y = wave + start / span + lasted / (2 * longest) + r.normal(0, 0.8, 150)
    frames = [
        pd.DataFrame({"x": x, "start": start + clock, "end": start + lasted + clock})
        for clock in (0, 1_700_000_000)
    ]
    fits = [_fit(frame, y, numbers=("start", "end")) for frame in frames]
    assert all(fit.reml_diagnostics()["second_search_kept"] for fit in fits)
    ours, theirs = (fit.predict(frame) for fit, frame in zip(fits, frames, strict=True))
    np.testing.assert_allclose(ours, theirs, atol=1e-5)


def _traced(monkeypatch, path, *asked, **kwargs):
    """Fit with debug tracing enabled and return diagnostics plus the second-search trace event."""
    monkeypatch.setenv("SUPERGLM_DEBUG_DIR", str(path))
    set_debug_level(2)
    try:
        seen = _fit(*asked, **kwargs).reml_diagnostics()
    finally:
        set_debug_level(0)
    (run,) = list_reml_debug_run_ids(path)
    events = load_reml_debug_run(path, run).events
    (second,) = [e["payload"] for e in events if e["purpose"] == "reml_second_search"]
    return seen, second


def test_the_diagnostics_are_those_of_the_search_kept(monkeypatch, tmp_path):
    """Publish the kept search's diagnostics and record the second search in the trace.

    The first search stops on its Newton step and the second on its score; the debug trace holds
    the first search's iterations and one ``reml_second_search`` event for the second.
    """
    r = np.random.default_rng(47)
    x, z = r.uniform(size=(2, 150))
    y = r.poisson(np.exp(0.3 + 0.42 * np.sin(8 * np.pi * x) + 0.5 * z)).astype(float)
    seen, second = _traced(monkeypatch, tmp_path, pd.DataFrame({"x": x, "z": z}), y, "poisson")
    assert seen["second_search_kept"] and seen["termination_reason"] != "newton_step_tolerance"
    assert "reml_newton_step_stop" not in seen["profile"]
    assert second["kept"] and second["updates"] == seen["n_reml_iter"]
    assert second["lambdas"] == pytest.approx(seen["lambdas"])


def test_the_diagnostics_keep_the_first_searchs_presolve():
    """Keep the first search's pre-solve profile entries when eight smooths trigger a pre-solve."""
    r = np.random.default_rng(47)
    x, z = r.uniform(size=(2, 150))
    y = r.poisson(np.exp(0.3 + 0.42 * np.sin(8 * np.pi * x) + 0.5 * z)).astype(float)
    frame = pd.DataFrame({"x": x, "z": z, **{f"a{i}": r.uniform(size=150) for i in range(6)}})
    seen = _fit(frame, y, "poisson").reml_diagnostics()
    assert seen["second_search_kept"] and seen["n_presolve_iter"] > 0
    assert seen["profile"]["presolve_reml_n_outer_iter"] == seen["n_presolve_iter"]


def test_a_second_search_that_ends_without_a_criterion_can_be_traced(monkeypatch, tmp_path):
    """Trace a binned log-link second search that reaches probability one with no criterion."""
    r = np.random.default_rng(10)
    x, z = r.uniform(size=(2, 150))
    y = (r.uniform(size=150) < 0.45 + 0.2 * np.sin(8 * np.pi * x) + 0.3 * (z - 0.5)).astype(float)
    asked = pd.DataFrame({"x": x, "z": z}), y, "binomial"
    seen, second = _traced(monkeypatch, tmp_path, *asked, link="log", discrete=True)
    assert seen["converged"] and second["objective"] is None and not second["kept"]


def _criterion(curvature, target, penalties, blocks, strengths):
    """Evaluate the working-model criterion directly via dense determinants and linear solve."""
    penalty = np.zeros_like(curvature)
    for part, (start, stop), strength in zip(penalties, blocks, strengths, strict=True):
        penalty[start:stop, start:stop] += strength * part
    fit = target @ np.linalg.solve(curvature + penalty, target)
    own = np.linalg.slogdet(penalty[1:8, 1:8])[1]
    return 0.5 * (np.linalg.slogdet(curvature + penalty)[1] - own - fit)


def test_the_working_criterion_is_the_one_from_determinants_in_full():
    """Check line criterion changes across shared and lone blocks, including a 1e7 round trip."""
    from superglm.reml.second_start import _WorkingModel

    r = np.random.default_rng(4)
    rows = r.normal(size=(60, 9))
    curvature, target = rows.T @ rows, rows.T @ r.normal(size=60)
    roots = [r.normal(size=(4, 2)), r.normal(size=(4, 3)), r.normal(size=(3, 3))]
    blocks = [(1, 5), (1, 5), (5, 8)]
    lifted = [np.eye(9)[:, start:stop] @ root for root, (start, stop) in zip(roots, blocks)]
    data = curvature, np.column_stack([target, *lifted]), roots, blocks
    asked = curvature, target, [root @ root.T for root in roots], blocks
    model = _WorkingModel(*data, np.array([3.0, 0.2, 5.0]))
    for j, place in ((0, 40.0), (2, 5e7), (1, 1e-3), (2, 0.5)):
        there = model.moved(j, place)
        change = model.line(j).change(np.array([place]))[0]
        full = _criterion(*asked, there.strengths) - _criterion(*asked, model.strengths)
        assert change == pytest.approx(full, abs=1e-6)
        model = there


def test_two_nearly_equal_columns_do_not_hide_the_lower_basin(monkeypatch):
    """Check seven-week start/end columns give the same second start as start and duration."""
    from superglm.reml.second_start import another_start

    r = np.random.default_rng(9)
    x, z = r.uniform(size=(2, 150))
    lasted, start = np.round(r.uniform(1, 15, 150)), np.round(z * 49 * 86400)
    y = 0.6 * np.sin(8 * np.pi * x) + z + lasted / 30 + r.normal(0, 0.8, 150)
    asked = []
    monkeypatch.setattr(reml_execute, "another_start", lambda *args: asked.append(args))
    frame = pd.DataFrame({"x": x, "start": start, "lasted": lasted})
    _fit(frame, y, numbers=("start", "lasted"))
    ((end, *rest),) = asked
    turn = np.eye(len(end.coefficients))
    turn[-2, -1] = 1.0  # Last column becomes start plus duration.
    turned = replace(
        end,
        curvatures=[turn.T @ curvature @ turn for curvature in end.curvatures],
        coefficients=np.linalg.solve(turn, end.coefficients),
    )
    expected = another_start(end, *rest)
    assert expected is not None
    assert another_start(turned, *rest) == pytest.approx(expected, rel=1e-2)


def test_only_the_curve_that_a_calmer_target_also_moves_gets_a_new_strength():
    """Move only blocks that ``target`` and the calmer target push the same way, in either order.

    Checks a two-block model where the second block's lower place disappears or reverses under
    the calmer target, plus the ``calmer() -> None`` (both move) and all-flat (``None``) cases.
    """
    from superglm.reml.second_start import agreed_basin, lower_basin

    curvature, unit = np.diag([100.0, 1.0, 100.0, 1.0]), [np.eye(2)] * 2
    blocks, bounds = [(0, 2), (2, 4)], [(1e-5, 1e5)] * 2
    quieter = np.sqrt([1.0, 1.0, 3.0, 3.0])
    for pull, second in ((4.1, 0.146), (4.5, 0.3), (3.5, 1e5)):
        target, strengths = np.array([0.0, 3.5, 0.0, pull]), np.array([1e5, second])
        alone = lower_basin(curvature, target, unit, blocks, strengths, [bounds[0], None], 0.5)
        for turn in (slice(None), slice(None, None, -1)):
            asked = unit, blocks[turn], strengths[turn], bounds, 0.5
            found, drop = agreed_basin(curvature, target, lambda: target / quieter, *asked)
            np.testing.assert_allclose(found[turn], alone[0], rtol=1e-3)
            assert found[turn][1] == second and drop == pytest.approx(alone[1], abs=1e-3)
    both = agreed_basin(curvature, target, lambda: None, *asked)[0]
    assert np.all(both < 1.0)
    assert agreed_basin(curvature, target, lambda: 0.1 * target, *asked) is None


def test_asking_again_over_fewer_curves_comes_to_an_end(monkeypatch):
    """Two correlated curves: the one held fixed still bends beside the one that moves.

    Counting it as moved asked the same question for ever, and the fit never returned.
    """
    from superglm.reml import second_start

    asked, lowest = [], second_start._lowest

    def counted(*args):
        asked.append(args)
        assert len(asked) <= 6, "the check does not end"
        return lowest(*args)

    monkeypatch.setattr(second_start, "_lowest", counted)
    ends = []
    for seed in (37, 127, 489):
        r = np.random.default_rng(seed)
        rows = r.normal(size=(6, 4)) * np.tile([10.0, 1.0], 2)
        curvature = rows.T @ rows / 4
        mode = r.normal(size=4) * np.tile([0.3, 3.0], 2)
        noise = np.repeat(r.choice([1.0, 1.5, 2.5], 2), 2)
        strengths, blocks = 10 ** r.uniform(-1, 4, 2), [(0, 2), (2, 4)]
        calm, limits = curvature @ (mode / np.sqrt(noise)), [(1e-5, 1e5)] * 2
        given = [np.eye(2)] * 2, blocks, strengths, limits, 0.5
        ends.append(second_start.agreed_basin(curvature, curvature @ mode, lambda: calm, *given))
        asked.clear()
    assert any(end is not None for end in ends)


def test_the_way_down_to_a_basins_bottom_counts_towards_the_drop():
    """Falls of 0.18 to the bottom and 0.43 beyond it pass a margin of 0.5 together, not apart."""
    from superglm.reml.second_start import agreed_basin, lower_basin

    curvature, target = np.diag([100.0, 1.0]), np.array([0.0, 3.25])
    asked = [np.eye(2)], [(0, 2)], [200.0], [(1e-5, 1e5)], 0.5
    assert lower_basin(curvature, target, *asked) is None
    (strength,), drop = agreed_basin(curvature, target, lambda: None, *asked)

    def criterion(strength):
        free = np.diag(curvature) + strength
        return 0.5 * np.sum(np.log(free / strength) - target**2 / free)

    assert drop == pytest.approx(criterion(200.0) - criterion(strength), abs=1e-6)
    assert strength < 1.0 and drop > 0.6


def test_a_lower_basin_is_found_from_the_other_one_only():
    """Find the lower basin with one strong rough direction beside three weak smooth ones."""
    from superglm.reml.second_start import lower_basin

    target = np.array([1.0, 0.1, 0.1, 0.1, 9.0, 1.5, 1.5, 1.5])
    penalties = [np.diag([1.0, 1.0, 1.0, 100.0]), np.eye(3)]
    asked = np.eye(8), target, penalties, [(1, 5), (5, 8)]
    bounds = [(1e-6, 1e10), None]
    strengths, lower_by = lower_basin(*asked, [1e6, 2.0], bounds, 0.02)
    # The smooth basin bottoms out at the grid's upper end, 1e4 times the largest curvature.
    full = [_criterion(*asked, at) for at in ([1e4, 2.0], strengths)]
    assert strengths[0] < 0.1 and strengths[1] == 2.0
    assert lower_by == pytest.approx(full[0] - full[1], abs=1e-6)
    assert lower_by > 1.0
    assert lower_basin(*asked, strengths, bounds, 0.02) is None


def _values(model):
    """Return all published fit values except timings and the two second-search flags."""
    seen = model.reml_diagnostics()
    profile = seen.pop("profile")
    entries = {k: v for k, v in {**seen, **profile}.items() if "second_search" not in k}
    entries = {k: v for k, v in entries.items() if not k.endswith("_s")}
    covariance = np.asarray(coef_covariance(model)[0])
    fitted = model.result.beta, model.result.intercept, model._fit_mu, covariance
    return fitted, repr(
        (entries, model.result.phi, model.result.effective_df, vars(model._distribution))
    )


@pytest.mark.parametrize("event", ["lost", "raises", "raises late"])
@pytest.mark.parametrize("family, discrete", [("nb2", False), ("tweedie", True)])
def test_a_second_search_that_is_not_kept_leaves_the_fit_as_it_was(
    monkeypatch, family, discrete, event
):
    """Compare a forced losing or failing second search against the same fit never checked."""
    frame, wave, _ = _book()
    y = np.random.default_rng(1).negative_binomial(2, 2 / (2 + np.exp(0.5 + wave))).astype(float)
    law = {"nb2": sg.NegativeBinomial(theta="auto"), "tweedie": sg.Tweedie(p=1.5)}[family]
    with monkeypatch.context() as never:
        never.setattr(reml_execute, "_SECOND_SEARCH_MAX_COEFFICIENTS", 0)
        fitted, rest = _values(_fit(frame, y, law, discrete=discrete))
    start = {"x": np.nan, "z": np.nan} if event == "raises" else {"x": 1e3, "z": 1e-2}
    monkeypatch.setattr(reml_execute, "another_start", lambda *_: start)
    monkeypatch.setattr(reml_execute, "_SECOND_SEARCH_GAIN", np.inf if event == "lost" else -np.inf)
    search, runs = fit_ops.model_optimize_direct_reml, []

    def late(*asked, **kwargs):
        found = search(*asked, **kwargs)
        runs.append(found)
        if len(runs) == 2:
            raise FloatingPointError
        return found

    if event == "raises late":
        monkeypatch.setattr(fit_ops, "model_optimize_direct_reml", late)
    model = _fit(frame, y, law, discrete=discrete)
    seen = model.reml_diagnostics()
    assert seen["second_search"] and not seen["second_search_kept"]
    again, others = _values(model)
    for ours, theirs in zip(again, fitted, strict=True):
        np.testing.assert_array_equal(ours, theirs)
    assert others == rest


def test_a_search_is_asked_only_where_the_library_chose_its_start(monkeypatch):
    """Check that only fits without a mapping warm start invoke ``another_start``."""
    frame, _, y = _book()
    asked = []
    monkeypatch.setattr(reml_execute, "another_start", lambda *_: asked.append(1))
    _fit(frame, y, lambda2_init={"x": 1.0, "z": 1.0})
    assert not asked
    # A scalar ``lambda2_init`` does not warm-start the search, so the check still runs.
    _fit(frame, y, lambda2_init=1.0)
    assert asked == [1]
    seen = _fit(frame, y).reml_diagnostics()
    assert asked == [1, 1] and not seen["second_search"] and not seen["second_search_kept"]
