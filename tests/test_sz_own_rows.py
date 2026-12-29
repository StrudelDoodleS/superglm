"""Tests that unpenalised-line ``sz`` curves hold constant beyond each group's positive-weight rows.

Failures here mean predictions, standard errors, reported curves, or plots extrapolate a group's
deviation curve outside the covariate range where that group has training rows.
"""

from __future__ import annotations

import functools
import warnings

import numpy as np
import pandas as pd
import pytest

from superglm import FactorSmooth, GammaLS, SuperGLM, SuperLSS, interaction, s

from ._prediction_reference import dense_covariance, design_by_predict, errors_of

KINDS = ("SuperGLM", "SuperLSS")
NAME = "x:g:sz"


def _book(one: bool = False):
    """Build four full-range groups, a ``"short"`` group in ``[0.2, 0.5]``, and optionally a one-row group at ``0.7``."""
    rng = np.random.default_rng(4)
    code, x = rng.integers(0, 5, 900), rng.uniform(0.0, 1.0, 900)
    x[code == 4] = 0.2 + 0.3 * x[code == 4]
    slope = np.array([0.5, -0.4, 0.2, -0.3, 1.5])
    y = rng.gamma(4.0, np.exp(1.0 + np.sin(4.0 * x) + slope[code] * (x - 0.4)) / 4.0)
    X = pd.DataFrame({"x": x, "g": np.array([*"abcd", "short"], dtype=object)[code]})
    if one:
        X, y = pd.concat([X, pd.DataFrame({"x": [0.7], "g": "one"})], ignore_index=True), [*y, 5.0]
    return X, np.asarray(y)


def _fit(kind="SuperGLM", *, one=False, book=None, sample_weight=None, discrete=False, **curve):
    X, y = _book(one) if book is None else book
    curves = FactorSmooth("x", group="g", **{"basis": "sz", "k": 6, "name": NAME, **curve})
    terms = [s("x", kind="ps", k=8), interaction(curves)]
    if kind == "SuperGLM":
        model = SuperGLM(family="gamma", terms=terms, discrete=discrete)
    else:
        family = GammaLS()
        model = SuperLSS(family, family.mean(*terms), family.scale(), discrete=discrete)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit_reml(X, y, sample_weight=sample_weight)


_shared = functools.cache(_fit)


def _against_average(model, x, level):
    """Return the log prediction ratio of ``level`` to an unseen group at ``x``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        its, average = (
            np.log(np.asarray(model.predict(pd.DataFrame({"x": np.asarray(x), "g": g}))))
            for g in (level, "never seen")
        )
    return its - average


GRID = np.linspace(0.0, 1.0, 51)


@pytest.mark.parametrize("one", [False, True], ids=["", "beside a one-row group"])
@pytest.mark.parametrize("discrete", [False, True], ids=["exact", "binned"])
@pytest.mark.parametrize("kind", KINDS)
def test_beyond_its_own_rows_a_group_keeps_its_last_ratio_to_the_average(kind, discrete, one):
    """Predictions for a group outside its training range would extrapolate its own curve instead of holding its endpoint ratio to the average curve."""
    model, X = _shared(kind, one=one, discrete=discrete), _book(one)[0]
    for level in ("short", *["one"] * one):
        own = X.x[X.g == level]
        ratio = _against_average(model, GRID, level)
        held = _against_average(model, GRID.clip(own.min(), own.max()), level)
        np.testing.assert_allclose(ratio, held, rtol=0, atol=1e-10)
    inside = _against_average(model, np.linspace(0.2, 0.5, 9), "short")
    assert np.ptp(inside) > 0.1


@pytest.mark.parametrize("one", [False, True], ids=["", "beside a one-row group"])
def test_the_errors_and_the_curves_shown_are_those_of_what_is_predicted(one):
    """Reported curves, ``own_range`` flags, or ``predict_link`` standard errors would disagree with clamped predictions."""
    model, X = _shared("SuperGLM", one=one, discrete=False), _book(one)[0]
    curves = model.factor_smooth(NAME, grid=GRID).curves
    covariance = dense_covariance(model)
    for level, shown in curves.groupby("level"):
        own = X.x[X.g == level]
        rows = pd.DataFrame({"x": GRID, "g": level})
        design = design_by_predict(model, rows) - design_by_predict(model, rows.assign(g="none"))
        np.testing.assert_allclose(shown.effect, _against_average(model, GRID, level), atol=1e-9)
        np.testing.assert_allclose(shown.posterior_se, errors_of(design, covariance), rtol=1e-6)
        assert shown.own_range.tolist() == ((GRID >= own.min()) & (GRID <= own.max())).tolist()
    rows = pd.DataFrame({"x": [0.0, 0.35, 0.9, 1.0], "g": "short"})
    typical = pd.DataFrame({"x": [0.4], "g": ["a"]})
    change, error = model.predict_link(rows, reference=typical, se_fit=True)
    design = design_by_predict(model, rows) - design_by_predict(model, typical)
    np.testing.assert_allclose(change, design[:, 1:] @ model.result.beta, atol=1e-9)
    np.testing.assert_allclose(error, errors_of(design, covariance), rtol=1e-6)


@pytest.mark.parametrize("kind", KINDS)
def test_a_row_of_weight_zero_is_not_one_of_the_groups_own(kind):
    """A zero-weight outlier row would erroneously extend a group's active curve range."""
    X, y = _book()
    book = pd.concat([X, pd.DataFrame({"x": [0.95], "g": ["short"]})], ignore_index=True), [*y, 5.0]
    model = _fit(kind, book=book, sample_weight=np.append(np.ones(len(X)), 0.0))
    last = X.x[X.g == "short"].max()
    beyond = _against_average(model, [0.6, 0.95], "short") - _against_average(
        model, [last], "short"
    )
    np.testing.assert_allclose(beyond, 0.0, atol=1e-10)


@pytest.mark.pins_behaviour
@pytest.mark.parametrize("curve", [{"basis": "fs"}, {"select": True}], ids=["fs", "select"])
@pytest.mark.parametrize("kind", KINDS)
def test_penalised_lines_run_on_as_fitted(kind, curve):
    """Pin that ``basis="fs"`` and ``select=True`` continue evaluating their fitted curves beyond each group's own rows without adding ``own_range``."""
    model = _fit(kind, **curve)
    compiled = (
        model if kind == "SuperGLM" else model._require_fitted().compiled_predictors[0].compiled
    )
    specs = compiled._interaction_specs if kind == "SuperGLM" else compiled.interaction_specs
    spec, code = specs[NAME], specs[NAME]._levels.index("short")
    groups = compiled._groups if kind == "SuperGLM" else compiled.groups
    beta = model.result.beta if kind == "SuperGLM" else model._require_fitted().coefficients[1:]
    block = next(group.sl for group in groups if group.name == NAME)
    fitted = spec.marginal_basis(GRID) @ spec._level_blocks(np.asarray(beta[block]))[code]
    np.testing.assert_allclose(_against_average(model, GRID, "short"), fitted, atol=1e-9)
    assert np.ptp(fitted[GRID > 0.5]) > 0.03
    if kind == "SuperGLM":
        assert "own_range" not in model.factor_smooth(NAME).curves


@pytest.mark.parametrize("engine", ["matplotlib", "plotly"])
def test_a_groups_line_is_solid_and_has_its_band_only_where_it_has_rows(engine):
    """Group-curve plots would draw confidence bands outside a group's data range or let extreme bands flatten the curves."""
    model = _shared("SuperGLM", one=True, discrete=False)
    curves = model.factor_smooth(NAME, grid=200).curves
    lines = np.exp(curves.effect)
    short = curves[(curves.level == "short") & curves.own_range.astype(bool)].x
    figure = model.plot(NAME, engine=engine)
    if engine == "matplotlib":
        import matplotlib.pyplot as plt
        from matplotlib.colors import to_hex

        ax = figure.axes[0]
        solid = next(line for line in ax.lines if line.get_label() == "short")
        drawn = solid.get_xdata()[np.isfinite(solid.get_ydata())]
        dashed = [
            line
            for line in ax.lines
            if line.get_linestyle() == "--"
            and to_hex(line.get_color()) == to_hex(solid.get_color())
        ]
        paths = [path for band in ax.collections for path in band.get_paths()]
        bands = [path.vertices[:, 0] for path in paths]
        axis, whole = ax.get_ylim(), dashed[0].get_xdata()
        plt.close(figure)
    else:
        named = [trace for trace in figure.data if trace.legendgroup == "short"]
        solid = next(trace for trace in named if trace.showlegend is not False)
        drawn = np.asarray(solid.x)[np.isfinite(np.asarray(solid.y, dtype=float))]
        whole = next(np.asarray(trace.x) for trace in named if trace.line.dash == "dash")
        filled = [np.asarray(trace.x) for trace in figure.data if trace.fill == "toself"]
        bands = [x for x in filled if x.size]  # The single-row group has no band.
        axis = figure.layout.yaxis.range
    np.testing.assert_allclose((drawn.min(), drawn.max()), (short.min(), short.max()))
    assert whole.min() < 0.01 and whole.max() > 0.99
    assert any(np.allclose((b.min(), b.max()), (short.min(), short.max())) for b in bands)
    spread = np.ptp(lines)
    assert lines.min() - 0.2 * spread < axis[0] <= lines.min()
    assert lines.max() <= axis[1] < lines.max() + 0.2 * spread


def test_the_average_curves_axis_follows_its_line():
    """Wide confidence bands on a main curve beside an unpenalised ``sz`` term would squash the plotted line, or the 3x cap would leak onto unrelated models."""
    import dataclasses

    from superglm.plotting import plot_relativities, plot_term

    beside, (X, y) = _shared("SuperGLM", one=False, discrete=False), _book()
    alone = SuperGLM(family="gamma", terms=[s("x", kind="ps", k=8)]).fit(X, y)
    ends = []
    for model, widened in ((beside, 1.0), (beside, 1000.0), (alone, 1000.0)):
        shown = model.term_inference("x")
        term = dataclasses.replace(shown, ci_upper=shown.ci_upper * widened)
        figures = plot_term(term, model=model), plot_relativities([term], model=model)
        ends.append([f.axes[0].get_ylim()[1] / shown.relativity.max() for f in figures])
    ordinary, wide, whole = np.asarray(ends)
    assert np.all((1.0 < ordinary) & (ordinary < 3.0))
    np.testing.assert_allclose(wide, 3.0)
    assert np.all(whole > 1000.0)
