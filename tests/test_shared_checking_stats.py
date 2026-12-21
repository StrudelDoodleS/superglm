"""Unit tests for the shared link-display and check-scoring core modules."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest
from scipy import stats

from superglm.distributional import tail_checks
from superglm.editor import checks as editor_checks
from superglm.editor import display as editor_display
from superglm.inference import checks as inference_checks
from superglm.links import IdentityLink, Link, LogitLink, LogLink

_PLOTTING_DIR = Path(__file__).resolve().parents[1] / "src" / "superglm" / "plotting"


def test_plotting_package_does_not_import_editor():
    """Core plotting modules have no dependency inversion on ``superglm.editor``."""
    offenders: list[str] = []
    for path in sorted(_PLOTTING_DIR.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name == "superglm.editor" or alias.name.startswith("superglm.editor."):
                        offenders.append(f"{path.name}:{node.lineno} ({alias.name})")
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                if module == "superglm.editor" or module.startswith("superglm.editor."):
                    offenders.append(f"{path.name}:{node.lineno} ({module})")
                elif node.level >= 2 and (
                    module == "editor"
                    or module.startswith("editor.")
                    or any(alias.name == "editor" for alias in node.names)
                ):
                    offenders.append(f"{path.name}:{node.lineno} (relative {module or 'editor'})")
    assert offenders == [], f"plotting imports superglm.editor: {offenders}"


def test_link_display_transforms_and_editor_reexports():
    """``_link_display`` classifies links by behaviour and is re-exported by ``editor.display``."""
    from superglm import _link_display

    class _FloorLogLink(Link):
        def __init__(self, floor: float) -> None:
            self.floor = floor

        def link(self, mu):
            return np.log(np.asarray(mu, dtype=np.float64) - self.floor)

        def inverse(self, eta):
            return self.floor + np.exp(np.asarray(eta, dtype=np.float64))

        def deriv(self, mu):
            return 1.0 / (np.asarray(mu, dtype=np.float64) - self.floor)

        def deriv_inverse(self, eta):
            return np.exp(np.asarray(eta, dtype=np.float64))

    assert _link_display.link_name(LogLink()) == "log"
    assert _link_display.link_name(_FloorLogLink(1.0)) == "floored_log"
    assert _link_display.link_name(LogitLink()) == "logit"
    assert _link_display.link_name(IdentityLink()) == "identity"

    class CustomPowerLink(Link):
        def link(self, mu):
            return np.sqrt(mu)

        def inverse(self, eta):
            return np.asarray(eta, dtype=np.float64) ** 2

        def deriv(self, mu):
            return 0.5 / np.sqrt(mu)

        def deriv_inverse(self, eta):
            return 2.0 * np.asarray(eta, dtype=np.float64)

    assert _link_display.link_name(CustomPowerLink()) == "custom_power"
    assert _link_display.transform_for_link(LogLink()) == _link_display.RELATIVITY
    assert _link_display.transform_for_link(LogLink(), reciprocal=True) == (
        _link_display.INVERSE_THETA
    )
    floored = _link_display.transform_for_link(_FloorLogLink(2.0), reciprocal=True)
    assert floored == _link_display.DisplayTransform("relativity", "floored_log")
    assert floored.link == "floored_log"
    logit = _link_display.transform_for_link(LogitLink())
    assert logit == _link_display.DisplayTransform("relativity", "logit")
    assert logit.link == "logit"
    assert _link_display.transform_for_link(IdentityLink()) == _link_display.ADDITIVE

    # Bounded display clips extreme exponents instead of overflowing to inf.
    bounded = _link_display.RELATIVITY.to_bounded_display(np.array([-1000.0, 0.0, 1000.0]))
    assert np.all(np.isfinite(bounded))
    assert bounded[1] == 1.0

    # Backwards-compatible identity re-exports in editor.display.
    assert editor_display.DisplayTransform is _link_display.DisplayTransform
    assert editor_display.transform_for_link is _link_display.transform_for_link
    assert editor_display.link_name is _link_display.link_name
    assert editor_display.RELATIVITY is _link_display.RELATIVITY
    assert editor_display.INVERSE_THETA is _link_display.INVERSE_THETA
    assert editor_display.ADDITIVE is _link_display.ADDITIVE


def test_ae_scores_and_intervals_agree_on_outside_boundary():
    """Gamma-matched A/E intervals exclude 1 if and only if ``ae_scores > z`` on both sides."""
    from superglm.stats import _check_scores

    ratios = np.array([0.0, 0.2, 0.9, 1.0, 1.25, 2.5, 1.5])
    se = np.array([0.5, 0.2, 0.2, 0.25, 0.15, 0.4, 0.0])
    log_zero = np.array([-2.0, -25.0, -8.0, np.nan, -10.0, -5.0, -1.0])
    z = 2.5

    read = _check_scores.ae_read(se)
    assert read.tolist() == [True, True, True, True, True, True, False]

    scores = _check_scores.ae_scores(ratios[read], se[read], log_zero[read])
    lower, upper = _check_scores.ae_interval(ratios, se, log_zero, z)

    assert np.isnan(lower[-1]) and np.isnan(upper[-1])
    outside_by_interval = (lower[read] > 1.0) | (upper[read] < 1.0)
    outside_by_score = scores > z
    assert np.any(lower[read] > 1.0) and np.any(upper[read] < 1.0)
    assert np.array_equal(outside_by_interval, outside_by_score)
    # Non-negative outcomes (finite log_zero) keep lower >= 0.
    non_neg = read & ~np.isnan(log_zero)
    assert np.all(lower[non_neg] >= 0.0)


def test_bin_moments_anscombe_glynn_and_q_table():
    """Moment and Q-statistic scoring matches scipy references and respects row thresholds."""
    from superglm.stats import _check_scores

    rng = np.random.default_rng(123)
    z = rng.standard_normal((2, 60))
    # Shift one bin into a skewed positive distribution so skewness is well away from 0.
    z[0, :20] = np.exp(0.6 * z[0, :20])
    codes = np.repeat(np.arange(3, dtype=np.intp), 20)

    n, mean, sd, skew = _check_scores.bin_moments(z, codes, width=3)
    assert np.array_equal(n, np.array([20.0, 20.0, 20.0]))
    assert mean.shape == (2, 3)
    assert np.allclose(sd[0, 0], np.std(z[0, :20], ddof=1), rtol=1e-12)
    assert np.allclose(skew[0, 0], stats.skew(z[0, :20], bias=True), rtol=1e-12)

    # Anscombe-Glynn matches scipy.stats.kurtosistest and gives NaN below KURTOSIS_MIN_ROWS.
    sample = rng.standard_normal(50)
    k_val = float(stats.kurtosis(sample, fisher=False, bias=True))
    ag = _check_scores.anscombe_glynn(np.array([10.0, 50.0]), np.array([k_val, k_val]))
    assert np.isnan(ag[0])
    assert ag[1] == pytest.approx(float(stats.kurtosistest(sample).statistic), rel=1e-12)

    # Pole guard: kurtosis near 1 on large n yields -inf rather than NaN.
    pole = _check_scores.anscombe_glynn(np.array([100.0]), np.array([1.0]))
    assert pole[0] == -np.inf

    # Q-table appends the overall row when width > 1 and omits it when width == 1.
    multi = _check_scores.q_table(z, codes, width=3)
    single = _check_scores.q_table(z, np.zeros(60, dtype=np.intp), width=1)
    assert multi.shape == (2, 4, 4)
    assert single.shape == (2, 1, 4)
    assert np.allclose(multi[:, -1:, :], single, rtol=1e-13, atol=0.0)


def test_shown_order_statistics_preserves_tails_farthest_and_reexports():
    """Shared Q-Q thinning preserves tails and worst outliers even when outside exceeds budget."""
    from superglm.stats import _check_scores

    n = 120
    z = np.linspace(-3.0, 3.0, n)
    lower = z - 0.5
    upper = z + 0.5
    # Create 40 outside points (well above budget=5) so evenly-spaced thinning skips interior indices.
    z[20:40] = lower[20:40] - 0.8
    z[27] = lower[27] - 5.0  # farthest below, between evenly spaced outside samples
    z[70:90] = upper[70:90] + 0.8
    z[78] = upper[78] + 6.0  # farthest above, between evenly spaced outside samples
    outside = (z < lower) | (z > upper)
    assert int(np.count_nonzero(outside)) == 40

    idx = _check_scores.shown_order_statistics(z, lower, upper, outside, budget=5, ends=3)
    assert np.all(np.diff(idx) > 0)
    assert set(range(3)).issubset(idx)
    assert set(range(n - 3, n)).issubset(idx)
    # Neither 27 nor 78 is picked by evenly_spaced(np.arange(120), 5) or evenly_spaced(outside, 5).
    assert 27 not in _check_scores.evenly_spaced(np.flatnonzero(outside), 5)
    assert 78 not in _check_scores.evenly_spaced(np.flatnonzero(outside), 5)
    assert 27 in idx and 78 in idx

    assert editor_checks._shown is _check_scores.shown_order_statistics
    assert inference_checks._shown is _check_scores.shown_order_statistics
    assert tail_checks._shown is _check_scores.shown_order_statistics
    assert editor_checks.QQ_DISPLAY_POINTS == _check_scores.QQ_DISPLAY_POINTS
    assert inference_checks.QQ_DISPLAY_POINTS == _check_scores.QQ_DISPLAY_POINTS
    assert tail_checks.QQ_DISPLAY_POINTS == _check_scores.QQ_DISPLAY_POINTS
