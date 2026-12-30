"""Which way each SuperLSS family's spread parameters move the response's spread as they rise.

The editor's reading guides word their advice from ``ParameterSpec.raising`` ("raise CV" where
raising widens, "lower Shape" where it narrows), so each stated direction is checked against
the law itself: with the true law at one row's parameters, the quantile residuals under a
prediction whose parameter is raised (the others held) have an SD below 1 where raising widens
the law, and above 1 where it narrows it.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

import superglm.distributional.families as families
from superglm.editor.display import average_parameter

#: Evenly spaced levels of the true law: its quantiles stand in for a large sample.
_LEVELS = (np.arange(4000) + 0.5) / 4000
#: Two rows per family, its natural parameters in declared order.
_ROWS = {
    "BetaLSS": ([0.3, 5.0], [0.6, 40.0]),
    "GammaLS": ([3.0, 0.5], [1.0, 1.5]),
    "GammaMixtureLSS": ([3.0, 0.3, 4.0, 0.5], [1.0, 0.1, 10.0, 0.8]),
    "GaussianLS": ([0.0, 1.0], [5.0, 3.0]),
    "StudentTLSS": ([0.0, 1.0, 3.0], [5.0, 3.0, 8.0]),
    "GB2LSS": ([3.0, 0.5, 0.5, 0.3], [1.0, 0.8, 1.0, 1.0]),
    "BoxCoxTLSS": ([3.0, 0.2, 0.5, 4.0], [1.0, 0.1, -1.0, 8.0]),
    "GeneralizedGammaLSS": ([3.0, 0.5, 0.5], [1.0, 1.0, 1.0]),
    "GeneralizedParetoLSS": ([1.0, 0.2], [2.0, 0.5]),
    "LogLogisticLSS": ([1.0, 2.0], [5.0, 6.0]),
    "LogNormalLS": ([3.0, 0.5], [1.0, 1.2]),
    "LomaxLSS": ([1.0, 3.0], [2.0, 0.8]),
    "NegativeBinomialLS": ([5.0, 2.0], [0.5, 10.0]),
    "SHASHLSS": ([0.0, 1.0, 0.4, 1.0], [2.0, 0.5, -0.6, 1.8]),
    "TweedieLSS": ([3.0, 1.0, 1.5], [0.5, 2.0, 1.8]),
    "TwoPieceLogNormalLSS": ([3.0, 0.5, 0.2], [1.0, 1.0, -0.3]),
    "TwoPieceNormalLSS": ([0.0, 1.0, 0.2], [2.0, 0.5, -0.3]),
}


def _residual_sd(family, true, predicted) -> float:
    """The SD of the quantile residuals of the true law's quantiles under ``predicted``.

    An atom (a count, Tweedie's zero) is spread over its jump by the randomisation that
    makes the true law's residuals exactly normal, coupled to the true law's level.
    """
    if type(family).__name__ == "NegativeBinomialLS":
        law = [stats.nbinom(theta, theta / (theta + mean)) for mean, theta in (true, predicted)]
        y = law[0].ppf(_LEVELS)
        left, right = ([d.cdf(y - 1) for d in law], [d.cdf(y) for d in law])
    else:
        rows = [
            np.tile(np.asarray(p, dtype=np.float64), (len(_LEVELS), 1)) for p in (true, predicted)
        ]
        y = family.quantile(_LEVELS, rows[0])
        right = [family.cdf(y, row) for row in rows]
        # Tweedie's zero is its only atom; every other response here has no mass.
        left = [np.where(y > 0.0, r, 0.0) for r in right]
    jump = right[0] - left[0]
    share = np.divide(_LEVELS - left[0], jump, out=np.zeros_like(jump), where=jump > 0.0)
    u = left[1] + share * (right[1] - left[1])
    return float(np.std(stats.norm.ppf(np.clip(u, 1e-15, 1.0 - 1e-15))))


@pytest.mark.parametrize("name", sorted(_ROWS))
def test_each_stated_direction_is_the_laws(name):
    """Raising a parameter that widens the law makes a prediction too wide, so the true law's
    residuals under it have an SD below 1, and lowering it one above 1; a parameter that
    narrows the law the other way round. Sol's measurement on #787: LogLogistic, scale 1 and
    shape 2, residual SD 1.72 under a predicted shape of 4. Mutation check: LogLogisticLSS's
    shape stated as ``"widens"`` fails here."""
    family = getattr(families, name)()
    average = average_parameter(family)
    stated = [(j, spec) for j, spec in enumerate(family.parameters) if spec.name != average]
    checked = 0
    for row in _ROWS[name]:
        for j, spec in stated:
            if spec.raising == "neither":
                continue
            raised, lowered = list(row), list(row)
            if spec.support.lower is not None and spec.support.lower >= 0.0:
                raised[j], lowered[j] = row[j] * 1.25, row[j] * 0.8
            else:  # a parameter that may be negative moves by an amount
                raised[j], lowered[j] = row[j] + 0.1, row[j] - 0.1
            at_truth = _residual_sd(family, row, row)
            up, down = _residual_sd(family, row, raised), _residual_sd(family, row, lowered)
            assert abs(at_truth - 1.0) < 0.01, f"{name}.{spec.name} at {row}: {at_truth}"
            if spec.raising == "widens":
                assert up < at_truth < down, f"{name}.{spec.name} at {row}: {up}, {down}"
            else:
                assert down < at_truth < up, f"{name}.{spec.name} at {row}: {up}, {down}"
            checked += 1
    assert checked > 0


def test_tweedie_power_has_no_one_direction():
    """Tweedie's variance is the dispersion times the Mean to the power p, so raising p widens
    the law above a Mean of 1 and narrows it below: it states ``"neither"``."""
    family = families.TweedieLSS()
    assert family.parameters[2].raising == "neither"
    for mean, widens in ((3.0, True), (0.3, False)):
        row = [mean, 1.0, 1.5]
        up = _residual_sd(family, row, [mean, 1.0, 1.7])
        at_truth = _residual_sd(family, row, row)
        assert (up < at_truth) is widens, (mean, up, at_truth)
