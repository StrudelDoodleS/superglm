"""Print the statsmodels reference numbers stored in ``tests/test_outside_pins.py``.

Output is grouped into one block per pin, headed by the test's name. patsy builds the curve
columns from a formula and statsmodels' ``GLM`` fits them with no smoothing penalty. Both
packages are run as black boxes without reading their source.

Input rows live in the made-up tables under ``tests/fixtures/outside_pins/``; the other nine
tests with stored numbers take theirs from ``tests/oracles/outside_pins_reference.R``.
Generated with statsmodels 0.15.0 and patsy 1.0.3 (patsy 1.0.2, locked in ``uv.lock`` for the
``bench`` extra, prints the same digits). The last line prints the installed versions.

    uv run --extra bench python tests/oracles/outside_pins_reference.py
"""

from __future__ import annotations

from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
import patsy
import statsmodels.api as sm

BOOKS = Path(__file__).parents[1] / "fixtures" / "outside_pins"


def fitted(formula: str, rows: pd.DataFrame, claims: str):
    """Return fitted coefficients, covariance, training design and a builder for new rows."""
    X = patsy.dmatrix(formula, rows)
    law = sm.families.Poisson()
    model = sm.GLM(rows[claims], X, family=law, offset=np.log(rows["exposure"]))
    fit = model.fit(tol=1e-14, maxiter=100)

    def design(**columns):
        return np.asarray(patsy.build_design_matrices([X.design_info], columns)[0])

    return np.asarray(fit.params), np.asarray(fit.cov_params()), np.asarray(X), design


def show(what: str, values) -> None:
    print(f"  {what:<28} {', '.join(f'{value:.10g}' for value in values)}")


def error(X, V):
    return np.sqrt(np.einsum("ij,jk,ik->i", X, V, X))


season = "cc(month, knots=[3, 6, 9], lower_bound=0, upper_bound=12) - 1"
b, V, X, design = fitted(season, pd.read_csv(BOOKS / "months.csv"), "clear")
months = design(month=np.arange(1.0, 13.0))
print("test_a_closed_season_with_nothing_smoothed_is_patsys")
show("predictor, January to December", months @ b)
show("predictor at 0.5 and 11.75", design(month=np.array([0.5, 11.75])) @ b)
show("error, January to December", error(months - X.mean(axis=0), V))

rows = pd.read_csv(BOOKS / "trends.csv")
rows["since"] = rows["year"] - rows["year"].mean()
wave = "cr(value, knots=[6, 10, 15, 21, 28, 38], lower_bound=2, upper_bound=60)"
b, V, X, design = fitted(f"{wave} + since:{wave} - 1", rows, "claims")
at = 2 + 58 * np.array([0, 40, 80, 120, 160, 199]) / 199
year_on = design(value=at, since=np.ones(6)) - design(value=at, since=np.zeros(6))
print("test_a_trend_along_a_curve_with_nothing_smoothed_is_statsmodels")
show("slope", year_on @ b)
show("error", error(year_on, V))

print(f"statsmodels {version('statsmodels')}, patsy {version('patsy')}")
