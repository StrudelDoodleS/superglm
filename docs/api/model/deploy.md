---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Deploy

```{code-cell} ipython3
:tags: [remove-cell]

import logging
from pathlib import Path

import matplotlib.pyplot as plt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
for candidate in (
    Path("../../_static/superglm.mplstyle"),
    Path("docs/_static/superglm.mplstyle"),
):
    if candidate.exists():
        plt.style.use(str(candidate))
        break
else:
    raise FileNotFoundError("superglm.mplstyle: run this page from its own directory")
```

{py:meth}`~superglm.SuperGLM.export_rating_tables` writes the deployment
rating tables for the fitted model;
{py:meth}`~superglm.SuperGLM.rating_table_payload` builds the
renderer-independent payload behind them, for when you need the tables as
objects rather than files. The [how-to on deploying a fitted
model](../../how-to/deploy-a-fitted-model.md) shows the export end to end. A fitted
{py:class}`~superglm.SuperLSS` has its own, described in the [how-to on its rating
tables](../../how-to/export-distributional-rating-tables.md).
{py:meth}`~superglm.SuperGLM.to_python` writes the model as Python that refits it on the
same rows. Whenever estimated quantities — a family size or power, a held smoothing
parameter or an offset term — are written as fixed inputs, running the script reproduces
the fit with a lower AIC and a `#` comment at the top states how many degrees of freedom
that accounts for.
{py:meth}`~superglm.SuperGLM.to_c` writes a fitted model as a self-contained C99 header with one
function that scores a single row, either via piecewise cubic curves matching
{py:meth}`~superglm.SuperGLM.predict` to floating-point rounding or via whole-number look-up
tables never further than `within` from {py:meth}`~superglm.SuperGLM.predict` on the scale of the
linear predictor; see [Score a fitted model in C](../../how-to/score-a-model-in-c.md). Under a
link with a restricted linear-predictor domain, such as the inverse or square-root link, a row
sitting right on the domain boundary can produce a finite score on one side and `NAN` on the
other.

```{eval-rst}
.. autosummary::
   :toctree: ../generated
   :nosignatures:

   ~superglm.SuperGLM.export_rating_tables
   ~superglm.SuperGLM.rating_table_payload
   ~superglm.SuperGLM.to_python
   ~superglm.SuperGLM.to_c
```

## Example

The same simulated motor book as the rest of this section: 4,000 policies, a
non-linear age effect, four regions and a mild vehicle-power slope, with
exposure carried as a log offset. Export needs the fitting frame back, because
the tables carry the weight behind every band.

```{code-cell} ipython3
import numpy as np
import pandas as pd

from superglm import Categorical, Numeric, Spline, SuperGLM

rng = np.random.default_rng(0)
n = 4000
region = rng.choice(["North", "South", "East", "West"], n, p=[0.35, 0.3, 0.2, 0.15])
age = rng.uniform(18, 80, n)
veh_power = rng.uniform(4, 12, n)
exposure = rng.uniform(0.1, 1.0, n)
region_effect = pd.Series(region).map(
    {"North": 0.0, "South": 0.25, "East": -0.2, "West": 0.4}
).to_numpy()
log_rate = (
    -1.2
    + 1.1 * np.exp(-((age - 24) ** 2) / 90.0)
    + 0.004 * (age - 50) ** 2 / 10.0
    + region_effect
    + 0.09 * (veh_power - 8)
)
claims = rng.poisson(np.exp(log_rate) * exposure)
X = pd.DataFrame({"age": age, "region": region, "veh_power": veh_power})
offset = np.log(exposure)

model = SuperGLM(
    family="poisson",
    features={
        "age": Spline(kind="cr", k=10),
        "region": Categorical(),
        "veh_power": Numeric(),
    },
).fit_reml(X, claims, offset=offset)
model.reml_diagnostics()["converged"]
```

`rating_table_payload` is the objects behind the workbook. Each main effect
becomes a block that knows its own shape: the age smooth is banded into a
continuous grid, region stays categorical, the numeric power term exports as a
single per-unit factor, and the log offset becomes its own multiplier block.
The base relativity is the rest of the rate — what a risk pays before any
factor applies.

```{code-cell} ipython3
payload = model.rating_table_payload(X, claims, offset=offset)
print(
    f"base relativity {payload.base_relativity:.4f}, "
    f"{payload.selected_n_bins} bands chosen for the banded curves"
)
pd.DataFrame(
    [
        {"block": block.name, "kind": block.kind, "rows": len(block.table)}
        for block in payload.main_effects
    ]
)
```

A block's `table` is an ordinary DataFrame, keyed by the rating value with the
relativity and the fitting weight behind it — one per row here, because no
`sample_weight` was passed. This is the table a rater keys on.

```{code-cell} ipython3
region_block = next(
    block for block in payload.main_effects if block.name == "region"
)
region_block.table.round(3)
```

Banding a smooth curve is an approximation, and the payload measures it rather
than asserting it: `discretization_impact` refits at each candidate band count
and reports what the banded model does to the deviance and to individual
predictions. The exported grid changes the deviance by about a hundredth of a
percent and no single prediction by more than two percent.

```{code-cell} ipython3
payload.discretization_impact[
    [
        "feature",
        "n_bins",
        "exported",
        "deviance_change_pct",
        "max_abs_prediction_change_pct",
    ]
].round(3)
```

`bin_strategy="exact"` places bands where the curve moves rather than where the
exposure is. It uses the fewest bands that keep every value's band average
within one standard error of the fitted curve, and never more than 10% from it
(`band_se=1.0`, `band_max_error=0.10`), with `n_bins` as the maximum. When the
maximum is too small, the limit widens by the least factor that fits: the
export warns, and the impact sheet's `band_*` columns and
`discretization_impact(...).band_diagnostics` report it. The limit holds at
the observed values the bands are placed on, for each band's factor exactly as
it is stored. A band holding only the largest value is written as a closed
key, `[x, x]`. A spline-by-categorical interaction on the covariate is banded
with it, on the same bands, so that the limit holds for each level's whole
relativity (the main effect plus that level's own curve) and the interaction's
table and the main effect's table carry the same intervals; it adds curves that
the bands must follow, so a model with such an interaction can need more bands.
With several such interactions on one covariate, a policy in a non-base level
of two of them is predicted at the main effect plus both levels' curves, and that
sum is held to its own limit (from the standard error of the sum) for every
combination of levels that occurs in the training data; a combination that
does not occur there is not certified. A varying slope along the covariate
(`SplineNumeric`) is banded alongside it: the error limit is checked with the
number at the minimum and maximum of its training range, at both ends of
`Numeric(boundary=)` and at its training average — the plain average over
positive-weight rows, weighted only under `weight_semantics="frequency"` — not
at intermediate values.
An interaction [on a stretch of a term](../../how-to/specify-interactions.md#rating-tables)
puts a band edge at each end of the stretch, under every `bin_strategy`.
A model carrying editor edits, or a term with a post-fit shape repair, is
refused, because its standard errors are not the published curve's.

A spline-by-categorical interaction's table keys each level's column by the
level's text, so a categorical with two levels of one text, such as `1` and
`"1"`, is refused under every `bin_strategy`; recode it so that its levels'
texts are distinct. A `FactorSmooth` heads each column with the level value
itself (so a whole number stays a number rather than text), but still refuses
two levels that share the same text, and refuses `bin_strategy="exact"`.

`export_rating_tables` writes the same payload as an Excel workbook: one sheet
of rating tables laid out side by side for a rater to key on, one for the
discretization impact above, and one for the model summary. The format comes
from the file suffix, so the path must name an `.xlsx` file rather than a
directory.

```{code-cell} ipython3
import tempfile
from pathlib import Path

with tempfile.TemporaryDirectory() as folder:
    workbook = Path(folder) / "rating_tables.xlsx"
    model.export_rating_tables(workbook, X, claims, offset=offset)
    with pd.ExcelFile(workbook) as book:
        print(workbook.name, "->", book.sheet_names)
```
