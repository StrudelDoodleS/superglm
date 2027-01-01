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

# Risk and portfolio views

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

{py:meth}`~superglm.SuperLSS.risk_curves` sweeps one covariate and returns
predicted response quantiles with posterior bands drawn from one shared draw
set, so the curves are coherent with one another;
{py:meth}`~superglm.SuperLSS.density_fan` is the same sweep but returns the
whole conditional density at each point, the picture that shows a shape
change; it supports continuous families only, and families with atoms refuse.
{py:meth}`~superglm.SuperLSS.parameter_spread` shows how far the fitted
parameters spread across rows and, among rows whose predicted means are close, how far the
tail probability does. {py:meth}`~superglm.SuperLSS.portfolio` simulates the
total over a book of rows, optionally by segment, carrying the dependence the
shared coefficient draws induce.
{py:meth}`~superglm.SuperLSS.rating_table_payload` and
{py:meth}`~superglm.SuperLSS.export_rating_tables` write one rating-table set per
qualifying parameter (multiplicative factors, odds ratios or additive amounts, according
to the parameter's link), as Python objects or as an Excel workbook; see
[the distributional rating-table guide](../../how-to/export-distributional-rating-tables.md).
{py:meth}`~superglm.SuperLSS.to_python` writes the model as Python that refits it on the same
rows. {py:meth}`~superglm.SuperLSS.to_c` writes a self-contained C99 header with one function
per parameter for single-row scoring in nanoseconds; see
[the example below](#each-parameter-in-c) and
[Score a fitted model in C](../../how-to/score-a-model-in-c.md).

```{eval-rst}
.. autosummary::
   :toctree: ../generated
   :nosignatures:

   ~superglm.SuperLSS.risk_curves
   ~superglm.SuperLSS.density_fan
   ~superglm.SuperLSS.parameter_spread
   ~superglm.SuperLSS.portfolio
   ~superglm.SuperLSS.rating_table_payload
   ~superglm.SuperLSS.export_rating_tables
   ~superglm.SuperLSS.to_python
   ~superglm.SuperLSS.to_c
```

## Example

The same simulated severity book as the [inference page](inference.md): 3,000
claim amounts whose log-normal location peaks near age 30 and shifts by
region, and whose scale widens with age.

```{code-cell} ipython3
import numpy as np
import pandas as pd

from superglm import LogNormalLS, SuperLSS, cat, s

rng = np.random.default_rng(1)
n = 3000
book = pd.DataFrame(
    {
        "age": rng.uniform(18, 80, n),
        "region": rng.choice(["North", "South", "East", "West"], n),
    }
)
age = book["age"].to_numpy()
by_region = book["region"].map(
    {"North": 0.0, "South": 0.25, "East": -0.15, "West": 0.1}
).to_numpy()
location = 7.0 + 0.9 * np.exp(-(((age - 30) / 14) ** 2)) + by_region
scale = 0.35 + 0.006 * (age - 18)
amount = np.exp(rng.normal(location, scale))

model = SuperLSS(
    LogNormalLS(parametrisation="location"),
    location=[s("age", kind="cr", k=8), cat("region")],
    scale=[s("age", kind="cr", k=6)],
).fit_reml(book, amount, outer="efs+newton")
model.smoothing_certified_
```

A reference policy fixes every column but the one being swept. `risk_curves`
then predicts that policy across the age range and reports the median, the 90th
and the 99th percentile of the claim it would bring, each with its posterior
band.

```{code-cell} ipython3
import matplotlib.pyplot as plt

reference = pd.Series({"age": 45.0, "region": "North"})
curves = model.risk_curves(reference, "age")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
for i, level in enumerate(curves.quantiles):
    line, = ax.plot(curves.x, curves.values[i], label=f"q{level:g}")
    ax.fill_between(
        curves.x, curves.lower[i], curves.upper[i], alpha=0.25, color=line.get_color()
    )
ax.set_xlabel("age")
ax.set_ylabel("claim amount")
ax.legend(loc="upper right", frameon=False)
fig.tight_layout()
```

All three curves peak near age 30 and then separate. Between age 30 and age 75
the median falls to 41% of its age-30 value; the 99th percentile keeps 68% of
its and turns back up past age 55. The location is shrinking and the scale is
widening at the same time, so the older policy is cheaper on average and
relatively more exposed in the tail. A mean-only model predicts the first move
and misses the second.

`density_fan` is the same sweep as the whole conditional density rather than
three of its quantiles, with those quantiles drawn over it.

```{code-cell} ipython3
fan = model.density_fan(reference, "age")

fig, ax = plt.subplots(figsize=(6.4, 3.6))
mesh = ax.pcolormesh(fan.x, fan.y_grid, fan.density.T, cmap="Blues", shading="auto")
for i, level in enumerate(fan.quantile_levels):
    ax.plot(fan.x, fan.quantiles[i], linewidth=1.2, label=f"q{level:g}")
ax.set_ylim(0, 1.15 * float(np.max(fan.quantiles)))
ax.legend(loc="upper right", frameon=False)
ax.set_xlabel("age")
ax.set_ylabel("claim amount")
fig.colorbar(mesh, ax=ax, label="density")
fig.tight_layout()
```

As age rises the mass sinks towards small claims and packs more tightly
there, while the q0.99 line stops falling and lifts again: the law is not
sliding down, it is growing more right-skewed. That is a shape change, and it
is what the quantile curves above can only imply.

`parameter_spread` bins the book by predicted mean and asks how far the tail
probability moves inside a bin, reporting its 5th and 95th percentiles per bin
and their ratio.

```{code-cell} ipython3
spread = model.parameter_spread(book, threshold=5000.0)
priced = spread.identically_predicted
widest = priced.loc[priced["ratio"].idxmax()]
pd.Series(
    {
        "bins": float(len(priced)),
        "median ratio across bins": priced["ratio"].median(),
        "widest ratio": widest["ratio"],
        "lowest mean in that bin": widest["mean_lo"],
        "highest mean in that bin": widest["mean_hi"],
        "5th percentile of P(Y > 5000)": widest["p_lo"],
        "95th percentile of P(Y > 5000)": widest["p_hi"],
    }
).round(5)
```

In the typical bin the chance of a claim above 5,000 varies by a factor of
2.8 between the 5th and the 95th percentile row; in the widest bin it varies
by a factor of 34, from 0.00075 to 0.0252 at those two percentiles, while a
mean-only model predicts every row in that bin between 1,605 and 1,680. A bin
groups rows whose predicted means are that close; to a mean-only model they are
one risk, and they are not one risk.

`portfolio` simulates every row on its own predictive law and sums the draws,
so the quantiles are of the book total.

```{code-cell} ipython3
total = model.portfolio(book, quantiles=(0.05, 0.5, 0.95))
pd.Series(
    {
        "observed": amount.sum(),
        "mean": total.total_mean,
        "sd": total.total_sd,
        "5%": total.total_quantiles[0.05],
        "50%": total.total_quantiles[0.5],
        "95%": total.total_quantiles[0.95],
    }
).round(0)
```

The expected total is 5.82 million
against an observed 5.83 million, and the 5% to 95% interval spans 4.6% of the
mean: the aggregate is far tighter than any single policy because the row
draws average out, while the coefficient draws they share keep it from being
tighter still.

### Each parameter in C

`to_c()` writes the fitted model as one self-contained C99 header. Each parameter gets its own C
function, taking only the columns that parameter uses. Here `amount_location` takes `age` and
`region`, while `amount_scale` takes `age` alone.

```{code-cell} ipython3
header = model.to_c(name="amount")
print("\n".join(line for line in header.splitlines() if line.startswith(" *   amount_")))
print("\n".join(line for line in header.splitlines() if "double amount_location(" in line))
print("\n".join(line for line in header.splitlines() if "double amount_scale(" in line))
```

Each function returns one column of `predict_parameters()` for a single row, to floating-point
rounding. Save the string to a `.h` file and `#include` it from C or C++; pass `region` using the
`enum` constants defined in the header. Because this model is parametrised by log-scale location
and scale, its mean depends on both parameters, so the header comment states that no single
function returns `predict()`. Pass `within=` for whole-number look-up tables instead of piecewise
cubics.
