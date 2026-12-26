# SuperLSS

`SuperLSS` fits several parameters of a response distribution together, one
predictor per parameter. Pass a family first, then each modelled parameter as a
keyword mapped to its list of terms (any omitted parameter is estimated as one
constant across all rows); build terms with {py:func}`~superglm.s`,
{py:func}`~superglm.cat`, {py:func}`~superglm.re`, {py:func}`~superglm.ti`,
{py:func}`~superglm.term`, {py:func}`~superglm.interaction` and
{py:func}`~superglm.offset`. Family helper methods declare the same predictors
and are needed only for custom links or `intercept=False` (see
[Fit](distributional/fit.md)). Start with the
[tutorial](../tutorials/distributional-model.md). The strip below follows a
model through its life. Each page under it opens with the members you reach
for first, and its tables list every member in the group, each with its own
page.

```{eval-rst}
.. autosummary::
   :nosignatures:

   superglm.SuperLSS
```

::::{grid} 2 3 5 5
:gutter: 2

:::{grid-item-card} 1 · Declare
:link: distributional/families
:link-type: doc
The family and the parameters it models.
:::
:::{grid-item-card} 2 · Fit
:link: distributional/fit
:link-type: doc
`fit_reml` estimates smoothing jointly; `fit` holds it fixed.
:::
:::{grid-item-card} 3 · Predict
:link: distributional/predict
:link-type: doc
Means, every parameter, quantiles, simulated draws.
:::
:::{grid-item-card} 4 · Check
:link: distributional/check-the-fit
:link-type: doc
Residuals, binned moments, calibration, scores.
:::
:::{grid-item-card} 5 · Risk and portfolio
:link: distributional/price
:link-type: doc
Risk curves, density fans, the book total.
:::
::::

All the groups, in the order you meet them:

```{toctree}
:maxdepth: 1

distributional/families
distributional/declarations
distributional/fit
distributional/inference
distributional/predict
distributional/check-the-fit
distributional/price
distributional/plot
distributional/certification
distributional/save-and-load
distributional/configuration
```
