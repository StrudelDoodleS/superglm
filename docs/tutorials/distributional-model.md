---
jupytext:
  text_representation:
    extension: .md
    format_name: myst
    format_version: 0.13
    jupytext_version: 1.19.1
kernelspec:
  display_name: Python 3
  language: python
  name: python3
---

# Your first distributional model

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/StrudelDoodleS/superglm/blob/master/docs/tutorials/distributional-model.ipynb)
[Download the notebook](https://raw.githubusercontent.com/StrudelDoodleS/superglm/master/docs/tutorials/distributional-model.ipynb)

```{code-cell} ipython3
:tags: [skip-execution]

%pip install -q superglm
```

```{code-cell} ipython3
:tags: [remove-cell]

import logging
from pathlib import Path

import matplotlib.pyplot as plt

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
candidates = (Path("../_static/superglm.mplstyle"), Path("docs/_static/superglm.mplstyle"))
for candidate in candidates:
    if candidate.exists():
        plt.style.use(str(candidate))
        break
else:
    # No docs tree at all means Colab or a bare download: keep matplotlib's defaults.
    if any(candidate.parent.is_dir() for candidate in candidates):
        raise FileNotFoundError("superglm.mplstyle: run this page from its own directory")
```

`SuperLSS` fits several parameters of a response distribution together. A
Gaussian model, for example, can let both the mean and the standard deviation
vary with the input columns. Each parameter gets its own predictor.

This walkthrough creates sample data, fits two models and compares their
predictions on held-out rows. It needs NumPy, pandas and SuperGLM, with no data
download.

## Create some data

Here the response mean depends on age and region. Its standard deviation also
increases with age. These are simulated continuous measurements, so a Gaussian
response is appropriate.

```{code-cell} ipython3
import numpy as np
import pandas as pd

from superglm import GaussianLS, SuperLSS, cat, s

rng = np.random.default_rng(42)
n = 800
frame = pd.DataFrame(
    {
        "age": rng.uniform(18, 80, n),
        "region": rng.choice(["North", "South"], n),
    }
)
age = frame["age"].to_numpy()
south = (frame["region"] == "South").to_numpy()
mean = 10 + 0.08 * (age - 45) + 0.002 * (age - 45) ** 2 + 1.5 * south
sd = 0.8 + 0.018 * (age - 18)
y = rng.normal(mean, sd)

X_train, X_test = frame.iloc[:600], frame.iloc[600:]
y_train, y_test = y[:600], y[600:]
```

The split happens before fitting. Both models below learn their spline bases
and smoothing parameters from the training rows.

## Declare the predictors

```{code-cell} ipython3
model = SuperLSS(
    GaussianLS(),
    location=[s("age", kind="cr", k=8), cat("region")],
    scale=[s("age", kind="cr", k=6)],
)
```

The family comes first. Each modelled parameter then takes a keyword mapped to
its list of terms:

- `location=[...]` models the Gaussian conditional mean. Age has a smooth
  effect and region has a categorical effect.
- `scale=[...]` models the Gaussian standard deviation. It has its own smooth
  age effect and no region effect.

These declarations are configuration. `model` owns the fit. The age smooths
have separate coefficients because they belong to different predictors.

`kind="cr"` selects a cubic regression spline. `k` sets its basis size;
smoothing determines how much of that flexibility the fit uses. For a
straight line instead of a curve, write the column name alone, `"age"`.
Categories are always explicit with `cat(...)`, including categories stored
as numbers.

Any parameter you leave out, or pass as `[]`, is estimated as one constant for
all rows (an intercept only). Pass at least one parameter; keywords may appear
in any order.

Each parameter also has a helper on the family, such as `family.scale(...)`.
You only need a helper to change the link (`link=`) or drop the intercept
(`intercept=False`): create the family first, then pass
`scale=family.scale(..., link=...)` alongside that same family instance as the
first argument.

## Fit the model

```{code-cell} ipython3
model.fit_reml(X_train, y_train, outer="efs+newton")
print(model.summary())
print(model.diagnose())
```

`fit_reml` estimates the coefficients and smoothing parameters jointly.
`outer="efs+newton"` adds Newton refinement to the smoothing updates. On this
example, the default EFS updates stop after rejecting a proposal; the
refinement reaches a stationary fit with the same convergence tolerances.
`diagnose()` reports the stopping evidence. Use `fit` when you want to hold
smoothing parameters fixed. Both fitting methods update the model and return it.

The summary separates terms by predictor. An age effect in `location` changes
the conditional mean. An age effect in `scale` changes the spread. The Gaussian
scale link is `log(scale - scale_floor)`, so its coefficients act on that
linked quantity.

## Predict the mean, scale and a quantile

```{code-cell} ipython3
parameters = model.predict_parameters(X_test)
predicted_mean = model.predict(X_test)
upper_quantile = model.predict_quantile(X_test, 0.95)

predictions = parameters.assign(
    observed=y_test,
    predicted_mean=predicted_mean,
    q95=upper_quantile,
)
print(predictions.head())
```

For this family, `parameters` has `location` and `scale` columns. They contain
the mean and standard deviation on the response scale. `predict` returns the
same mean as the `location` column. `predict_link` is available when you need
the linear predictors before applying the inverse links.

The 95th percentile describes the upper part of each row's predictive
distribution. It is not a confidence bound on the estimated mean.

## Compare against a constant scale

Keep the same mean terms and estimate one standard deviation for all rows:

```{code-cell} ipython3
constant_scale = SuperLSS(
    GaussianLS(),
    location=[s("age", kind="cr", k=8), cat("region")],
).fit_reml(X_train, y_train, outer="efs+newton")

held_out_loss = pd.Series(
    {
        "varying_scale": model.scores(X_test, y_test, which=("log",))["log"].mean(),
        "constant_scale": constant_scale.scores(X_test, y_test, which=("log",))["log"].mean(),
    },
    name="mean_negative_log_likelihood",
)
print(held_out_loss)
```

A lower mean negative log-likelihood is better on these held-out rows. It
scores the predicted distribution, so spread matters as well as mean. For
your own data, make the split respect time or group boundaries when those
matter.

`scale` is left out, so the fit estimates one standard deviation for all rows.
Constructing and fitting `constant_scale` leaves the first model's fit intact;
each model copies its configuration at construction.

## Choose another response family

Choose the family for the response you have. `GammaLS` models strictly
positive values. `TweedieLSS` admits both zeros and positive values.
`NegativeBinomialLS` models overdispersed counts. Their predictor names differ
because their parameters differ.

For example, a Tweedie model has three parameters (`mean`, `dispersion` and
`power`):

```{code-cell} ipython3
from superglm import TweedieLSS

tweedie_model = SuperLSS(
    TweedieLSS(),
    mean=[s("age", kind="cr", k=8), cat("region")],
    dispersion=[s("age", kind="cr", k=6)],
)
```

This declares the mean and dispersion predictors. The third parameter, `power`,
is left out, so one power value is estimated for all rows. The keywords match
the parameter names used in results and offsets. This code only constructs the
model; fit it to a response for which the Tweedie law is appropriate.

See [family predictor names](../how-to/fit-a-distributional-model.md#family-predictor-names)
for all available families, including what their scale and shape parameters mean.
For fitting options and return values, use the
[SuperLSS API reference](../api/distributional.md). The
[distributional model guide](../how-to/fit-a-distributional-model.md) covers weights,
offsets, interactions and discrete fitting; the
[checking guide](../how-to/check-a-distributional-fit.md) covers calibration and
predictive diagnostics.
