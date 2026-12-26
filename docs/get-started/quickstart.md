# Quick Start

This page covers scalar-response `SuperGLM` models. To model several parameters
of a response distribution, follow
[Your first distributional model](../tutorials/distributional-model.md) with `SuperLSS`.

## Recommended Start: Explicit Features + REML

For pricing models with spline terms, the default starting point is an explicit
feature spec plus `fit_reml()` with `selection_penalty=0`.

```python
import numpy as np
from superglm import Categorical, Numeric, Spline, SuperGLM

features = {
    "DrivAge": Spline(kind="ps", k=14, knot_strategy="quantile_rows"),
    "VehAge": Spline(kind="cr", k=10, knot_strategy="quantile_rows"),
    "BonusMalus": Spline(kind="cr", k=12, knot_strategy="quantile_tempered"),
    "Area": Categorical(base="most_exposed"),
    "LogDensity": Numeric(),
}

model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features=features,
)
model.fit_reml(df, claims, offset=np.log(exposure), max_reml_iter=30)

predictions = model.predict(df)
print(model.summary())
```

Here `df` is a pandas DataFrame with one row per policy and columns `DrivAge`,
`VehAge`, `BonusMalus`, `Area` and `LogDensity`, `claims` is each policy's claim
count, and `exposure` is its years on risk (above 0); `model.predict(df)` gives
expected claims in a full year (pass `offset=np.log(exposure)` for each policy's
own time).

The same model can be declared as one list of terms, the form that `SuperLSS`
predictors take. Main effects keep the order you list them in.

```python
import numpy as np
from superglm import SuperGLM, cat, s

terms = [
    s("DrivAge", kind="ps", k=14, knot_strategy="quantile_rows"),
    s("VehAge", kind="cr", k=10, knot_strategy="quantile_rows"),
    s("BonusMalus", kind="cr", k=12, knot_strategy="quantile_tempered"),
    cat("Area", base="most_exposed"),
    "LogDensity",
]

model = SuperGLM(family="poisson", selection_penalty=0.0, terms=terms)
model.fit_reml(df, claims, offset=np.log(exposure), max_reml_iter=30)
```

[Declaring terms](../how-to/specify-features.md#declaring-terms) shows both
forms side by side, with interactions.

## Large-`n` REML

If the dataset is large, keep the same workflow but turn on discrete REML:

```python
model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    discrete=True,
    n_bins=256,
    features=features,
)
model.fit_reml(df, claims, offset=np.log(exposure), max_reml_iter=30)
```

## Legacy Auto-Detection

Auto-detection remains available for compatibility, but explicit feature
specs are the canonical API. Passing the legacy `splines` keyword emits a
`FutureWarning`; calls continue to run during the 0.15 compatibility window,
including with `n_knots`, `degree`, and `categorical_base`. Warning-as-error
environments should migrate named smooths to
`features={"column": Spline(kind="ps")}` before upgrading.

```python
import numpy as np
from superglm import Spline, SuperGLM

model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features={
        "DrivAge": Spline(n_knots=10),
        "VehAge": Spline(n_knots=10),
        "BonusMalus": Spline(n_knots=10),
    },
)
model.fit_reml(df, claims, offset=np.log(exposure))
```

## Eager Polars Input

The same named-frame API accepts eager Polars frames. Install Polars separately
and collect a `LazyFrame` before passing it to SuperGLM.

```python
import polars as pl

from superglm import Spline, SuperGLM

X = pl.DataFrame({"age": [20.0, 30.0, 40.0], "region": ["N", "S", "N"]})
y = [0.0, 1.0, 2.0]

model = SuperGLM(
    family="poisson",
    features={"age": Spline()},
).fit(X, y)
predictions = model.predict(X)
```

Input storage remains Polars through fitting and prediction. Public tabular
results such as inference tables, diagnostics, plot data, and rating-table
payloads remain pandas DataFrames.

## Sparse Screening Or Fixed-Penalty Fitting

If your goal is sparse screening or compression rather than GAM-style REML
inference, use `fit()` with `selection_penalty > 0` instead:

```python
model = SuperGLM(
    family="poisson",
    penalty="group_elastic_net",
    selection_penalty=0.01,
    spline_penalty=0.1,
    features=features,
)
model.fit(df, claims, offset=np.log(exposure))
```

## Weights And Offsets

For the Poisson frequency examples on this page, `claims` holds whole claim
counts and `offset=np.log(exposure)` scales each policy's expected count by its
years on risk. You can instead fit claims per year (`claims / exposure`) with
`sample_weight=exposure` when your column already holds a rate: both give the
same Poisson model, though checks that need whole counts work only with the
offset form. Never pass both together, or exposure counts twice.

```python
import numpy as np

# Claim counts: offset absorbs exposure; predict(df) returns expected claims per year
model.fit(df, claims, offset=np.log(exposure))

# Claims per year (claims / exposure): use when your column already holds a rate
model.fit(df, claims / exposure, sample_weight=exposure)
```

`sample_weight` does not enter the linear predictor or automatically multiply
the mean. Weight semantics are family-specific. In particular, Tweedie uses
finite, strictly positive EDM prior weights with
`Var(Y_i | x_i) = phi * mu_i**p / w_i`, not replication counts, and a Tweedie
cost model is not equivalent under an offset. The `exposure=` fit alias has
been removed.

Next steps:

- [Recommended workflows](../how-to/recommended-workflows.md)
- [Choosing a fitting path](../how-to/choose-a-fitting-path.md)
- [Validation and model comparison](../how-to/compare-models-on-holdout.md)
