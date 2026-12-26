# Migration: declare predictors through the family

`SuperLSS` takes the family as its first positional argument, followed by
parameter declarations — either by keyword (`SuperLSS(GaussianLS(), location=[...])`)
or through family helpers — with any omitted parameter estimated as an intercept
only. Terms include their input-column names. This replaces the removed
`family=` and `predictors=` keyword constructor.

## Replace predictor templates with family helpers

Before:

```python
from superglm import GaussianLS, Numeric, Predictor, Spline, SuperLSS

family = GaussianLS()
model = SuperLSS(
    family=family,
    predictors=(
        Predictor("location", {"age": Spline(kind="cr", k=8), "value": Numeric()}),
        Predictor("scale", {}),
    ),
)
```

After:

```python
from superglm import GaussianLS, SuperLSS, s

family = GaussianLS()
model = SuperLSS(
    family,
    family.location(s("age", kind="cr", k=8), "value"),
    family.scale(),
)
```

An empty helper replaces the empty feature mapping for an intercept-only
predictor. A bare column name replaces `Numeric()`. Use `cat("region")` for a
categorical effect, `re("broker")` for a random effect, or
`term("column", existing_spec)` for another feature specification.

The old constructor keywords raise `TypeError`. Lower-level `Predictor`
templates remain available for inspecting model configuration and for
numerical interfaces; the public constructor takes family-bound declarations.

## Pass a feature dict to a helper

A helper also takes a `{column: spec}` dict, so the mapping from a `Predictor`
template, or a `features` dict written for `SuperGLM`, carries over as it is:

```python
from superglm import GaussianLS, Numeric, Spline, SuperLSS

family = GaussianLS()
model = SuperLSS(
    family,
    family.location({"age": Spline(kind="cr", k=8), "value": Numeric()}),
    family.scale(),
)
```

The dict adds `term(column, spec)` for each entry, in the dict's order, and it
can sit beside other terms. With `features = {"age": Spline(k=8), "value": Numeric()}`,
`family.location(features, s("vehicle_age", k=8), ti("age", "vehicle_age"))`
adds a smooth and a tensor to the two terms the dict declares.
`SuperGLM` takes the list form too, as `SuperGLM(terms=[...])`; see
[Declaring terms](../../how-to/specify-features.md#declaring-terms).

## Unpack a sequence when building declarations programmatically

```python
family = GaussianLS()
declarations = (
    family.location("age"),
    family.scale(),
)
model = SuperLSS(family, *declarations)
```

Passing `declarations` without `*` supplies one tuple where a predictor is
expected. Declare each parameter at most once (omitted parameters default to an
intercept only). The family determines result
order, so reordering the declarations does not reassign their meanings.

## Move predictor controls onto the helper

```python
family = GaussianLS()
model = SuperLSS(
    family,
    family.location("age", intercept=False, link="identity"),
    family.scale(),
)
```

Each helper accepts `intercept`, `link` and `offset`. Offsets belong to the
predictor declaration, for example `family.location("age", offset="baseline")`.
Lists of column names or numeric vectors add multiple offsets with coefficient
one. The public `fit` and `fit_reml` methods no longer take `offsets`.
For interactions, declare the
parent terms in the same predictor and include `ti("left", "right")` for a
two-spline tensor, or `interaction(existing_spec)` for another supported
interaction. `ti` supplies the interaction only; the parent smooths must be
declared separately.

## Keep parameter names in results and offsets

Tweedie's construction helpers are `mu`, `phi` and `p`. Their names in
prediction tables, prediction replacements, penalty keys and saved models
remain `mean`, `dispersion` and `power`. Declare a known mean addition with
`family.mu(..., offset=values)`. New-row replacements for array declarations
use `offsets={"mean": values}` at prediction. A mixed declaration resolves its
columns from the new frame and replaces only the sum of array sources; a
column-only declaration refuses a redundant replacement mapping. See
[predictor offsets](../../how-to/specify-distributional-offsets.md).

Models saved with joblib keep loading with `joblib.load`. The constructor
migration does not change their parameter ordering.

For a complete runnable example, follow
[Your first distributional model](../../tutorials/distributional-model.md).
