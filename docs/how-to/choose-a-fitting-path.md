# Choosing A Fitting Path

The first decision is whether you are fitting a REML-smoothed additive model or
a fixed-penalty sparse model.

| Situation | Recommended path | Why |
|---|---|---|
| Standard spline pricing model | `fit_reml()` with `selection_penalty=0` | Automatic smoothness selection and clean GAM-style inference |
| Rows sharing a customer or month; overdispersed responses or spatial neighbours | `fit_reml()` with `cluster=` first (see [Fit models when rows are grouped or related](fit-related-rows.md) for when a `RandomEffect` beside it helps and when it does harm); `fit_ncv()` (unbinned, any family) for overdispersed responses or spatial/time neighbours | `cluster=` adjusts smoothing and 95% confidence bands for shared group noise; `fit_ncv()` chooses smoothness by held-out prediction |
| The same Gaussian model refitted again and again as rows arrive | `fit_reml()` once, then `update()` (see [Refit a model each night from the new rows alone](update-with-new-rows.md)) | It reads the new rows only; not for other families |
| Large-`n` spline pricing model | `fit_reml(discrete=True)` | Same modeling story, cheaper outer iterations |
| High-cardinality random effect or factor smooth | `fit_reml()` with `direct_solve="auto"` | A compact solver for large terms, chosen from the model's size |
| Smooth shrinkage inside REML | `fit_reml()` with `select=True` on spline terms | mgcv-style double-penalty shrinkage |
| Sparse screening / compression | `fit()` with `selection_penalty > 0` | Fixed-penalty sparse model rather than REML smoothness selection |
| Regularisation path analysis | `fit_path()` | Warm-started lambda path for fixed-penalty models |

## Selection Penalty Intent

Selection calibration is never implicit:

```python
SuperGLM()                                  # no sparse selection
SuperGLM(selection_penalty="auto")         # calibrate from the fit data
SuperGLM(selection_penalty=0.05)           # fixed selection strength
```

`None` and `0.0` disable sparse selection. The string `"auto"` is the only
automatic-calibration setting. REML accepts only `None` or `0.0`; its outer
optimizer owns spline smoothing, while `select=True` supplies REML-native term
shrinkage.

## Default REML Path

This is the intended path for spline-based GAM-style pricing models.

```python
import numpy as np

model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features=features,
)
model.fit_reml(df, claims, offset=np.log(exposure), max_reml_iter=30)
```

Here `claims` is each policy's claim count and `exposure` is its years on risk
(above 0); `model.predict(df)` gives expected claims in a full year.

Use this when:

- you want automatic smoothness selection
- you care about interpretable smooth terms
- you want statsmodels-style summaries and smooth-term inference

## Smoothing By Held-Out Prediction (`fit_ncv`)

When rows share a customer or a month, name the grouping column in `cluster=`
first — see [Fit models when rows are grouped or related](fit-related-rows.md)
for when a `RandomEffect` beside it under `fit_reml()` helps and when it does
harm — because plain `fit_reml()` and `fit_ncv()` without `cluster=` both treat
rows as independent. On ordinary renewals, use
`RandomEffect` for postcodes and vehicle models, adding a customer effect on claim
amounts and pure premium (restoring the overall level for new customers; see
[RandomEffect](specify-features.md#randomeffect)).

Use `fit_ncv()` when counts are far more variable than the declared law allows,
or where rows share overlapping neighbourhoods or groups (from ~10 claims each)
that cannot use `RandomEffect`. If rows share a customer you cannot name, stay
with `fit_reml()` rather than calling `fit_ncv()` without `groups=`:

```python
model.fit_ncv(df, claims, offset=np.log(exposure), groups=df["policy_id"])
```

`fit_ncv()` supports every built-in family and link of `SuperGLM` without
binning (`discrete=False`), as well as custom families and links that declare
`reml_curvature` and supply the derivatives needed for observed curvature. See
[Choose smoothing by held-out prediction](choose-smoothing-by-holdout.md) for
the comparison with `RandomEffect`, real-data examples, all four hold-out
forms, held-out group tables, diagnostics and limits.

## Large-`n` REML

Turn on `discrete=True` when the model is still a REML pricing model but the
data is large enough that exact REML is too expensive.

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

This is the preferred production path for large spline-heavy frequency models.
`RandomEffect` and `FactorSmooth` retain their exact factor levels on this
path; only the continuous spline support is binned.

A column with more distinct values than `n_bins` is binned. The fit sees each
row at the centre of an equal-width bin between the column's smallest and
largest value when those bins already follow the pieces of the curve between
the spline's knots and no bin holds more than eight times its share of the
rows. It does so too when `n_bins` is below four, or when at least `n_bins`
pieces hold rows, since no `n_bins` bins could then give each piece one.
Otherwise, as with a skewed column or a pile of equal values, the bins follow
the knots and the data instead, within the same `n_bins`: half of them divide
the pieces of the curve that hold rows (one bin each when more pieces than
that hold rows, the rows then getting the rest), the others cut the rows into
groups of equal size (bins a pile of equal values would leave unused go back
to the pieces), and each bin is represented by the average of its rows.
A pile of equal values is then seen at its own value, and every row inside
its own piece of the curve. Without that, the fit would read many rows at one
value, and `predict` would read the curve at values the fit did not check. On
a spline with polynomial ranges, each range and each stretch beside one is
also split between its own values into as many pieces as it needs values, so
these bins give it enough whenever its rows have them. Should they still leave
a range short where the equal-width bins would not, that spline keeps the
equal-width bins, so a ranged fit those carry is never refused.

Rows count by their frequency weight, so a fit with positive integer weights
gets the same bins as the replicated rows it stands for; under prior weights
each row with a positive weight counts once. Rows of zero weight are left out
of a main effect's bins. In a tensor interaction, a spline by a factor or a
factor smooth they still help place the bins, as they did before, so there
integer weights that include zeros do not give the replicated rows' bins. A
column with at most `n_bins` distinct values is used exactly.

An exact fit (`discrete=False`, the default) that will be slow says so
before it starts, with a `SlowFitWarning`. It fires when rows x coefficients
squared reaches 1e11, because every coefficient update forms a weighted
coefficients-by-coefficients product over all rows, and choosing the smoothing
takes dozens of them. A Gaussian fit with the identity link does not warn,
since its weights never change and the product is formed once. Nor does a fit
that uses the structured solver for a random effect or factor smooth, since it
never forms that product.

On the 542,000-row freMTPL2 frequency book, a model with three interaction
pairs (about 480 coefficients) took 48 seconds exactly and 17 seconds with
`discrete=True`; with ten pairs (about 1,540 coefficients) it took 3.6 minutes
and 76 seconds. With one pair (about 190 coefficients) it took 15 seconds and
does not warn.

## When a REML fit counts as converged

A REML fit stops only when the solver can check that it has reached the best
coefficients for the chosen smoothing, to the accuracy the smoothing search
needs. Earlier releases could stop a few steps early and still report the fit
as converged. This trades some speed for results you can rely on.

- **Some numbers move slightly.** The smoothing of a nearly flat smooth, and a
  term's effective degrees of freedom, can differ a little from earlier
  releases. The new values are the ones the check confirms.
- **Some fits take longer.** On a claim-frequency model with 77,000 rows and
  a random effect for 942 vehicle models nested in 87 makes, the check made
  the fit about a quarter slower.
- **A fit that cannot be checked says so.** It is returned, not refused. It
  warns with a `ConvergenceWarning` that names the reason, the summary repeats
  it, and `model.reml_diagnostics()["converged"]` reads `False`.
- **Barely identified coefficients are left out of the check.** A
  `WeakIdentificationWarning` names them.

### Smoothing search with a monotone term

A shape-constrained term chooses its smoothing by the same Newton search as
every other term: the search runs without the constraint, and the
coefficients are then refitted with it at the chosen smoothing (see
[Constrain a smooth](constrain-a-smooth.md)). Releases up to 0.41.0 searched
a shape-constrained `PSpline` on the SCOP engine instead, which is retired; a
model they fitted still reports its own search in `reml_diagnostics()`.

### Refitting on similar data

A refit on similar data, such as a cross-validation fold, a bootstrap sample
or next year's book, can start its smoothing search where an earlier fit
ended. That usually takes fewer iterations.

```python
first = model.fit_reml(train_df, claims_train, offset=np.log(exposure_train))
start = first.reml_diagnostics()["lambdas"]
refit = model.clone_unfitted().fit_reml(df, claims, offset=np.log(exposure), lambda2_init=start)
```

- **The answer is the refit's own.** The search still runs to its own
  convergence test on the new data.
- **Leave out terms the earlier fit switched off.** A term smoothed to its
  limit, for example a spline reduced to a straight line, sits where the
  search cannot tell which way to move. Started there, it stays there even if
  the new data supports a curve. Drop such terms from `start`.
- **A tensor interaction starts from `start` only as a whole.** If `start`
  names some parts of a tensor interaction but not all, the whole interaction
  starts afresh, and the fit warns. A name that matches nothing in the model
  is ignored, also with a warning.
- **`cross_validate(..., fit_mode="fit_reml")` does this for you.** Every
  fold after the first starts from the first converged fold, minus the terms
  it switched off. A tensor interaction with any part switched off starts
  afresh as a whole. Pass `warm_start=False` to start every fold afresh.

### When a coefficient is barely identified

`WeakIdentificationWarning` means some coefficients carry information only at
the noise level of the data. Each belongs to a factor level or column with
little or no weight, few rows, or little information.

- **What it means.** The data pin these coefficients down no better than the
  rounding of the calculation, so their estimates and standard errors carry
  little information.
- **What the fit does.** It keeps them in the model and names them in the
  warning and in `model.diagnostics()`.
- **What it leaves out.** Coefficients at the noise level do not take part in
  choosing the smoothing.
- **What to do.** Drop the column or merge the level, or give its rows more
  data or weight. If those coefficients do not matter to you, you can leave
  them.

The warning also covers two columns that repeat one another apart from tiny
differences, such as a numeric column that equals one level of a factor to
within 1e-8. The fit then either drops the repeat, which is shown with no
standard error, or keeps it with a very large standard error. The data decide
which, whatever size of row chunk the fit adds its sums in, up to the default
of 8,192 rows. A longer chunk is charged for its own length, so it can only
make the fit drop the repeat sooner. The warning names the same coefficients
either way. One limit remains. When the repeat sits right at the threshold between the two, within
about 0.05% of it, or within 1% when a smoothing parameter is estimated or
the family is Poisson, re-sorting the rows can switch the fit from one to the
other. The predictions barely move when that happens: in our tests they
differed by less than 2e-6. Drop one of the two columns and the choice, and
the warning, go away.

The two direct solvers can make that choice differently. `direct_solve="gram"`
works from the rows and keeps a repeat until the two columns differ by only a
few parts in 100 million. `direct_solve="structured"` adds the rows up first,
so it drops a repeat whose columns differ by less than a few parts in a
million (on 8,192 rows or more; fewer rows lower that bar, and a random-effect
level holding many more rows than that raises it). Wherever the gram solver
keeps a repeat the structured solver may drop, the gram solver gives the
warning. The structured solver gives it both for a repeat it keeps close to
its bar and, in `fit_reml()`, for a repeat it drops whose difference still
shows on the rows (leaving those columns without separate standard errors);
`predict` also gives `NonEstimablePredictionWarning` for rows whose prediction
depends on the dropped difference. The two solvers' fitted values on the training rows
agree. Their predictions on new rows where the two columns differ do not
agree, because those rows ask about the difference the data barely measure.
Neither solver warns about an exact copy when fitting.

### When a model has about as many coefficients as observations

`SmoothingIdentificationWarning` means the model has at least as many
coefficients, intercept included, as observations, and estimates at least one
smoothing parameter. Observations are the rows carrying weight, or the sum of
frequency weights, which need not be a whole number.

- **What it means.** The data may not determine the model's smoothing. The
  count is a warning sign, not a proof that the model can pass through every
  training row. The smoothing search can end in several places of almost
  equal fit, depending on where it starts, and their predictions away from
  the training rows can differ widely.
- **What the fit does.** It returns the fit it reached and records the counts
  in `model.diagnostics()["_model"]["smoothing_identification"]`. Every
  family warns the same way, on both the exact and the binned route, and so
  does `fit_ncv`. `SuperLSS.fit_reml` counts the coefficients of every
  distributional parameter, and `model.diagnose()` lists the counts as the
  finding `smoothing.identification`.
- **What to do.** Use fewer or simpler terms, fix the smoothing parameters
  with `LambdaPolicy.fixed`, or fit more rows.

`SmoothingIdentificationWarning` is a kind of `WeakIdentificationWarning`, so a
filter on the latter covers both.

### When a random effect has few rows per level

`fit_reml` emits a `SmoothingIdentificationWarning` when an estimated
`RandomEffect` (`re(...)`) has so few rows per level that its fitted standard
deviation is likely 10% or more too small (unless the coefficient-count warning
above has already fired). The fitted model itself is unchanged.

- **What it means.** For non-Gaussian families, REML replaces the integral over
  each level's effect with a Gaussian curve at the mode (the Laplace
  approximation). That approximation is poor when levels have only a few binary
  observations: across ten simulated datasets with 400 groups of 3 binary
  observations (true standard deviation `1.0`), the average fitted standard
  deviation is `0.83` against `0.99` from integrating each group directly.
  Level effects are then shrunk too far towards the overall mean, and slopes on
  other terms in a binary model are attenuated as well. At 30 observations per
  group the warning stays silent.
- **How far to trust the percentage.** The reported percentage is a
  leading-order estimate: with one logit random effect it is usually within 5
  percentage points of the true shortfall, and it reads low when several random
  effects are thin together. The check covers binary responses (logit, probit
  and cloglog links) and log-link Poisson, negative binomial and Tweedie fits.
  It does not run for Gaussian (where REML is exact), Gamma (below 8% off
  across trials), cauchit or other links, `fit_ncv`, `FactorSmooth` or
  `SuperLSS`.
- **What to do.** Group levels into fewer, larger groups where possible. A
  binned fit (`discrete=True`) needs more rows per level than an unbinned fit;
  refitting with `discrete=False` removes part of the bias (nearly all of it
  for Poisson counts). Where the random-effect standard deviation or a
  binary-model slope is itself the quantity of interest, use software that
  integrates each level directly (such as `lme4`'s `glmer` with `nAGQ > 1`).

The diagnostic record lives in
`model.diagnostics()["_model"]["smoothing_identification"]["random_effects"]`
with each flagged term's `standard_deviation`, `rows_per_level` and
`missing_share`.

## Structured credibility terms

`RandomEffect` and `FactorSmooth` are REML-only terms. With
`direct_solve="auto"`, a model whose random effect or factor smooth is large
enough is fitted with a compact solver, which never builds the full matrix for
that term. A smaller model uses the ordinary Gram solver. The choice depends
only on the model's terms, their sizes, which grouping levels sit inside which
others, and whether the family and link bound the predicted mean. Apart from an
unpenalised-line `FactorSmooth(basis="sz")` in count, claim-cost, or binary fits —
where the observed claims decide which groups keep a curve and thus the term's
size — it never depends on the response, the weights, or how the fit progresses;
fitted values do not depend on which solver runs.

```python
model = SuperGLM(
    family="poisson",
    terms=[
        re("VehBrand"),
        interaction(FactorSmooth("DrivAge", group="Region", basis="fs", k=6)),
    ],
    discrete=True,
    n_bins=256,
    direct_solve="auto",
    selection_penalty=0.0,
)
model.fit_reml(df, claims, offset=np.log(df["Exposure"]))
```

`Region` needs no term of its own: a term on the group is redundant, because
the factor smooth carries each level's intercept.

The compact solver handles one large credibility term beside narrow dense
features, global splines and other random effects; beside a random effect, it
also handles any number of factor smooths. It works with every family
and link, and with both `basis="fs"` and `basis="sz"` factor smooths; the one
exception under `direct_solve="auto"` is eliminating a random effect beside a
factor smooth in a binomial model with a log link, which uses Gram; both
solvers keep predicted means below 1 there, so `direct_solve="structured"` fits it too. See
[Credibility terms](../explanation/credibility-as-smoothing.md) for model
semantics and the French motor example.

- **The reason for Gram is recorded.** When `direct_solve="auto"` uses the
  Gram solver, `model.result.direct_fallback_reason` says why.
- **Small models use Gram.** Below a size set by the number of rows and
  columns, the compact solver does not pay off. To eliminate a random effect
  beside a factor smooth, the model needs at least 128 coefficients, or 200
  where the curves are binned (`discrete=True`), and the random effect needs to
  hold about half of them or more; that share grows with the number of rows when
  the curves are binned or the model holds several hundred coefficients.
- **Shape constraints use Gram.** A model with a monotone or other
  constrained term is fitted with the Gram solver.
- **Two factor smooths without a random effect use Gram.** Only a lone factor
  smooth can be eliminated itself. With a large enough random effect, the
  compact solver eliminates the random effect instead, and any number of
  factor smooths may stand beside it.
- **A fit never switches solver.** If the compact solver cannot finish a fit,
  the fit stops with an error that says what went wrong. This should not
  happen for a model the data can identify.
- **`direct_solve="gram"` fits the same model with the ordinary solver.** Use
  it if the compact solver ever stops with that error.
- **`direct_solve="structured"` forces the compact solver.** It stops with an
  error on a model the compact solver does not handle.

### Nested grouping factors

- **Nesting is found from the data.** If every `region` level appears under a
  single `country` level, `region` is nested in `country`.
- **The compact solver uses it for its main random effect.** It builds its
  hierarchy around the random effect with the most levels, and fits that
  effect together with the effects it is nested in.
- **Other nested pairs are fitted as usual.** A pair that does not include
  the compact solver's main random effect is fitted like any other pair of
  random effects. So is every pair when the Gram solver fits the model.
- **You can declare it.** `RandomEffect(nested_in="country")` on `region`
  states the hierarchy. The fit checks it and stops with an error that names
  any row that breaks it.
- **A declaration fixes the hierarchy.** When `region` is the compact solver's
  main random effect, the declared parent is always part of its hierarchy.
- **A near miss is reported.** One warning names every undeclared pair that
  nests except for at most 1% of the rows (at least one), provided the child's
  levels also place more than half of the rows off the parent's commonest level
  (so an unrelated rare parent level is not named under every child; counts are
  unweighted). Pairs are listed least broken first, with example rows for the
  first three and the rest by name. The fit treats each such pair as crossed;
  fixing those rows makes the pair nested again.

### Factor smooths with `basis="sz"`

For `basis="sz"`, configure the matching global spline explicitly:

```python
model = SuperGLM(
    family="poisson",
    terms=[
        s("DrivAge", kind="ps", k=7, m=2),
        interaction(FactorSmooth("DrivAge", group="Region", basis="sz", kind="ps", k=6, m=2)),
    ],
    direct_solve="auto",
    selection_penalty=0.0,
)
model.fit_reml(df, claims, offset=np.log(exposure))
```

The factor smooth stays in its compact form, the level codes and one shared
basis, so no matrix with a column per level and basis function is built.

## `select=True` Versus `selection_penalty > 0`

These are different tools and should not be documented as interchangeable.

- `select=True` keeps you in the REML story and adds mgcv-style double-penalty
  shrinkage to the spline term.
- `selection_penalty > 0` activates sparse/group penalties and moves you toward
  a sparse additive model workflow.

If your question is "should this smooth shrink toward linear or zero while I
stay in REML?", use `select=True`.

If your question is "which groups should survive a fixed-penalty sparse fit?",
use `selection_penalty > 0`.

## Fixed-Penalty Sparse Models

Use `fit()` when you want a fixed `spline_penalty` and sparse or shrinkage
regularisation.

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

This is a good fit for:

- feature screening
- model compression
- fixed-penalty challenger models
- lambda-path experiments

## Multi-Order Spline Penalties

Spline specs can emit multiple derivative-order penalties on one term, each
with its own REML smoothing parameter.

```python
features = {
    "DrivAge": Spline(kind="cr", k=14, m=(1, 2)),
    "VehAge": Spline(kind="ps", k=10, m=(2, 3)),
}
model = SuperGLM(
    family="poisson",
    selection_penalty=0.0,
    features=features,
)
model.fit_reml(df, claims, offset=np.log(exposure))
```

Current guard rails:

- `select=True + m=(...)` is supported for tuples compatible with the selected
  spline class and produces a null-space penalty plus one component per
  derivative order; per-class order limits still apply
- tensor interactions with a multi-order spline parent are not yet supported
- `kind="cr_cardinal"` currently supports only the default `m=2`
- shared-block multi-penalty terms are accepted by the fixed
  `selection_penalty > 0` path

## Regularisation Path

`fit_path()` is for fixed-penalty models, not the main REML path.

```python
import numpy as np
from superglm import Categorical, GroupLasso, Poisson, Spline, SuperGLM

model = SuperGLM(
    family=Poisson(),
    penalty=GroupLasso(),
    features={
        "DrivAge": Spline(kind="ps", k=14),
        "Area": Categorical(base="most_exposed"),
    },
)
result = model.fit_path(df, claims, offset=np.log(exposure), n_lambda=50, lambda_ratio=1e-3)

result.lambda_seq
result.coef_path
result.deviance_path
result.n_iter_path
```

After `fit_path()` the model is fitted at the last lambda, so `model.predict()`
predicts at that point. To predict at another point, fit with
`selection_penalty=result.lambda_seq[i]` and predict with that model. The
refit matches point `i` to the solver's tolerance, not exactly, because it
starts from scratch instead of from the previous point.

You can also rebuild predictions as `X @ coef_path[i] + intercept_path[i]`.
When a numeric column's values sit far from zero, its term and the intercept
cancel. Each rebuilt prediction is then off by about $2^{-52}$ times the
column's offset times its coefficient:

- **Years, and epoch times in seconds that span months or more,** keep 12
  or more significant digits of the column's effect.
- **A column whose offset is many orders of magnitude larger than its
  spread**, such as a raw ID or a nanosecond timestamp spanning a few
  seconds, loses visible accuracy. Predict with a refitted model instead.

Next:

- [Choose smoothing by held-out prediction](choose-smoothing-by-holdout.md)
- [Recommended workflows](recommended-workflows.md)
- [Feature types](specify-features.md)
- [Monotone splines](constrain-a-smooth.md)
- [REML and solvers](../explanation/solvers-and-internals.md)
