# Credibility And Factor-Varying Smooths

`RandomEffect` and `FactorSmooth(..., basis="fs")` are REML-smoothed
partial-pooling terms (known as credibility terms in actuarial work). They fit
when a grouping column has many levels and sparse levels should borrow strength
from the overall population instead of receiving unrestricted fixed effects.

`FactorSmooth(..., basis="sz")` is related but has a different interpretation:
it estimates centered level deviations around a required global curve. Its
wiggle is smoothed, but its polynomial null space is not fully shrunk unless
the term has `select=True`, and its level table is not labelled as
credibility or collapse. The exception is an unpenalised-line `sz` term in count,
claim-cost, or binary fits: small groups without enough claims for a curve keep
the average curve plus a level offset shrunk towards it with weight equivalent to
10 claims ([Centered SZ deviations](#centered-sz-deviations)).

| SuperGLM | mgcv analogue | What varies by level |
|---|---|---|
| `RandomEffect()` | `s(group, bs="re")` | one intercept |
| `FactorSmooth(x, group=..., basis="fs")` | `s(x, group, bs="fs")` | a fully penalized smooth curve |
| `FactorSmooth(x, group=..., basis="sz")` | `s(x, group, bs="sz", id=1)` | a centered deviation curve |

All three use every fitted level rather than dropping a reference level. REML
estimates their penalty strengths. For RE and FS this controls full shrinkage
toward the population prediction; for SZ it controls wiggle around a
sum-to-zero deviation surface, and with `select=True` every level's line as
well, so the deviations can shrink fully.

## Random intercept credibility

Use a random effect when each level needs one relativity.

```python
import numpy as np

from superglm import Numeric, RandomEffect, SuperGLM

model = SuperGLM(
    family="poisson",
    features={
        "LogDensity": Numeric(),
        "VehBrand": RandomEffect(),
    },
    selection_penalty=0.0,
)
model.fit_reml(
    train,
    train["ClaimNb"],
    offset=np.log(train["Exposure"]),
)
```

The explicit `selection_penalty=0.0` documents the fitting contract; it is not
an additional tuning parameter. `fit_reml()` owns the smoothing and
variance-component lambdas and therefore accepts only `None` or `0.0` for
selection. Omitted, `None`, and zero are equivalent here. Sparse term
selection belongs to `fit()` or `fit_path()`, not the REML fit.

The estimated variance component is $\tau^2 = \phi / \lambda$. At level
$j$, SuperGLM reports scalar credibility

$$
Z_j = \frac{I_j}{I_j + \lambda},
$$

where $I_j$ is the fitted working information. Thick levels have $Z_j$
near one and retain more of their own estimate; thin levels have $Z_j$ near
zero and are pulled more strongly toward the population.

```python
brand = model.random_effects(
    "VehBrand",
    exposure=train["Exposure"].to_numpy(),
)

brand.lambda_value
brand.tau_squared
brand.effective_df
brand.table[
    [
        "level",
        "exposure",
        "unpooled_effect",
        "effect",
        "posterior_se",
        "credibility",
    ]
]
```

In $\tau^2 = \phi / \lambda$, $\phi$ is `random_effects(name).phi` — REML's
dispersion when REML estimates $\lambda$, or `result.phi` when you state
$\lambda$ with `LambdaPolicy.fixed()`; see
[Which dispersion a fit publishes](families-and-weights.md#which-dispersion-a-fit-publishes)
for the dispersion split and the hand formula for `posterior_se`. Here
`posterior_se` is the standard error of a group's or region's fitted effect on
the log scale (a group is a level of a `RandomEffect` or `FactorSmooth`), and a
group with no training rows reads the spread between groups, $\sqrt{\tau^2}$.
Because the effect is already shrunk, an interval excluding 1.00 is not a
finding: apply the effect, check it on held-out data, and use `posterior_se` to
judge how sure it is. Compare two groups through
`predict_link(one, reference=other, se_fit=True)`, since overlapping intervals
decide nothing.

When claim amounts vary far more than the fitted distribution allows,
`random_effects()` warns when row noise and credibilities indicate that new
claims should show less than half of a fitted effect (staying silent for large
groups whose effects still hold), while `factor_smooth(..., basis="fs")` checks
only that rows are more than twice as noisy and warns that the spread is too
large. For curves, check whether they hold on held-out claims (on freMTPL2,
curves of age by 22 regions had 60% of the fitted curves found again on the
other half of the policies at a cap of 20,000, and 16% at 100,000). The spread
between groups and their credibilities are likely overstated: check on claims
the fit did not see — near the limit it can speak on sound effects, and with
about ten levels it is no better than chance — then cap the largest amounts,
merge thin groups into larger ones, or drop the term. For claim amounts — not a
loss cost, where short policies inflate `result.phi` — a group whose
`posterior_se` exceeds the spread is better left at the average. Both warnings
stay silent for
`basis="sz"` and for a stated $\lambda$, though typing REML's own $\lambda$
into `LambdaPolicy.fixed()` moves the printed spread and standard errors even
as the effects stay unchanged.

## Fully penalized FS credibility

Use a factor smooth when the deviation itself changes over a continuous
variable. For example, the driver-age curve can differ by region:

```python
import numpy as np

from superglm import FactorSmooth, Spline, SuperGLM

model = SuperGLM(
    family="poisson",
    features={
        # The population curve
        "DrivAge": Spline(kind="ps", k=8),
    },
    interactions=[
        # Fully penalized regional deviations from that curve
        FactorSmooth("DrivAge", group="Region", basis="fs", k=6),
    ],
    selection_penalty=0.0,
)
model.fit_reml(
    train,
    train["ClaimNb"],
    offset=np.log(train["Exposure"]),
)
```

One shared P-spline basis is repeated implicitly for every factor level. The
term has shared `wiggle` and null-space smoothing parameters, but each level
gets its own coefficient block. The null-space penalties make the deviations
fully penalized, matching the role of mgcv's `bs="fs"` basis. Each `null_j`
shrinks one degree of every level's polynomial part: `null_0` its constant,
`null_1` its straight line, `null_2` (with `m=3`) its quadratic, each
orthogonal over the training rows to the lower degrees. A `null_j` smoothing
parameter therefore means the same curve whatever the row order or platform.
The degree is that of the B-spline coefficients as a polynomial in their
index: through `null_3` it is the curve's degree in x, and from `null_4`
(`m >= 5`) the curve stays piecewise cubic. An fs model saved before 0.44.0
keeps the null axes it was fitted on and predicts as before, but its
`null_j` smoothing parameters belong to those axes, not to the degrees, and do
not compare with a fresh fit's.

For level $j$, the scalar summary generalizes ordinary credibility to the
whole coefficient block:

$$
Z_j =
\frac{\operatorname{tr}\left(I - (I_j + P)^{-1}P\right)}{k}.
$$

It is the mean fraction of the level's $k$ coefficient directions retained
after shrinkage. It is a useful compact ranking, not a claim that all parts of
the curve receive identical shrinkage.

```python
regional_age = model.factor_smooth(
    "DrivAge:Region:fs",
    grid=80,
    levels=["R11", "R24"],
)

regional_age.lambdas
regional_age.variance_components
regional_age.table[
    ["level", "fit_weight", "effective_df", "credibility", "sufficient_support"]
]
regional_age.curves[
    ["level", "DrivAge", "effect", "posterior_se", "lower", "upper"]
]
```

Add a global `Spline("DrivAge")` when the scientific question is “what is the
portfolio age curve, and how does each region deviate from it?” A factor
smooth can also be fitted without a global smooth when complete level-specific
curves are the intended model.

The FS null-space smoothing components are REML smoothing/variance
components. They are not sparse selection penalties, and they work with
`fit_reml()` while `selection_penalty` remains zero.

## Centered SZ deviations

Use SZ when the global curve should carry the portfolio-wide shape and the
level curves should be identifiable deviations from it:

```python
import numpy as np

from superglm import FactorSmooth, Spline, SuperGLM

model = SuperGLM(
    family="poisson",
    features={"DrivAge": Spline(kind="ps", k=7, m=2)},
    interactions=[
        FactorSmooth(
            "DrivAge",
            group="Region",
            basis="sz",
            kind="ps",
            k=6,
            m=2,
        )
    ],
    selection_penalty=0.0,
).fit_reml(train, train["ClaimNb"], offset=np.log(train["Exposure"]))

regional_deviation = model.factor_smooth("DrivAge:Region:sz", grid=80)
```

Equivalent marginal coefficients across the levels with a curve sum to zero, so
their deviation curves sum to zero wherever all curved levels have training rows
(beyond its own rows, each level holds its endpoint deviation). There is one shared
`wiggle` lambda. The polynomial null space remains unpenalised: even an extremely
large wiggle
lambda can leave finite linear or low-order polynomial deviations. With
`select=True` (see "Penalizing SZ levels' lines: `select=True`" in the
[interactions guide](../how-to/specify-interactions.md)), a second `null`
lambda penalizes every level's line, and both lambdas at their upper bound
shrink every deviation to zero. For every `sz` term, with or without
`select`, `regional_deviation.collapsed` is `None`, and its table reports
support, information, EDF, and coefficient norms without `credibility` or
`shrinkage` columns.

Without `select=True`, small groups in count, claim-cost, and binary fits do not
receive a curve of their own (see
[Groups with sparse levels](../how-to/specify-interactions.md#groups-with-sparse-levels)).
Each keeps the average group's curve plus its own level offset, shrunk towards the
average with a fixed prior weight equivalent to 10 claims:

- **Credibility scale.** For counts, this acts as a random effect with fixed
  log-scale variance $1/10$ (standard deviation $0.32$), giving credibility near
  $Z = E / (E + 10)$ when $E$ claims are expected at the average curve (10 expected
  claims carry half weight). In other families the weight is 10 times one event's
  mean Fisher information: about 9 for negative binomial ($\theta = 1.5$, 10%
  frequency), 10 positive-response rows for Tweedie, and 10 of the rarer outcome
  for binary responses.
- **Standard errors and coverage.** In `table`, curveless levels show
  `own_curve=False`, their log offset in `effect`, and that level's own standard
  error in `posterior_se` (excluding the average curve's; `predict_link(se_fit=True)`
  includes both). For counts `posterior_se` is at most $0.32$ ($0.24$ with zero
  claims where $7.7$ are predicted); for claim cost it grows with severity spread
  ($1.71$ on 2 claims and $1.80$ on none on a French motor book). Across simulated
  datasets of 30 to 300 groups, nominal 90% intervals cover 93%–99% of true values
  when group log-effects have standard deviation $0.2$, falling to 71%–73% when
  true spread is $0.54$ because the fixed weight shrinks further than the data warrant.
- **Not an estimated smoothing parameter.** The fixed ridge is omitted from
  `factor_smooth().lambdas`, `summary()`, `Splice.lambdas_`, and AIC's smoothing
  degrees of freedom. It appears in raw solver records (`reml_diagnostics()`,
  `SuperLSS.smoothing_parameters_`, `training_telemetry()`) under keys ending in
  `ten_claims`, which warm starts ignore automatically.

The `sz` coefficients use the same coordinates as `fs`: for each level, the
coordinates in which the wiggle penalty is diagonal, then the unpenalized
polynomial coordinates. They are not the B-spline coefficients of the curve,
so compare levels through `model.factor_smooth(...)` rather than through raw
coefficients.

SZ requires the matching global `Spline`. It is not a generic
`SplineCategorical` interaction: `SplineCategorical` is reference-coded and
unpooled, while SZ uses all levels symmetrically with an exact sum-to-zero
constraint.

Do not add `Categorical()` or `RandomEffect()` for the same grouping column as
a `FactorSmooth`. The factor smooth already contains the lower-order group
geometry, so those terms would duplicate it. SuperGLM rejects that
configuration. Random effects for a different grouping column are supported.

## Conditional and population prediction

Prediction is conditional by default and includes fitted random effects and
factor-smooth deviations:

```python
conditional = model.predict(test)
population = model.predict(test, random_effects="population")
```

`random_effects="population"` zeros all `RandomEffect` and `FactorSmooth`
contributions while retaining fixed effects and global smooths. By default, an
unseen factor level also receives this zero-deviation population prediction.
Use `unseen="error"` on either term when an unknown level must fail instead.
Missing group values always fail on `RandomEffect` and `FactorSmooth`, which
also refuse `missing=`; replace blanks on the grouping column with a label such
as `.fillna("unknown")` instead (see
[Rate policies with a blank value](../how-to/rate-blank-values.md)).

Standard errors and intervals treat an unseen level differently from
`random_effects="population"`. In conditional mode, `predict_link(se_fit=True)`
and `mean_interval` predict at the middle level and add the estimated
between-level spread (`tau^2` for a `RandomEffect`, or the curve prior variance
at that covariate for a `FactorSmooth(basis="fs")`; `basis="sz"` has no prior
spread and leaves the error blank). Passing `random_effects="population"`
targets the middle level itself without adding between-level spread. Because
`tau^2` is itself estimated from the observed groups, a nominal 95% interval
for an unseen level covers it in 88%, 92%, and 94% of cases when the training
book has 5, 10, and 30 well-measured levels respectively.

## Robust errors for groups and regions

`sandwich_covariance()` uses observed row scatter while keeping each group's
pull towards the average and each curve's pull towards a straight line; a
group with no training rows still reads the spread between groups. Pass
`cluster=` when rows share something the model omits (a policy, fleet or area).
`sandwich_covariance(cluster=...)` leaves the smoothing as it is; pass
`cluster=` when creating `SuperGLM` to correct the smoothing as well (see
[Fit models when rows are grouped or related](../how-to/fit-related-rows.md)).

```python
robust = model.sandwich_covariance(cluster=train["policy_id"])
tables = model.relativities(covariance=robust, with_se=True)
model.predict_link(test, covariance=robust, se_fit=True)
```

Beside a `RandomEffect` or `FactorSmooth`, each cluster takes its share of each
level's pull by that level's information, so a level whose rows all lie in one
cluster gets the model's own standard error given what the clusters show of the
rest. `robust.message` and `summary(covariance=robust)` report how many levels
of each term lie in one or two clusters (find which ones with
`pandas.crosstab`). A level is counted when most of what the data say about it
comes from one cluster or two uneven ones; two equal halves are not counted, so
silence does not mean that no group is cut in two.

| Goal | Cluster by | What this captures |
|---|---|---|
| Read a group's error | Policy (`policy_id`) | Repeat observations on one unit within a group |
| Compare regions | Group (`group`) | Shared group shocks; each group reads the model's own error |
| Small dataset, few rows per group | Row index | Without `cluster=`, a simulated linear model of 12 equal groups (spread equal to noise) reads 0.82, 0.91, 0.98 of the truth at 1, 4, 20 rows per group; row index gives 1.00 (not for `weight_semantics="frequency"`, where one row stands for many) |

What to distrust:

- **Few or no claims in count or yes-or-no fits (however many rows):** read the model's own error there; in simulated datasets (100 units and ten clusters per group, no events), clustered errors read 0.64 to 0.73 of the truth and 95% intervals hold 80% to 89% of the time (prediction errors over all groups: 0.88 to 0.97). Not a limit in claim amounts.
- **Clusters that cut each group in two, where something the model does not know moves only one of the halves:** keep clusters holding whole groups or many pieces, because *another factor's* error reads 0.72 to 0.84 of the truth in a simulated linear dataset.
- **Unmodelled cluster effects or few clusters:** put the cluster term in the model when a group sits inside one cluster, and treat few clusters with care (in a simulated linear model, a shared slope reads 0.85, 0.92 and 0.97 of the truth at 3, 5 and 10 clusters).
- **Heavy-tailed claim amounts:** cap the largest amounts first, because robust errors do not cure a heavy tail.
- **Models without `RandomEffect` or `FactorSmooth`:** `Categorical`, factor-pair or factor-by-spline levels in one or two clusters — as well as a term's blank-row level (`missing="level"`) and any level of an averaged factor (`missing="average"`), plus the intercept when the base level is affected — read errors that are too small with one warning; factor-by-numeric slopes do the same without a warning.
- **`SuperLSS`:** `model.sandwich_covariance()` works across all parameters jointly by row (including beside a `RandomEffect` or `FactorSmooth`) and by cluster when no `RandomEffect` or `FactorSmooth` is present; clustered errors beside grouped terms remain a `SuperGLM` feature. With fewer than about 40 clusters, cluster-robust errors (especially on scale parameters) read too small.

## Exact, discrete, and structured fitting

These terms use compact group matrices beside the model's other columns. The
structured solver never forms the full matrix for the large term. It
eliminates the term's levels first and then solves the small dense part that
remains:

- **Random effects form a tree.** A lone random effect is a tree of one level.
  Nested random effects, such as vehicle models within makes, form a tree of
  several levels.
- **`basis="fs"` factor smooths** give each level its own small block.
- **`basis="sz"` factor smooths** combine their levels through a balanced
  binary tree, which keeps the level curves summing to zero.

When a model includes both random effects and a factor smooth,
`direct_solve="auto"` checks the factor smooth first and then the random-effect
tree, eliminating the first that passes its size rule and placing the other
terms in the dense part. When a lone factor smooth passes, it holds most of the
model's columns and leaves the smaller dense part; with two or more factor
smooths beside a random effect, only the random-effect tree can be eliminated,
and all the factor smooths join the dense part. Under `direct_solve="auto"`, a
binomial model with a log link (relative risks) is an exception: it does not
eliminate a random effect beside a factor smooth, staying on Gram even though
both solvers respect the upper bound of 1 on predicted means (see
[Structured credibility terms](../how-to/choose-a-fitting-path.md#structured-credibility-terms)).

```python
model = SuperGLM(
    family="poisson",
    features=features,
    interactions=[
        FactorSmooth("DrivAge", group="Region", basis="fs", k=6)
    ],
    discrete=True,
    n_bins=256,
    direct_solve="auto",
    selection_penalty=0.0,
)
model.fit_reml(train, y, offset=offset)
```

`direct_solve="auto"` keeps the Gram solver for small terms and uses the
structured solver above a size crossover. The crossover is reached only when
the structured term spans most of the coefficient columns: a wide random
effect beside an equally wide dense border fits faster on Gram. Crossed
random effects of similar size are the exception when every effect is shrunk,
the family and link do not bound the predicted mean, and nothing else sits
beside them except at most one categorical factor with rows at every level:
when each level has few rows (up to about 100 rows per level for two
400-level effects), the structured solver takes them too. The choice reads
only the model's terms, their sizes, how many rows fall in each level, which
grouping levels sit inside which others, and whether the family and link
bound the predicted mean — plus, for an unpenalised-line `sz` term, which
levels qualify for a curve (fitted values do not depend on the solver).

- **A fit never switches solver.** If the structured solver cannot finish a
  fit, the fit stops with an error that names the cause.
- **`direct_solve="gram"` fits the same model with the dense solver.**
- **`direct_solve="structured"` forces the structured solver.** It is useful
  for reproducible benchmarking. When no `FactorSmooth` level qualifies for a curve,
  there is nothing to eliminate, so the dense solver runs and
  `result.direct_fallback_reason` records why.
- **A thinly observed `sz` level is kept (unbounded `SuperGLM` fits only).** In a
  `SuperGLM` severity fit (normal or gamma), a level with fewer distinct values than
  its smooth's unpenalised part stays in the model (count, claim-cost, and binary
  fits give such a level a level offset instead of a curve). The next two points
  apply to those unbounded fits too.
- **Its standard errors can be missing.** Such a level can leave every
  standard error of the term and of its main effect missing (NaN).
- **The structured solver names the level.** It names such a level in a
  warning. The Gram solver fits the same model without that warning.
- **With `select=True` the term penalizes every level's line.** No level
  keeps an unpenalized direction, and neither solver names a thin level at
  fit. Every coefficient has a standard error when the penalised fit has full
  rank, as a random effect's levels do: the penalty then determines the
  directions the data leave open, such as a thin level's line or the block
  of a level without weight. A level without weight is still predicted at
  the population curve, and the report's `thin_levels` and `predict` name it.

`discrete=True` bins the continuous spline support and reuses cached
sufficient statistics across REML iterations; factor identities and the SZ
constraint remain exact. The large term keeps its compact form, the level
codes and one shared basis, so no matrix with a column per level and basis
function is built.

## Real French motor example

[`examples/fremtpl2_credibility.py`](https://github.com/StrudelDoodleS/superglm/blob/master/examples/fremtpl2_credibility.py)
uses the real
[`freMTPL2freq` OpenML data set](https://www.openml.org/d/41214)
and follows the caps used by
[scikit-learn's insurance-pricing example](https://scikit-learn.org/stable/auto_examples/linear_model/plot_tweedie_regression_insurance_claims.html).
Each row is a French motor third-party-liability policy with claim count,
exposure, driver, vehicle, and geographic attributes.

The claim counts come from the companion severity file,
[`freMTPL2sev`](https://www.openml.org/d/41215), one record per claim, rather
than from the frequency file's `ClaimNb` column. That column is wrong for the
policies numbered up to 24,500: almost none of their claims appear in the
severity file. Recounting every policy from the severity file and dropping the
six policies with more than five claims follows Wüthrich and Merz,
*Statistical Foundations of Actuarial Learning and its Applications*
(Springer, 2023), Section 13.1. It leaves 678,007 policies and 26,383 claims.

Run the deterministic 30,000-policy comparison:

```bash
uv run python examples/fremtpl2_credibility.py \
  --max-rows 30000 \
  --output-dir fremtpl2_credibility_results
```

The common baseline uses smooth driver age, vehicle age, and Bonus-Malus plus
the remaining tariff controls. All challengers use Poisson claim counts with
`log(Exposure)` as an offset. The test split contains 7,500 policies and 289
observed claims.

The table below is a 14 October 2026 snapshot generated with seed `20260724`
against the OpenML and preprocessing versions available on that date. It is
not a CI-pinned data or performance contract. Regenerate it when the upstream
data set, preprocessing, solver, or material dependencies change. Every fit
reached a REML optimum within the script's default limit of 50 iterations.

| Challenger | Credibility addition | Held-out deviance | Change vs baseline | REML iterations |
|---|---|---:|---:|---:|
| baseline | none | 0.444025 | — | 12 |
| brand fixed | unrestricted vehicle-brand factor | 0.443880 | +0.032% | 12 |
| `re` | vehicle-brand random effect | 0.443369 | +0.148% | 16 |
| `fs` | driver-age deviations by region | 0.445542 | -0.342% | 13 |
| `re + fs` | both terms | 0.444744 | -0.162% | 24 |

These are one seeded demonstration, not a universal ranking. They make the
modeling distinction visible:

- unrestricted brand coefficients gain little on this split;
- brand credibility pools those estimates and gives the best holdout score,
  about 4.5 times the gain of the unrestricted factor;
- regional driver-age deviations do not carry over to the holdout here: the
  `fs` challenger is the worst of the five;
- combining plausible terms does not guarantee the best holdout score.

This page ran on the book as published until the correction (its last such
revision is `7d01428c`), and the correction changed which term wins. There, the
unrestricted brand factor lost on the holdout (-0.339%), brand credibility lost
less (-0.131%) and the regional factor smooth scored best (+0.279%). On the
corrected counts the brand factor gains a little (+0.032%), brand credibility
is best (+0.148%) and the factor smooth is worst (-0.342%). One finding holds on
both runs: combining terms does not guarantee the best holdout score. That the
thinnest brands are pulled hardest toward zero is a property of the estimator,
`Z_j = I_j / (I_j + lambda)`, not a finding of either run.

Vehicle-brand credibility ranged from `0.110` to `0.850`, lowest on the
thinnest brands, as `Z_j` implies. Regional factor-smooth credibility
ranged from `0.0020` to `0.127`, reflecting the greater information required
to estimate a complete curve rather than one intercept.

The script writes held-out metrics, the random-effect table, factor-smooth
credibility and curve tables, and `credibility_demo.png`.

## Current scope

- `FactorSmooth` supports `basis="fs"` and `basis="sz"`, currently with
  `kind="ps"`, and requires `fit_reml()`.
- FS/SZ construct the marginal in bounded QR chunks before evaluating the
  final support basis, for every `m` and null-component policy.
- `fit()` and `fit_path()` reject factor smooths.
- Factor-smooth `k` must be at least 5, and the numeric column needs at least
  `k` distinct values on rows of positive weight. A gap (a range of the column
  that no row falls in, such as no policy with an excess between 0 and 500) is
  allowed while the wiggle is penalised and sets the curve across it (at high
  difference orders, `m >= 6`, a gap that leaves the curve undetermined is
  refused and the error names the largest `m` that fits). With the wiggle's
  smoothing parameter fixed at zero via
  `lambda_policy={"wiggle": LambdaPolicy.fixed(0.0)}`, a gap is allowed only up
  to the `k` that the rows alone can determine, which the error names. (Passing
  a zero wiggle smoothing parameter through `SuperLSS.fit(lambdas=...)` over a
  gap is not refused; the curve there can grow very large, with a warning that
  coefficients were dropped.)
- `basis="fs"` refuses a difference order `m` that float64 does not reliably
  represent, where a closed-form lower bound on its penalty's condition number
  reaches 2^47 (none below `k=73`; at `k=100`, `17 <= m <= 75`), unless the
  wiggle's smoothing parameter is fixed at zero. A fit refuses `null_0` fixed
  at zero beside an intercept, which the levels' constants would alias, and warns
  when it is fixed below the REML floor.
- Missing numeric or grouping values are rejected on `RandomEffect` and
  `FactorSmooth` (other terms can opt in with `missing=`; see
  [Rate policies with a blank value](../how-to/rate-blank-values.md)).
- The FS and SZ Gaussian, Poisson, construction, unseen-level, and discrete
  reference cases are pinned against mgcv in the test suite. The FS cases fit
  the same penalties in mgcv 1.9-5 through `paraPen`
  (`tests/oracles/factor_smooth_mgcv_reference.R`), because mgcv's own
  `bs="fs"` penalises whichever basis of the null space its eigensolver
  returns, and a shuffle of the rows can permute, flip or rotate that basis.
  The SZ cases are pinned against mgcv 1.9-5's own `bs="sz"`
  (`tests/oracles/factor_smooth_sz_mgcv_reference.R`).
