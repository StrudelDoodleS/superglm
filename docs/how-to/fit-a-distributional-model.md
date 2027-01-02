# Distributional models

`SuperLSS` fits several linked predictors jointly. `GaussianLS` has one predictor
for conditional location and another for conditional standard deviation. Use it
when a continuous response is reasonably Gaussian after any documented
transformation but its spread changes with the covariates. The
distributional surface also includes `GammaLS`, with predictors for conditional
mean and coefficient of variation, for strictly positive responses. `TweedieLSS`
adds a three-predictor model for nonnegative responses with a zero atom.
`NegativeBinomialLS` jointly models the mean and NB2 size of count data.

Do not use `GaussianLS` for raw claim counts. Use `NegativeBinomialLS` when both
the count mean and overdispersion vary; use a Poisson or scalar
negative-binomial `SuperGLM` when a second predictor is not needed.

Start with [Your first distributional model](../tutorials/distributional-model.md)
for a runnable example with sample data. This page explains the families and
modelling options. Method signatures are in the
[SuperLSS API reference](../api/distributional.md).

For strictly positive proportions summing to one, see
[Fit a Dirichlet distributional model](fit-a-dirichlet-distributional-model.md).
It explains component predictors, labeled composition predictions and joint
log scoring, with the operations supported for vector responses. For a response
taking one of three or more named classes, see
[Model three or more classes](model-more-than-two-classes.md).

## First Gaussian model

Pass a family, then each modelled parameter as a keyword mapped to a list of
terms. Keywords may appear in any order; results always use the family's
canonical order.

```python
from superglm import GaussianLS, SuperLSS, s

model = SuperLSS(
    GaussianLS(scale_floor=0.05),
    location=[s("DrivAge", kind="cr", k=10), s("VehAge", kind="cr", k=8)],
    scale=[s("DrivAge", kind="cr", k=8, select=True)],
)

model.fit_reml(train_df, y_train, method="efs")
parameters = model.predict_parameters(holdout_df)
```

`parameters` is a pandas DataFrame with columns `location` and `scale`.
`predict_link()` returns the corresponding linear predictors. For Gaussian LS,
`predict()` returns conditional location, not scale and not a transformed-response
mean.

### Migrating existing construction

The former `SuperLSS(family=family, predictors=...)` constructor is removed.
Pass the family positionally, followed by each modelled parameter as a keyword
with its terms — or by declarations bound to that same family instance. The
[migration guide](../development/migrations/family-bound-predictors.md) shows
the before and after forms, including term conversion, predictor controls and
programmatic construction with `*declarations`.

## Declaring terms and parameters

Any parameter left out, or given `[]`, is estimated as one constant for the
whole book (an intercept only). At least one parameter must be given. The model
copies the declarations and family configuration at construction.

Use `s("age")` for a spline, `cat("region")` for categories, `re("district")` for
a random effect, a bare column name (`"age"`) for a straight line, and
`offset("log_exposure")` for a link-scale offset. A bare column name never
infers categories from the data. A single term needs no list. A `{column: spec}`
dict — such as a `features` dict written for `SuperGLM` — can stand among the
terms and adds one term per entry, in the dict's order:
`location=[{"age": Spline(k=10), "vehicle_age": Spline(k=8)}, ti("age", "vehicle_age")]`.

Family helpers declare the same model positionally:
`SuperLSS(family, family.location(s("age")), family.scale())`, using the same
`family` instance throughout. A helper is needed only to change the link
(`link=`) or drop the intercept (`intercept=False`), and its result can also be
passed under the parameter's keyword:
`location=family.location(s("age"), link="log")`,
`scale=family.scale(cat("region"), intercept=False)`.
See [Declaring terms](specify-features.md#declaring-terms).

```python
from superglm import GaussianLS, Numeric, SuperLSS, cat, re, s, term, ti

model = SuperLSS(
    GaussianLS(),
    location=[
        s("age", kind="cr", k=10),
        s("vehicle_age", kind="cr", k=8),
        ti("age", "vehicle_age"),
        cat("region"),
        re("district"),
        term("density", Numeric()),
    ],
)
```

`ti(left, right)` adds an interaction-only tensor using two spline parents
declared in that predictor. It does not add the parent main effects. Both
parents must be splines; categorical and higher-order tensors are unsupported
by this shorthand. Its optional `n_knots=(left, right)` and `decompose=` controls
retain the existing tensor semantics. For any supported interaction between two
declared terms, assign each term once and pass both to
`interaction(a, b, name=...)`, or pass a stretch such as `age.below(30)` to keep
the interaction on part of a term (see
[An interaction on part of a term](specify-interactions.md#an-interaction-on-part-of-a-term)).
Pairing a spline (or ordered term) with a `Numeric` term fits a slope that
varies smoothly along the curve in any parameter. `SuperLSS.plot` does not draw
it yet; call `predict_link(rows, reference=other, se_fit=True)` with `rows` and
`other` differing only by one step of the number to read each parameter's
link-scale slope and its standard error at any value.
For an explicit interaction specification, use `interaction(spec, name=...)`
and declare its parents in the same predictor.

Closed splines (`s("month", period=12)` or `term("month", OrderedCategorical(order=...,
basis=Spline(period=12)))`) work in every parameter — for example month in the mean and hour in
the scale. One column can take different periods in different parameters (such as `period=24` for
time of day in the mean and `period=168` for hour of the week in the scale). Because
`SuperLSS.summary()` has no basis column, the period is not displayed in its summary table; see
[Months, weekdays and hours](specify-features.md#months-weekdays-and-hours).

Custom families need no helper methods. Bind each canonical parameter explicitly
with `bind_predictor(family, "parameter_name", *terms, intercept=True, link=None)`;
the [family development guide](../development/internals/distributional-family-development.md) includes
a complete custom-family example.

Custom families and links must keep executable settings in independently copyable
instance state. Class-declared parameter metadata is copied onto the family
snapshot when needed. Shared metadata that cannot be isolated raises `TypeError`.
Snapshots do not isolate arbitrary mutable globals or state captured by closures.

## Family predictor names

Use the result column names as keywords in `SuperLSS`, as well as in offsets
and penalty keys; omit any parameter to estimate it as an intercept only. Use
the helper names when setting `link=` or `intercept=False` (calling a helper
with no terms declares an intercept-only predictor).

| Family | Helpers | Keywords and result columns | Parameter meanings |
| --- | --- | --- | --- |
| `GaussianLS` | `location`, `scale` | `location`, `scale` | Response mean and standard deviation |
| `GammaLS` | `mean`, `scale` | `mean`, `scale` | Response mean and coefficient of variation |
| `BetaLSS` | `mean`, `precision`, `zero_odds`, `one_odds` | `mean`, `precision`, `zero_odds`, `one_odds` | Shares in `(0, 1)`: interior `mean` and `precision`, plus odds of exact 0 (`zeros=True`) or 1 (`ones=True`) against `(0, 1)` |
| `GammaMixtureLSS` | `mean`, `high_share`, `mean_ratio`, `scale` | `mean`, `high_share`, `mean_ratio`, `scale` | Overall response mean, chance of the larger group, ratio of group means and within-group CV (`low_scale` and `high_scale` replace `scale` with `shared_scale=False`) |
| `StudentTLSS` | `mean`, `scale`, `df` | `mean`, `scale`, `df` | Response mean, scale (not the standard deviation) and degrees of freedom (smaller gives heavier tails, large approaches normal) |
| `BoxCoxTLSS` | `location`, `scale`, `power`, `df` | `location`, `scale`, `power`, `df` | Median (unless part of the law is cut off at 0), relative spread, Box-Cox power (`1` symmetric, `0` log-scale symmetric, below `1` right-skewed) and degrees of freedom (absent with `heavy_tails=False`) |
| `NegativeBinomialLS` | `mean`, `theta` | `mean`, `theta` | Response mean and NB2 size |
| `TweedieLSS` | `mu`, `phi`, `p` | `mean`, `dispersion`, `power` | Response mean, dispersion and variance power |
| `GeneralizedParetoLSS` | `scale`, `shape` | `scale`, `shape` | Excess scale and tail shape xi |
| `LomaxLSS` | `scale`, `shape` | `scale`, `shape` | Monetary scale and positive tail exponent |
| `LogLogisticLSS` | `scale`, `shape` | `scale`, `shape` | Median and positive tail exponent |
| `LogNormalLS` | `mean`, `scale` | `mean`, `scale` | Response mean and standard deviation of the log response |
| `GeneralizedGammaLSS` | `mean`, `scale`, `shape` | `mean`, `scale`, `shape` | Response mean, Prentice's sigma and Q |
| `GB2LSS` | `mean`, `scale`, `shape`, `tail` | `mean`, `scale`, `shape`, `tail` | Response mean, Prentice's sigma and Q, and tail P (0 is generalised gamma; larger gives heavier power tails) |
| `SHASHLSS` | `location`, `scale`, `skew`, `tail` | `location`, `scale`, `skew`, `tail` | Median (not the mean), spread at the median, skew in `(-1, 1)` (`0` symmetric) and tail weight (`1` normal, above `1` heavier, below `1` lighter) |
| `TwoPieceNormalLSS` | `location`, `scale`, `skew` | `location`, `scale`, `skew` | Two-piece location, scale and epsilon asymmetry |
| `TwoPieceLogNormalLSS` | `mean`, `scale`, `skew` | `mean`, `scale`, `skew` | Response mean, log-response scale and epsilon asymmetry |
| `PoissonLS` | `mean` | `mean` | Response mean |
| `ZIP()`, `ZINB()`, `ZIT()` | helpers of `PoissonLS`, `NegativeBinomialLS` or `TweedieLSS`, plus `extra_zero` | columns of that base law, plus `extra_zero` | Overall `E[Y]` by default (`parametrisation="base"` for the base mean) and extra-zero probability |
| `ZIP(tied=True)`, `ZINB(tied=True)`, `ZIT(tied=True)` | helpers of `PoissonLS`, `NegativeBinomialLS` or `TweedieLSS` | columns of that base law, plus `zero_level`, `zero_slope` | Overall `E[Y]` by default (`parametrisation="base"` for the base mean), log-odds of an extra zero at mean 1, and their fall per unit of `log(mean)` |
| `Hurdle(base)` | helpers of `base`, plus `zero` | columns of `base`, then `zero` | Overall `E[Y]` on amounts with a mean (base count mean on counts) and probability of zero |

`LogNormalLS`, `GeneralizedGammaLSS`, `GB2LSS` and `TwoPieceLogNormalLSS` also accept
`parametrisation="location"`. In that form, replace the first `mean` helper
and result column with `location`. Their location belongs to the log-response
law. It equals the mean log response for `LogNormalLS`; the other three families
do not generally have that equality. The response supplied to fitting remains
on its original positive scale in either form.

The names follow each family's chosen parameters. Scale does not always mean
standard deviation. Gamma's `scale` is CV, and its GLM dispersion is CV squared.
The two-piece families' `skew` controls piece widths and is not the standardized
third moment. See the family sections below for links, bounds and weight laws.

The [family API reference](../api/distributional/families.md) documents
the constructor options and each helper. Mean and location are distinct
parameters where a family offers both forms; choosing a form changes what the
first additive predictor describes.

## What the editor calls each parameter

The model editor opens every SuperLSS family except `DirichletLSS` and
`MultinomialLSS`, and labels each parameter with the name its family declares. Four families have labels
of their own:

| Parameter | Families | Editor label | What it is |
| --- | --- | --- | --- |
| `mean` | all four | **Mean** | the mean: the expected value of the response |
| `scale` | `GammaLS`, `LogNormalLS` | **CV** | coefficient of variation (CV): standard deviation ÷ mean |
| `theta` | `NegativeBinomialLS` | **Overdispersion** (**1/θ** in History) | overdispersion (1/θ): variance = mean + mean²/θ |
| `dispersion` | `TweedieLSS` | **Dispersion** | dispersion (φ): the variance is φ times the mean to the power p |
| `power` | `TweedieLSS` | **Power** | power (p): the variance is the dispersion times the mean to the power p |

A term curve shows what its parameter's fitted link makes of it. On a log
link (each of these four on its default links) it is a relativity: the factor
the term multiplies its parameter by, `exp(effect)` on the link scale, with
1.00 for no effect. On an identity link it is the amount the term adds, and on
any other link the effect on the link scale, both with 0 for no effect; the
table in
[Which models open, and what a curve shows](../tutorials/edit-a-model-in-the-browser.md#which-models-open-and-what-a-curve-shows)
has every case. No curve is read at a reference row, so editing one curve
never moves another, and Cross-validation, under Assess, draws each term's curve
exactly as the Editor tab does. The axis says what the curve is of:

| Parameter | Axis label | The curve multiplies |
| --- | --- | --- |
| `mean` | relativity | the mean |
| `scale`, `GammaLS` | relativity of the CV | the CV |
| `scale`, `LogNormalLS` | relativity of σ | σ above its floor (σ = floor + exp(η), σ is the standard deviation of the log response) |
| `theta` | relativity of the overdispersion | 1/θ, so the curve rises where overdispersion rises (θ is the NB2 size) |
| `dispersion` | relativity of the dispersion | φ, which is in units of the amount to the power 2 − p |

The power is usually one constant for the model and has no curves; terms on
the power show their effect on its bounded scale.
A term with a `Constraint.fit` rule names it in the term bar, and every edit
keeps to it; see
[Editing a constrained SuperLSS term](constrain-a-smooth.md#editing-a-constrained-superlss-term).
"Average" in the editor names the Average tool and observed averages, never
the model's mean.

## Gamma mean–CV model

Gamma results are ordered `mean`, then `scale`, and `fit_reml()` estimates
their smoothing parameters jointly:

```python
from superglm import GammaLS, SuperLSS, s

model = SuperLSS(
    GammaLS(),
    mean=[s("DrivAge", kind="cr", k=10)],
    scale=[s("DrivAge", kind="cr", k=8, select=True)],
).fit_reml(train_df, y_train)

parameters = model.predict_parameters(holdout_df)
```

`parameters` has columns `mean` and `scale`; `predict()` returns `mean`. Here
`scale` is the coefficient of variation (CV), not variance and not Gamma shape.
For a unit prior weight,

```text
Var(Y | x) = mean² × scale²
```

and under prior precision weight `w`,

```text
Var(Y | x, w) = mean² × scale² / w.
```

This is the parameterization used internally. Comparators such as mgcv and MSSM
usually report dispersion `φ`, with the exact mapping `φ = scale²`.

Gamma support is strictly positive. A zero response is not a small positive
Gamma observation and is rejected; use a model whose law has mass at zero. Prior
precision is the default weight semantics. Explicit
`weight_semantics="frequency"` instead treats each integer weight as literal row
replication.

**Functionals.** `predict_cdf(X, y)` and `predict_quantile(X, p)` use the gamma
distribution functions in this mean–CV parametrisation. Certified expected
shortfall is available for both the unit law and the prior-weighted row law.

## Negative-binomial mean–theta model

`NegativeBinomialLS` is the NB2 family with canonical parameter/result order
`mean`, then `theta`. Both use log links. For conditional mean $\mu$ and size
$\theta$,

$$
E(Y)=\mu, \qquad \operatorname{Var}(Y)=\mu+\frac{\mu^2}{\theta}.
$$

Larger `theta` means less overdispersion. `predict_parameters()` returns columns
`mean` and `theta`, while `predict()` returns the conditional mean in the
observation coordinates supplied to the fit or prediction call.

The primary actuarial representation models a rate and supplies exposure as the
default prior weight:

```python
import numpy as np

from superglm import NegativeBinomialLS, SuperLSS, offset

def nb2_model(*, mean_offset=None, theta_offset=None):
    return SuperLSS(
        NegativeBinomialLS(),
        mean=["DrivAge", "VehAge", offset(mean_offset)],
        theta=["DrivAge", "VehAge", offset(theta_offset)],
    )


rate_model = nb2_model().fit(
    train_df,
    claim_count / exposure,
    sample_weight=exposure,
)
```

`claim_count` must be a non-negative integer count; the prior route verifies
that `exposure * (claim_count / exposure)` returns to that count lattice.

If $\lambda$ is mean rate, $\kappa$ is size per unit exposure, and $e$
is exposure, this prior-weight construction is

$$
\text{ClaimCount}\mid x,e \sim \operatorname{NB2}(e\lambda,e\kappa).
$$

The exactly equivalent raw-count fit uses unit likelihood weights and adds
`log(exposure)` to both predictors:

```python
log_exposure = np.log(exposure)
raw_equivalent = nb2_model(
    mean_offset=log_exposure, theta_offset=log_exposure
).fit(train_df, claim_count)
```

Adding exposure only to the mean is supported, but it is a different model:

```python
persistent_frailty = nb2_model(mean_offset=log_exposure).fit(train_df, claim_count)
```

This specifies $\operatorname{NB2}(e\lambda,\theta)$: heterogeneity persists
as exposure grows instead of the NB2 size accumulating with exposure. Choose
between these laws as a modeling assumption; the API does not infer one from a
column name.

Future raw-count predictions must receive offsets consistent with the fitted
law. For the primary reproductive-exposure model, offset both parameters:

```python
future_log_exposure = np.log(future_exposure)
future_offsets = {
    "mean": future_log_exposure,
    "theta": future_log_exposure,
}
future_count_parameters = rate_model.predict_parameters(
    future_df,
    offsets=future_offsets,
)
future_count_mean = rate_model.predict(future_df, offsets=future_offsets)
```

Omit those offsets for unit-exposure rate predictions. A persistent-frailty fit
instead receives only the future `mean` offset.

The likelihood's size terms are evaluated by an exact recurrence with one
cell per count unit, so an evaluation costs `sum(claim_count)` recurrence
cells in addition to its ordinary per-row work. The kernel refuses an
evaluation above a budget of 2e8 cells. Both standard remedies keep the
likelihood exact: aggregate identical rows and fit them with
`weight_semantics="frequency"`, or move exposure into an offset so that the
counts themselves stay small.

The kernel evaluates NB2 at every `mean/theta` ratio. A row whose
`max(mean, count - 1)` is below `2**-52` times its size has reached its
Poisson limit at working precision: its likelihood and mean derivatives are
the Poisson ones to within one rounding of the row's own values, and it has no
size derivatives. It is evaluated as that limit, so any larger size, even one
beyond the numerical range, gives the same row, and a size heading to infinity
(a Poisson-like group of rows) stops there instead of being refused. Sizes far
below the mean keep full accuracy too. Means, weights and sizes not at the
Poisson limit must lie in `[2**-450, 2**450]`.

When a size reaches that limit during smoothing selection, the coefficients
that only it determined lose their curvature and the fit's rank drops. Two
smoothing iterates are then compared over the coefficients both retain, as
Wood, Pya and Säfken (2016) drop unidentifiable coefficients, so the drop is
not mistaken for a worse fit.

When rows are at that limit and the fit's final curvature is singular in a size
direction (or a held size coefficient reaches the limit), the size coefficients
are not identified, and the fit says so with a `ConvergenceWarning` kept in
`result_.warnings`: it counts the rows at the limit and suggests a constant size
(leaving `theta` out, with no size offset when that offset varies across rows)
when the data identify one. The Poisson family is suggested only when every row
is at the limit; otherwise the other rows keep their size. Rows at the limit
alone do not trigger it: when the other rows identify every size coefficient the
fit is silent. The check does not ask whether the limit rows caused the singular
direction, so a size whose terms are aliased by construction (nested factors, or
a level term beside its own factor smooth) is reported whenever any row is at
the limit; remove the alias before acting on the suggested remedy.

Fixed-smoothing and EFS fits support dense or grouped discrete execution with
observed curvature. For complete observations, `NegativeBinomialLS` supplies Fisher information (Lawless,
1987): the solver falls back to it when the observed curvature at the end of a
fit is not a proper maximum, and says so with a `ConvergenceWarning` kept in
`result_.warnings`; `coefficient_curvature="fisher"` can request it. Its
starting smoothing parameters stay at the 0.1 start rather than the
information-scaled one. This family does not claim an
exact Poisson active face, random generation, or complete-fit speed.

A fitted `NegativeBinomialLS` model exposes its own count distribution:
`predict_cdf(new, 0)` gives each policy's probability of no claim,
`1 - predict_cdf(new, 1)` the probability of two or more claims, and
`predict_quantile(new, 0.99)` a whole number of claims. Residuals, diagnostic
checks, calibration, posterior bounds and `portfolio` all read the same law. A
model fitted to claims per year (`claims / exposure` in float64 with
`sample_weight=exposure`) answers `predict_cdf` and `predict_quantile` for a
full year; for a policy's own future cover, pass its log-exposure offsets
explicitly, `predict_cdf(new, 1, offsets={"mean": log_e, "theta": log_e})`.
The fit and every check of the whole distribution refuse outcomes that are not
whole counts on their row (the most common slip is forgetting `sample_weight`)
and explain both supported ways to pass count data; `sg.mean_reliability`,
which compares means only, does not. For books with more zeros than a negative binomial predicts, fit `ZINB()` (or
`ZINB(tied=True)`) or `Hurdle(NegativeBinomialLS())` (see
[Fit a model with extra zeros](fit-a-model-with-extra-zeros.md));
[Check claim-free policies](check-claim-free-policies.md) shows how to diagnose where
claim-free counts miss.

## Generalized gamma mean–scale–shape model

`GeneralizedGammaLSS` is Prentice's generalized gamma for a strictly positive
severity, with canonical parameter/result order `mean` (log link), `scale`
(log link with a floor, default 0.01) and `shape` (identity link, any real
value). `shape = 0` is the log-normal, `shape = 1` the Weibull and
`shape = scale` the gamma; a negative `shape` gives a power-law right tail with
index `1/(scale·|shape|)`.

```python
from superglm import GeneralizedGammaLSS, SuperLSS, cat, s

model = SuperLSS(
    GeneralizedGammaLSS(),
    mean=[s("DrivAge", kind="cr", k=8), cat("Region")],
    scale=[cat("Region")],
).fit_reml(frame, severity)
```

**Mean form (default).** The first predictor is `E[Y]`, so its relativities
multiply the mean exactly as for `GammaLS`; the scale and shape predictors
only redistribute mass within a cell and never touch the mean table. The mean
must exist: cells with `shape < 0` and `scale·|shape| ≥ 1` are outside the
model, the solver's line search backs away from them, and a repeated curvature
failure is diagnosed with a message naming that boundary. A book whose tail
genuinely has no mean drives the intercept-only null fit into that boundary.
The fit still finishes, warns that its null model did not converge, and keeps
that warning in `result_.warnings`; use the location form for such a book.

**Location form.** `GeneralizedGammaLSS(parametrisation="location")` puts the
identity-linked log-scale location first (`log Y = location + scale·W`); its
relativities multiply every quantile, and an infinite mean is a legitimate
fit. `predict()` returns the conditional mean in both forms (`inf` where it
does not exist).

**Weights.** Frequency weights replicate rows as exact integers, and
`weight_semantics="case"` supports fractional observation weights on the unit
row law ($\sum w_i \log f(y_i \mid x_i)$). Non-unit prior weights are refused
because the generalized gamma family is not closed under arithmetic averaging
(not a reproductive EDM). Fit observation-level rows, carry scaling covariates
through offsets, or use `"case"` / `"frequency"`.

**Functionals.** `predict_cdf(X, y)` and `predict_quantile(X, p)` are closed
form in the regularised incomplete gamma; `predict()` is the mean. Certified
expected shortfall is available for the unit law. Non-unit prior weights are
already refused by this family, so it has no prior-weighted tail functional.

**Oracles.** `scipy.stats.gengamma(a=shape⁻², c=shape/scale,
scale=exp(location − scale·log(shape⁻²)/shape))`; gamlss `GG` with
`mu = exp(location)`, `sigma = scale`, `nu = shape/scale`.

## A heavier tail than the generalized gamma

Positive amounts such as household spending, income, river flow or length of stay often carry a
few values far larger than `GammaLS`, `LogNormalLS` or `GeneralizedGammaLSS` allow, pulling upper
quantiles such as the 99th or 99.9th percentile too low. `GB2LSS` fits the generalised beta of
the second kind (also called the transformed beta or Prentice's generalised F): it adds a fourth
parameter, `tail`, to `GeneralizedGammaLSS` so both ends decay as powers. At `tail = 0` it is the
generalised gamma; special cases include the Burr XII (Singh–Maddala), Dagum (Burr III),
log-logistic (`shape = 0, tail = 1`) and beta-prime. The upper tail decays as `P(Y > y) ~ y^-a`
with upper tail index `a = 2 / (scale * (sqrt(shape^2 + 2 * tail) - shape))`: a moment of order
`k` exists only when `k < a` (mean needs `a > 1`, variance `a > 2`).

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(5)
n = 6000
homes = pd.DataFrame({"age": rng.uniform(20, 85, n), "tenure": rng.choice(["own", "rent"], n)})
usual = np.exp(7 - ((homes["age"] - 55) / 45) ** 2 - 0.3 * (homes["tenure"] == "rent"))
homes["spend"] = usual * (rng.gamma(1.6, size=n) / rng.gamma(1.1, size=n)) ** (1 / 2.4)

model = sg.SuperLSS(
    sg.GB2LSS(),
    mean=[sg.s("age"), sg.cat("tenure")],
    scale=[sg.cat("tenure")],
).fit_reml(homes, homes["spend"])

people = pd.DataFrame({"age": [55, 55], "tenure": ["own", "rent"]})
model.predict(people)  # average spending
model.predict_quantile(people, 0.99)
model.posterior_bounds(people, ("expected_shortfall", 0.99))
```

At age 55 (fitted `shape = -0.18`, `tail = 0.69`; upper tail index `2.81` for owners and `2.77`
for renters against truth `2.64`):

| Tenure | Fitted mean | 99th percentile | 99% expected shortfall (95% interval) |
| --- | --- | --- | --- |
| Own | 1,706 | 7,185 | 11,215 (10,189 to 12,478) |
| Rent | 1,265 | 5,421 | 8,530 (7,722 to 9,534) |

**What to check.**

- **Try `GeneralizedGammaLSS` first.** Check its upper quantiles before moving to `GB2LSS`. When
  the data have no heavier tail, `tail` goes to 0, matches `GeneralizedGammaLSS`, leaves blank the
  standard error of `tail` and any `posterior_bounds()` interval that reads it (quantiles and
  expected shortfall), and warns to use `GeneralizedGammaLSS`; simulated totals (`portfolio()`)
  warn that `tail` is undetermined and hold it at its fitted value. A small positive `tail` with a
  wide standard error is normal on such data and gives no warning.
- **Only some groups at 0.** When a varying `tail` term hits 0 only on part of the data, the
  warning names those coefficients and advises a simpler `tail` term rather than another family.
- **Keep `shape` and `tail` simple.** Put terms in `mean`, then `scale`; a varying `tail` needs
  thousands of rows per group. Because `shape` and `tail` estimates are strongly correlated, read
  quantiles, expected shortfall or simulated totals rather than their individual coefficients.
- **When the mean does not exist.** The default mean form needs `a > 1`; a fit pressed against
  that limit does not converge and advises `GB2LSS(parametrisation="location")`, whose `predict()`
  returns `inf` where `a <= 1` while quantiles stay finite.
- **Support and refusals.** Censored and truncated rows, case and frequency weights, and
  `Hurdle(GB2LSS())` (with its `tail()` helper) all work. Non-unit prior weights,
  `coefficient_curvature="fisher"` (no expected information) and use as a `Splice` body are
  refused.

**References.** McDonald (1984), *Econometrica* 52(3), 647–663; Prentice (1975), *Biometrika*
62(3), 607–614.

## Log-normal mean–scale model

`LogNormalLS` is the two-parameter log-normal for a strictly positive severity:
`log Y ~ N(mu, sigma^2)`, with predictors `mean` (log link) and `scale` (log
link with a floor, default 0.01). It is the `shape = 0` member of
`GeneralizedGammaLSS` and the `skew = 0` member of `TwoPieceLogNormalLSS`, and
the tests pin both identities to 1e-14, so it is the right choice when the
extra shape parameter is not paying for itself. [Why nested families have
their own class](../explanation/nested-distributional-families.md) measures
what that parameter costs.

```python
from superglm import LogNormalLS, SuperLSS, cat, s

model = SuperLSS(
    LogNormalLS(),
    mean=[s("vehicle_age", kind="cr", k=8)],
    scale=[cat("region")],
).fit_reml(frame, severity)
```

**Mean form (default).** The first predictor is `E[Y] = exp(mu + sigma^2 / 2)`,
so its relativities multiply the mean exactly as for `GammaLS`, and the scale
predictor redistributes mass within a cell without moving the mean table. The
mean always exists, so -- unlike the generalized gamma -- neither form has an
invalid region.

**Location form.** `LogNormalLS(parametrisation="location")` puts the
identity-linked log-scale location first; its relativities multiply every
quantile. Fitting this form on `y` is the same likelihood as fitting
`GaussianLS` on `log y`, but `predict()` returns the mean on the `y` scale
instead of the location on the log scale, which is the transformation the
current-limits list warns about doing by hand.

**Weights.** Frequency weights replicate rows as exact integers, and
`weight_semantics="case"` supports fractional observation weights on the unit
row law ($\sum w_i \log f(y_i \mid x_i)$). Non-unit prior weights are refused
because the log-normal family is not closed under arithmetic averaging (not a
reproductive EDM). Fit observation-level rows, carry scaling covariates through
offsets, or use `"case"` / `"frequency"`.

**Functionals.** `predict_cdf(X, y)` and `predict_quantile(X, p)` are the
normal cdf and its inverse on the log scale; `predict()` is the mean. Certified
expected shortfall is available for the unit law, but not for a non-unit prior
law that the family cannot represent.

**Oracles.** `scipy.stats.lognorm(s=scale, scale=exp(location))`; gamlss
`LOGNO` with `mu = location` and `sigma = scale`.

## Skewed measurements with heavy or light tails

Measurements on the real line—change in weight over a diet, body temperature, blood values or
timing errors—often lean to one side or have heavier or lighter tails than a normal distribution.
Under `GaussianLS`, the average can look right while the 5th and 95th percentiles miss. `SHASHLSS`
fits Jones and Pewsey's (2009) sinh-arcsinh normal in median coordinates: `location` is always the
median (not what `predict()` returns), `scale` is spread at the median (the standard deviation at
`skew = 0, tail = 1`), `skew` lies in `(-1, 1)` (`0` symmetric, above `0` a longer upper tail),
and `tail` is `1` at the normal, above `1` heavier and below `1` lighter. `predict()` returns the
mean from all four parameters, and normal data (`skew = 0, tail = 1`) cost only wider standard
errors. Choose `TwoPieceNormalLSS` for a skewed law with normal tails on both sides, `StudentTLSS`
for symmetric power-law tails heavier than `SHASHLSS` reaches, and `GB2LSS` or
`GeneralizedGammaLSS` for positive amounts.

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(7)
n = 4000
X = pd.DataFrame({"age": rng.uniform(20, 75, n), "sex": rng.choice(["female", "male"], n)})
age = X["age"].to_numpy()
median = -3.2 + 0.7 * np.sin((age - 20.0) / 14.0) - 0.8 * (X["sex"] == "male").to_numpy()
scale = 1.2 * np.exp(0.008 * (age - 45.0))
w = np.arcsinh(rng.normal(size=n))
y = median + scale * (np.sinh(1.4 * w) + 0.55 * (np.cosh(1.4 * w) - 1.0)) / 1.4

model = sg.SuperLSS(
    sg.SHASHLSS(),
    location=[sg.s("age"), sg.cat("sex")],
    scale=[sg.s("age")],
    # skew and tail are one number each unless given terms
).fit_reml(X, y)
model.predict(X)  # the mean
model.predict_quantile(X, 0.95)
```

At age 45 (weight change in kg; fitted `scale = 1.17`, `skew = 0.53`, `tail = 1.40`):

| Sex | Median (`location`) | Mean (`predict()`) | 5th percentile | 95th percentile |
| --- | --- | --- | --- | --- |
| Female | -2.56 | -2.21 | -4.06 | 0.77 |
| Male | -3.34 | -3.00 | -4.84 | -0.01 |

Because the law leans right, `predict()` sits above `location`. `GaussianLS` on the same terms
matches the mean (`-2.25`, `-3.05`) but puts both percentiles too low (`-4.70` and `0.21` for
female; `-5.50` and `-0.60` for male).

**What to check.**

- **Keep `skew` and `tail` constant unless you have thousands of rows.** Reaching a standard error
  of `0.1` on `skew` and `log(tail)` takes roughly 200 and 440 rows near normal, 290 and 90 at
  `tail = 2.5`, and 630 and 3,200 at `skew = -0.4, tail = 0.5`.
- **Three boundary warnings.** A warning names the affected rows when `tail` runs to `0` (tails
  lighter than `SHASHLSS` can reach: `tail` gets a blank SE and `skew` has no effect, while median,
  scale, `predict()` and quantiles hold and draws keep `tail` at its fit); when `skew` runs to `1`
  or `-1` (a hard edge on one side: check quantiles near the edge—a few percent error is typical on
  exponential data—and if `tail` is also far above `1` the mean is unusable; a family with that
  boundary built in suits better); or when many rows equal one value (from about 30% equal, the
  mean is unusable and the fit may not converge). Close distinct values trigger the `scale_floor`
  note (`0.01` by default, as in `GaussianLS`) instead; lower `scale_floor` for small spreads. One
  wild reading leaves the median near truth while `tail` absorbs it and `predict()` moves.
- **Coordinates and other packages.** The law is Jones and Pewsey's (2009, *Biometrika* 96(4),
  761–780), mapped to their parameters (and mgcv's `shash` and gamlss's `SHASHo2`) by
  `delta = 1 / tail`, `epsilon = atanh(skew) / tail`, `sigma = scale * sqrt(1 - skew**2)` and
  `mu = location - scale * skew / tail`. With terms in `location` alone this is the same model;
  with terms in `scale`, `skew` or `tail` it is not, because our `location` remains the median.
- **Support.** Complete, censored and truncated rows, binned designs, case and frequency weights,
  expected shortfall and Fisher scoring work; non-unit prior weights are refused.

## Two-piece skew models

`TwoPieceLogNormalLSS` and `TwoPieceNormalLSS` are the two carriers of one
epsilon-skew two-piece normal law. Writing `W` for the standard two-piece
variate,

    f_W(w) = phi(w / (1 - eps))   for w <  0
             phi(w / (1 + eps))   for w >= 0

so the **right piece is the wide one for a positive skew**, and the density
needs no extra normalising constant: each half contributes `(1 -/+ eps)/2`.
`TwoPieceLogNormalLSS` puts `log Y = mu + scale * W` on `y > 0`;
`TwoPieceNormalLSS` puts `Y = location + scale * W` on the whole line. Positive
`skew` therefore means a heavier right tail on the **log** scale for the
log-normal family and on the **response** scale for the real-line one.

```python
from superglm import SuperLSS, TwoPieceLogNormalLSS, s

severity = SuperLSS(
    TwoPieceLogNormalLSS(),
    mean=[s("DrivAge", kind="cr", k=8)],
    scale=[s("VehAge", kind="cr", k=6)],
).fit_reml(claims, claims["loss"])
```

**Naming.** Both classes end in `LSS`, including `TwoPieceNormalLSS`: the
suffix records that the family carries a *shape* predictor, not that its
response leaves the real line. `LogNormalLS`, which has no skew, is the `LS`
sibling.

**Parametrisation.** `TwoPieceLogNormalLSS` is mean-parametrised by default:
its first parameter is `E[Y]` under a log link, so a relativity on the `mean`
predictor multiplies the fitted mean and the `scale` and `skew` predictors
leave the mean table alone. That works because the mean loading

    K(scale, skew) = (1 + eps) e^{s^2 (1+eps)^2 / 2} Phi(s (1+eps))
                   + (1 - eps) e^{s^2 (1-eps)^2 / 2} Phi(-s (1-eps))

is finite everywhere in the support, so `E[Y] = e^mu K` never diverges; there
is no infinite-mean region to diagnose. Pass
`TwoPieceLogNormalLSS(parametrisation="location")` for the location form
(identity link on `mu`), which reaches the same fitted law.
`TwoPieceNormalLSS` has no mean form: `E[Y] = location + 2 * skew * scale *
sqrt(2/pi)` is a functional that `predict()` returns, not a natural parameter.

**The skew wall.** `skew` carries a two-wall logit on `(-skew_bound,
skew_bound)` with `skew_bound = 0.9`. Both parametrisations are positive
definite over the whole grid, and at the symmetric point the mean form is the
better conditioned of the two (condition number 21.4 against the location
form's 29.7 at `scale = 0.5`). Where the mean form degrades is the skew wall:
at `scale = 1.5`, `skew = 0.9` its condition number is 3.2e3 against the
location form's 56.8, which is why the wall stops at `0.9` rather than at
`0.99`. Sample skewness is also bounded: the family reaches only `+/-0.9655`
skewness at `|eps| = 0.899`, and the moment initialiser clamps beyond that
with a warning rather than failing.

**Weights.** Frequency weights replicate rows exactly. Non-unit prior weights
are refused: the family is not reproductive, so averaging has no likelihood
law. Fit claim-level rows and carry exposure through offsets, or declare
`weight_semantics="frequency"` for integer replication.

**The kink.** The log-likelihood is C1 and its Hessian jumps at `w = 0`. This
is not smoothed away. Kimber (1985) proves the MLE remains asymptotically
normal despite the break, and a refusal at the kink surfaces as a named
`smoothing_convergence_reason_` rather than a silent flag.

**Functionals.** `predict_cdf(X, y)` and `predict_quantile(X, p)` are
piecewise closed form, split at the mode; `predict()` is the conditional mean.
The two-piece families do not currently certify expected shortfall, so the
named posterior quantity refuses.

**Oracles.** At `skew = 0`, `TwoPieceLogNormalLSS` equals `GeneralizedGammaLSS`
at shape 0 (the log-normal) and `TwoPieceNormalLSS` equals `GaussianLS`, both
to 1e-14. Against gamlss `SN2` the mapping is exact, normalising constant
included: `nu^2 = (1 + eps) / (1 - eps)` and `sigma_SN2 = scale * sqrt(1 -
eps^2)`.

**References.** Mudholkar and Hutson (2000), *Journal of Statistical Planning
and Inference* 83:291-309, for the epsilon-skew form; Arellano-Valle, Gomez and
Quintana (2005), *Journal of Statistical Planning and Inference* 128:427-443;
Rubio and Steel (2014), *Bayesian Analysis* 9:1-22, whose Theorem 3 and
Corollary 2 give the two exact zeros in the expected information; Wallis (2014),
*Statistical Science* 29:106-112, for the two-piece variance; Kimber (1985),
*Journal of the Royal Statistical Society B* 47:16-19, for the MLE's asymptotic
normality across the kink.

## Shares between 0 and 1

Shares—the part of a day spent asleep, of income spent on food, or of a leaf that is diseased—stay
between 0 and 1, whereas a normal curve can predict outside and gives every row the same spread.
`BetaLSS` models values strictly between 0 and 1 with a beta law; `zeros=True` and `ones=True` add
chances of exact 0 and 1 with their own terms. Without those switches, an exact 0 or 1 stops the
fit, counts the rows and says which switch to pass. Never nudge 0s or 1s inwards to fit a plain
beta: the answer then depends on how far they were moved (Kosmidis and Zeileis 2025, Example 1).
Divide percentages by 100 and rescale shares on other limits to `[0, 1]` first.

| Parameter | Meaning | Link |
| --- | --- | --- |
| `mean` | Mean of values strictly between 0 and 1 (all values without `zeros` or `ones`) | `logit` |
| `precision` | Larger is narrower; inside `(0, 1)`, variance is `mean * (1 - mean) / (1 + precision)` | `log` |
| `zero_odds` | `P(Y = 0) / P(0 < Y < 1)` (`zeros=True`; logistic regression on `Y = 0` when `ones=False`) | `log` |
| `one_odds` | `P(Y = 1) / P(0 < Y < 1)` (`ones=True`; logistic regression on `Y = 1` when `zeros=False`) | `log` |

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(3)
n = 4000
leaves = pd.DataFrame({"age": rng.uniform(1, 12, n), "field": rng.choice(["dry", "wet"], n)})
wet = (leaves["field"] == "wet").to_numpy()
mean = 1 / (1 + np.exp(2.0 - 0.2 * leaves["age"] - 0.6 * wet))
share = rng.beta(8 * mean, 8 * (1 - mean))
leaves["diseased"] = np.where(rng.random(n) < np.where(wet, 0.1, 0.4), 0.0, share)

model = sg.SuperLSS(
    sg.BetaLSS(zeros=True),
    mean=[sg.s("age"), sg.cat("field")],
    zero_odds=[sg.cat("field")],
).fit_reml(leaves, leaves["diseased"])

model.predict(leaves)  # the overall mean, healthy leaves included
model.predict_zero(leaves)  # the chance that a leaf has no disease
```

At leaf age 6 (fitted `precision` is 8.2 against truth 8):

| Field | Overall mean (`predict()`) | Interior `mean` | `zero_odds` | Healthy chance (`predict_zero()`) |
| --- | --- | --- | --- | --- |
| Dry | 0.186 | 0.310 | 0.667 | 40.0% |
| Wet | 0.407 | 0.452 | 0.111 | 10.0% |

`predict()` returns the overall mean `(one_odds + mean) / (1 + zero_odds + one_odds)` (omitting
absent odds); `predict_zero()` gives `zero` and, with `ones=True`, `one`. Coding `1 - share` and
swapping `zeros` with `ones` gives the same fit turned round.

**What to check.**

- **Separate ends.** What raises `mean` need not raise the chance of a 1. Where 0 or 1 is only the
  end of one scale (a test that some pupils finish with full marks), a censored law is more natural;
  `BetaLSS` is still usable, with its odds read only as a description.
- **Small samples and shares near 1.** `fit_reml()` estimates unpenalised `precision` alongside the
  smoothing parameters (as `mgcv`'s `betar` does), reducing the upward bias of `fit()` in small
  samples. When the average share sits very near 1 with wide spread, most values round to 1 on a
  computer—model `1 - share` instead.
- **Two parts vs. more.** Two-part `DirichletLSS` is the same law in other parameters and refuses
  exact 0s and 1s; use `DirichletLSS` for three or more parts that add to 1.

**Not covered.** Censored or truncated shares and use as a `Splice` body; a known number of trials
(successes out of `n`—use `SuperGLM(family="binomial")` with `y = successes / n` and
`sample_weight=n`); weights treating a share as an average of several (case and frequency weights
work); `Hurdle(BetaLSS())` (use `BetaLSS(zeros=True)`).

**References.** Ferrari and Cribari-Neto (2004), doi:10.1080/0266476042000214501; Ospina and
Ferrari (2010), arXiv:0705.0700; Kosmidis and Zeileis (2025), arXiv:2409.07233.

## Two groups in one response

Some positive responses have two humps because rows come from two unrecorded kinds of case—short
and long hospital stays, quick and slow repairs, small and large orders. A single gamma sits
between the humps and fits neither. `GammaMixtureLSS` models the two gamma groups together, giving
each row's overall average, its chance of belonging to the larger group, the ratio between the two
group averages and the spread inside a group. Start with terms in `mean` and `high_share`.

| Parameter | Meaning | Link |
| --- | --- | --- |
| `mean` | Overall average across both groups (`predict()` returns this) | `log` |
| `high_share` | Chance that a row belongs to the larger group | `logit` |
| `mean_ratio` | Larger group's average divided by smaller group's (above 1) | `log(value - 1)` |
| `scale` | CV inside a group (`low_scale`, `high_scale` if `shared_scale=False`) | `log` (`log(value - scale_floor)` when floored) |

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(3)
n = 6000
stays = pd.DataFrame({"age": rng.uniform(20, 90, n), "ward": rng.choice(["day", "general"], n)})
long_stay = rng.random(n) < np.where(stays["ward"] == "day", 0.05, 0.3)
usual = np.exp(0.8 + 0.01 * (stays["age"] - 55))
stays["days"] = rng.gamma(4.0, usual * np.where(long_stay, 8.0, 1.0) / 4.0)

model = sg.SuperLSS(
    sg.GammaMixtureLSS(),
    mean=[sg.s("age"), sg.cat("ward")],
    high_share=[sg.cat("ward")],
).fit_reml(stays, stays["days"])

people = pd.DataFrame({"age": [40, 40], "ward": ["day", "general"]})
theta = model.predict_parameters(people)
model.family.groups(theta)  # each group's mean, the larger group's part of the total
1 - model.predict_cdf(people, 14.0)  # chance of a stay over 14 days
seen = model.family.groups(model.predict_parameters(stays), stays["days"])
seen["high_chance"]  # each stay's chance of being a long one, given its days
```

At age 40 (`mean_ratio` is 7.9 against truth 8; `scale` is 0.49 against truth 0.5):

| Ward | Average stay | Chance of a long stay | Usual stay in each group | Part of all days | Chance above 14 days |
| --- | --- | --- | --- | --- | --- |
| Day | 2.6 days | 5% | 1.9 and 15.3 days | 29% | 2.5% |
| General | 6.0 days | 30% | 2.0 and 15.4 days | 77% | 15.3% |

`model.family.groups(theta)` returns each group's average (`low_mean`, `high_mean`) and the larger
group's part of all days (`high_share_of_total`). Passing observed `y` to `groups(theta, y)` adds
`high_chance`, each row's chance of being a long stay after seeing its length (general ward, age
40: 0.02 at 3 days, 0.84 at 6 days, 1.00 at 12 days). For the day ward's chance above 14 days,
truth is 2.5% while `GammaLS` with `ward` in both parameters gives 0.1%. Add a chance of zero with
`Hurdle(GammaMixtureLSS())` ([Fit a model with extra zeros](fit-a-model-with-extra-zeros.md)).

**What to check.**

- **Compare the fitted average with `GammaLS()`, or pass `GammaLS()`'s average as an offset.**
  Unlike `GammaLS()`, this family estimates `mean` through the two-gamma shape, so the average can
  move if that shape is wrong. Use `GammaMixtureLSS` for spread, tails and who is in which group.
  To keep `GammaLS()`'s average shape, fit `GammaLS()` first and pass its log prediction as an
  offset, keeping the intercept `SuperLSS` requires. Take averages from `gamma` and spread or tails
  from `two_step`; standard errors in `two_step` leave out the first fit's uncertainty:

```python
gamma = sg.SuperLSS(sg.GammaLS(), mean=[sg.s("age"), sg.cat("ward")]).fit_reml(stays, stays["days"])
family = sg.GammaMixtureLSS()
two_step = sg.SuperLSS(
    family,
    family.mean(offset=np.log(gamma.predict(stays))),
    family.high_share(sg.cat("ward")),
).fit(stays, stays["days"])
```

- **Compare against `GammaLS()` on held-out rows instead of a likelihood-ratio test.** Two groups
  can be told apart only when the data show two, and twice the log-likelihood gain is not
  chi-squared ([Compare models on holdout](compare-models-on-holdout.md)). The fit warns when the
  gain over one gamma falls below the BIC bar, or when `high_share` runs to 0 or 1 in some rows
  (merge that level or drop the term). It also warns when group averages lie within half a CV; with
  separate CVs, the groups still differ in spread and `high_share` tracks `high_scale`.
- **Keep a positive `scale_floor` for separate CVs, and check any level in `scale` for distinct
  values.** Without a floor (`0.05` by default with `shared_scale=False`), one group can shrink
  onto one value and the fit has no maximum (He and Chen 2020). When a CV warns that it sits within
  1% of `scale_floor`, lower the floor and refit to see whether the data or the floor set it, and
  compare with a shared CV. In a varying shared `scale`, a level with only one or two distinct
  values—or a single row when the same factor is in `mean`—needs a floor, merging or dropping.
- **Check rich `high_share` models against simpler ones because a fit can stop at a second-best
  answer.** The start tries a mean-only fit, constant-share EM starts (He and Chen 2020, section
  5.1) and a varying-share start, keeping the best short fit. That varying-share start groups
  coupled terms (such as a curve and factor interaction) and ignores column units. Above 300
  coefficients in `high_share`, the fit starts from one share for all rows, so compare with fewer
  levels or put a random effect in `mean` first.

**Not covered.** More than two groups; groups other than gamma; separate terms on each group's own
average; censored or truncated responses, or use as a `Splice` body; prior weights other than 1
(case and frequency weights work).

**References.** He and Chen (2020), arXiv:2011.04058, for shared-CV consistency, unbounded separate
CVs and the EM start; Mendes (2026), arXiv:2609.23220, section 1, for Keribin's (2000) BIC rule for
the number of groups.

## Values that are sometimes wild

Measurements on the real line often carry a few wild values: a sensor that sometimes jumps, a
weight typed with a digit too many, or reaction times with occasional lapses. Under `GaussianLS`,
each extreme reading pulls the fitted curve towards it. `StudentTLSS` gives values far from the
curve less pull and reports how heavy the tails are through a third parameter, `df` (degrees of
freedom). It keeps `df` above 1 so the conditional mean exists, and supports censored and
truncated rows alongside complete observations.

| Parameter | Meaning | Link |
| --- | --- | --- |
| `mean` | Conditional average (`predict()` returns this) | `identity` |
| `scale` | Spread `σ` (standard deviation is `σ * sqrt(df / (df - 2))`, infinite for `df <= 2`) | `log(value - scale_floor)` |
| `df` | Degrees of freedom (small: frequent wild values; large: near normal; stays above 1) | `log(value - 1)` |

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(3)
n = 3000
X = pd.DataFrame({"age": rng.uniform(20, 75, n), "site": rng.choice(["lab", "home"], n)})
age = X["age"].to_numpy()
truth = 280.0 + 2.5 * (age - 20.0) + 25.0 * np.sin((age - 20.0) / 10.0)
spread = np.where(X["site"] == "home", 60.0, 30.0)
y = truth + spread * rng.standard_t(4.0, n)

model = sg.SuperLSS(sg.StudentTLSS(), mean=[sg.s("age")], scale=[sg.cat("site")]).fit_reml(X, y)
model.predict(X)                       # the mean
model.predict_parameters(X)["df"]      # one df for every row unless df= has terms
```

At age 50 (truth 358.5 ms, `scale` 30 and 60 ms, `df` 4; fitted `df` is 3.75):

| Site | Fitted mean | Scale (`σ`) | Standard deviation | 99th percentile |
| --- | --- | --- | --- | --- |
| Lab | 361.1 ms | 29.6 ms | 43.3 ms | 476.1 ms |
| Home | 361.1 ms | 60.1 ms | 88.0 ms | 594.8 ms |

`scale` is smaller than the standard deviation because of the heavy tails; if `df` falls to 2 or
below, the variance is infinite even though the mean and quantiles remain finite.

**What to check.**

- **Inspect extreme rows directly.** `StudentTLSS` lowers the pull of wild values on the curve,
  but it does not flag them or decide whether they are errors.
- **Normal-like data push `df` to its limit.** When the data show no heavier tails than a normal
  distribution, `df` has no finite estimate, its standard error is left blank, and a warning
  advises `GaussianLS()`, which gives the same mean curve. If `df` hits its lower limit of 1, the
  fit warns as well.
- **Leave `df` constant unless you have many rows.** The standard error of `log(df)` is roughly
  `3.3 / sqrt(n)` at `df = 3`, `9 / sqrt(n)` at `df = 10` and `25 / sqrt(n)` at `df = 30`, so
  telling `df = 30` apart from normal takes several thousand rows.
- **Watch `scale_floor` and repeated values.** `scale_floor` defaults to `0.01` in the response's
  own units, as in `GaussianLS`: pass a smaller `scale_floor` when responses have a very small
  spread. If more than half of the rows (or of one level's rows in `scale`) equal one value, the
  scale goes to `scale_floor` and a warning names the value—a response concentrated on one value
  is not Student-t.
- **Use a random effect for small groups.** With very few rows per group, a separate unpenalised
  mean (`sg.cat("group")`) has a local maximum near each value, so a group can settle on the
  wrong one and extra iterations will not move it; use `sg.re("group")` instead.
- **Read prior weights as known precision, not averages.** Under `weight_semantics="prior"`, a
  weight `w` scales a row's spread to `scale / sqrt(w)` for observations measured more or less
  precisely. An average of `w` Student-t readings does not follow this law.

## Centile curves

Growth charts answer a centile question: which value do 3%, 50% or 97% of people of this age lie
below? Positive measurements such as height, weight, body-mass index, blood pressure or lung
function often lean to one side and carry occasional extreme values. `BoxCoxTLSS` models four
parameters: `location` (the median, unless part of the distribution is cut off at 0), `scale`
(relative spread, about the coefficient of variation), `power` (`1` symmetric, `0` symmetric on
the log scale, below `1` right-skewed) and `df` (tail weight, as in `StudentTLSS`). Setting
`heavy_tails=False` drops `df` to fit Cole and Green's (1992) LMS method.

```python
import numpy as np
import pandas as pd
import superglm as sg

rng = np.random.default_rng(4)
n = 4000
X = pd.DataFrame({"age": rng.uniform(2, 18, n)})
age = X["age"].to_numpy()
median = 15.5 + 0.04 * (age - 5.0) ** 2
scale = 0.08 + 0.003 * (age - 2.0)
power = -0.3 - 0.03 * (age - 2.0)
step = np.maximum(power * scale * rng.standard_t(5.0, n), -0.95)
y = median * np.exp(np.log1p(step) / power)

model = sg.SuperLSS(
    sg.BoxCoxTLSS(), location=[sg.s("age")], scale=[sg.s("age")], power=[sg.s("age")]
).fit_reml(X, y)
model.predict_quantile(X, 0.97)  # the 97th centile curve
model.predict(X)  # the median, not the mean
for p in (0.03, 0.5, 0.97):
    float(np.mean(y <= model.predict_quantile(X, p)))  # share of rows below each curve
```

Fitted centiles (truth in brackets; fitted `df = 4.77` against `5.0`, observed shares below the
three curves `0.030`, `0.498`, `0.972`):

| Age | 3rd centile | 50th centile (`predict()`) | 97th centile |
| --- | --- | --- | --- |
| 4 | 12.57 (12.71) | 15.56 (15.54) | 19.27 (19.30) |
| 10 | 13.01 (13.03) | 16.55 (16.50) | 21.51 (21.63) |
| 16 | 15.58 (15.56) | 20.38 (20.34) | 28.31 (28.35) |

**What to check.**

- **`predict()` is a median, not a mean.** Totals of `predict()` are not expected totals, because
  the conditional mean exists only when `power * df > 1` for `power > 0` (always for
  `heavy_tails=False` with `power >= 0`) or `power < -1`. Methods that need a mean
  (`actual_expected()`, `mean_interval()`, `parameter_spread()`, `offset_check()`, mean Murphy
  diagrams and `gini` or `actual_expected` cross-validation) refuse; `portfolio()` blanks
  `total_mean` where any row has no mean while keeping quantiles.
- **Check centile coverage.** Compare the share of rows below each curve (as above) or call
  `calibration()`, `plot_diagnostics()`, `actual_expected(above=...)` and `scores()`. Rescaling
  units (cm to mm) multiplies `location` and the centiles while leaving `scale`, `power` and `df`
  unchanged.
- **When to use `heavy_tails=False`.** Switch to the LMS form when a warning reports normal-like
  tails or when Cole and Green's LMS method is required; it gives the same centiles there and runs
  about twice as fast.
- **Three boundary notes.** A warning names the affected coefficients when: `df` hits its limit
  (normal tails or `df` near 1); `power` is undetermined because responses vary by only about 1%
  of their median (every power gives nearly the same centiles); or responses crowd towards 0,
  sending `scale` to infinity (centiles and scores still hold, `posterior_bounds()` blanks those
  rows and draws keep their fitted law; try `GeneralizedGammaLSS` for finite parameters).
- **Support.** Censored and truncated rows work alongside complete data, as do case and frequency
  weights; non-unit prior weights and `Hurdle(BoxCoxTLSS())` are refused.

**References.** Rigby and Stasinopoulos (2006), *Statistical Modelling* 6(3), 209–229; Cole and
Green (1992), *Statistics in Medicine* 11(10), 1305–1319.

## Generalized Pareto excess scale–shape model

`GeneralizedParetoLSS` is the generalized Pareto distribution of **excesses
over a threshold**, with two predictors: `scale` (log link) and `shape` (a
two-wall logit, default walls `(0, 1)`). The response is `y - u` for the rows
above a threshold `u` that you choose; the threshold is not a family argument.

```python
from superglm import GeneralizedParetoLSS, SuperLSS, s

threshold = float(claims["loss"].quantile(0.9))
above = claims["loss"] > threshold
tail = SuperLSS(
    GeneralizedParetoLSS(),
    scale=[s("DrivAge", kind="cr", k=8)],
).fit_reml(claims.loc[above], claims.loc[above, "loss"] - threshold)
```

**Why the walls.** A non-negative shape keeps the support `[0, inf)` for every
row, so no row's support depends on its fitted parameters; a shape below one
keeps the mean `scale / (1 - shape)` finite, which is what `predict()` returns.
A negative lower wall is refused: it needs a response-dependent support slot the
engine does not have yet. Narrow the walls with
`GeneralizedParetoLSS(shape_lower=..., shape_upper=...)` when the tail index is
known from elsewhere.

**A shape at a wall.** Data whose tail is heavier than the upper wall, or
lighter than the lower one, push the fitted shape against that wall. The fit
then warns and records it in `result_.warnings`, naming the wall and the
number of rows at it.

The link reaches a wall only as the shape's linear predictor runs to
infinity, so a fit pressed against one has no finite optimum, and more
iterations only move it further. The fit checks this with one more Newton
step from where it stopped, on its own penalised objective. A row counts as
pressed against a wall when its shape lies within 1% of the distance between
the walls of one of them, and either:
- that step moves its linear predictor towards the wall by at least a
  quarter. A pressed row moves by about one half to one unit per step however
  close it already is, while at a finite optimum the step vanishes. A fit
  that stops with such a step is first continued, at a hundredth of its
  tolerance, so a loose `inner_tol` cannot pass off a fit still settling for
  a pressed one;
- or a direction of the shape predictor that the fit's rank decision dropped,
  because the rows it moves have no curvature left, carries the row towards
  the wall.

Rows that a penalty or an offset holds near a wall are not counted: their
shape is set by the model, not by where the solver stopped. For the rows
that are counted:
- At an upper wall of one the mean excess and the expected shortfall are
  infinite. `predict()` and `expected_shortfall()` still return their values
  at the shape where the fit stopped, which the solver's tolerance sets rather
  than the data, so read the warning before using them. Quantiles and the
  distribution function stay finite.
- At any other wall the shape, and everything that depends on it, is set by
  the wall rather than the data.
- Standard errors, intervals and posterior draws involving the shape are not
  reliable at a wall, where the fit has almost no curvature along the shape.

A row whose shape is the last value before a wall that float64 can represent
is reported separately, whatever put it there: the data, the shape
predictor reaching far towards the wall, or an offset. Below an upper wall of
one, its mean and expected shortfall are set by that rounding rather than the
data. Where the fit has pressed the shape there and lost its curvature, the
warning says its standard errors are not reliable either.

**Weights.** Frequency weights replicate rows as exact integers, and
`weight_semantics="case"` supports fractional observation weights on the unit
row law ($\sum w_i \log f(y_i \mid x_i)$). Non-unit prior weights are refused
because the generalized Pareto family is not closed under arithmetic averaging
(not a reproductive EDM). Fit observation-level excess rows, carry scaling
covariates through offsets, or use `"case"` / `"frequency"`.

**Functionals.** `predict_cdf(X, y)` and `predict_quantile(X, p)` are closed
form; `predict()` is the conditional mean of the excess. Certified expected
shortfall is available for the unit excess law.

### Large-loss model: body plus tail

A severity book with heavy large claims rarely fits one distribution from the
smallest claim to the largest. A **splice** joins two distributions at a fixed
loss **threshold** $u$ that you choose: a **body** distribution (`GammaLS`,
`LogNormalLS` or `GeneralizedGammaLSS`) for routine claims up to $u$, and a
**generalised Pareto distribution (GPD)** **tail** for the **excess** $Y - u$ of
claims above $u$.

`sg.Splice` configures the body, the tail, and the probability of exceeding $u$
as one model, then fits them together with `.fit_reml()` — **REML** (restricted
maximum likelihood) selects smoothing strengths for spline terms automatically —
or `.fit()` at fixed smoothing strengths. Because the pieces share no
parameters, fitting each piece separately is the maximum-likelihood fit of the
whole spliced distribution. `Splice` applies the required truncation or
censoring at $u$ automatically, so the body's shape near $u$ is not distorted
by cutting off or capping the large claims.

#### Which method?

`Splice` supports two ways of determining the **exceedance probability**
$q(x) = P(Y > u \mid x)$, the chance that a claim with risk features $x$
exceeds $u$. Both fit the same GPD tail to the excesses above $u$; they differ
in how they fit the body and obtain $q(x)$.

- **Split method (`method="split"`, the default).** Fits three models: the body
  on claims at or below $u$ with **upper truncation** at $u$ (conditioning the
  body density on $Y \le u$ so excluded large claims do not pull the body down),
  a binomial GLM for $q(x)$ directly from the indicator $Y > u$ across every
  claim, and the GPD tail on $Y - u$ above $u$. Because $q(x)$ is estimated
  directly from the claims by risk segment, a body family that misses the upper
  shoulder near $u$ does not bias the predicted large-claim share.
- **Layer method (`method="layer"`).** Named for capping claims at $u$ into a
  body layer up to $u$ and an excess tail above $u$. Fits two models: the body
  on every claim capped at $u$, with claims above $u$ **right-censored** at $u$
  (contributing only the probability that the claim exceeded $u$), and the GPD
  tail on $Y - u$ above $u$. The exceedance probability comes from the body's
  own shape at $u$: $q(x) = 1 - F_{\text{body}}(u \mid x)$, where
  $F_{\text{body}}$ is the body's cumulative distribution function (CDF). This
  uses one fewer model, keeps the uncut body parameters comparable across books
  and thresholds, and accepts policy limits that sit below $u$.

Start with the default **split method** when all policy limits lie at or above
$u$ and you want the large-claim share driven directly by each segment's
experience. Choose the **layer method** when policy limits sit below $u$, when
comparable body parameters across books matter, or when the body matches the
bulk well up to $u$. Note that "layer method" names how the body is fitted; the
method `predict_layer` computes any insurance layer's loss cost under either
method.

**Check the share above $u$.** `print(splice.summary())` displays the observed
share of claims above $u$ beside the fitted mean exceedance probability. The
observed share is a count-weighted Kaplan–Meier (1958) estimate: a claim capped
at a policy limit below $u$ counts as at risk up to its limit, so limits below
$u$ do not pull the share down. In the split method no limit sits below $u$, and
it is the plain share. In the layer method, a gap well beyond sampling noise
means the body family does not describe the upper shoulder near $u$; if every
limit sits at or above $u$, switch to `method="split"`, which models that share
directly, and otherwise try a `GeneralizedGammaLSS()` body (example 3), whose
shape parameter can bend that shoulder where the gamma and the log-normal
cannot.

CAS Monograph 5 (§5.1.3) recommends capping large losses at a threshold for a
more robust and stable severity model. Fackler (2025, *British Actuarial
Journal* 30, e33, §4.4 and §4.5.2) sets out the trade-off between the two
methods: a free share above $u$ (the split method) can fit much better, while a
body that sets its own share (the layer method) has one parameter fewer and
parameters you can compare across books.

**Factor levels absent from a piece.** Each piece is fitted on its own rows, so
a factor level with claims below $u$ may have none above $u$ (or, in the split
method, none below $u$). Any trained level without rows in a piece is kept
readable after the fit — leaving the fitted numbers for levels with rows
unchanged — with a warning unless `re()`, `FactorSmooth` or `unseen=<group>`
already routes it:

| Term | How a trained level without rows in the piece is read |
| --- | --- |
| `cat(...)` | The piece's reference level (an absent named `base=` falls back to the piece's most exposed level) |
| `cat(..., unseen=<group>)` | That group when the piece has rows in it |
| `re(...)`, `FactorSmooth(...)` | The piece's population value |
| Ordered factor | Its place on the piece's fitted curve |

If a piece has rows for only one level of a factor it cannot fit on one level,
that factor and its interactions are left out of the piece with a warning;
`re()`, `FactorSmooth(..., basis="fs")` and ordered P-splines fit one level and
stay. When no other term in the piece uses that column, the piece does not read
it, so any value in that column — including a new one — gives the same
prediction from that piece; otherwise, levels absent from all training rows or
omitted from `levels=` follow `unseen=` (refused by default). A fit stops if
`unseen=<group>` names a group absent from the piece without declared levels, if
`FactorSmooth(..., basis="sz", levels=...)` declares a level without rows here
(unless `select=True`), or if an ordered curve has too few distinct levels in
the piece for its basis. An ordered `Polynomial` is the exception when at least
one of its powers is below the number of observed curve levels (at least two):
the piece fits only those powers (degree $n - 1$ for `Polynomial(degree=...)`
with $n$ observed curve levels) and warns. A level outside a piece's `grouping=`
is named in a fit warning when `unseen="error"` (the default) and refused when
predicting from that piece; add it to the grouping or pass `unseen="base"` to
route it instead. `threshold_stability` handles factor levels without rows above
a candidate threshold in the same way and records each adjustment in the table's
`notes` column.

#### Examples

In `terms=`, `s("DrivAge", k=8)` adds a smooth spline with 8 basis functions,
`cat("Region")` adds a categorical factor, and a bare column name such as
`"BonusMalus"` adds a linear numeric term. You state `terms=` once: it applies
to the body's main parameter (`mean`, or `location` in a location
parametrisation), the tail's `scale`, and (in the split method) the exceedance
GLM. Every other parameter — the body's `scale` and the tail's `shape` — stays
intercept-only unless you override it.

**1. Layer method with policy limits.** Pass `method="layer"`, store the paid
amount — or the policy limit where the claim was capped — in `claims["paid"]`,
and pass a boolean flag per row in `censored=`. In the layer method, a policy
limit may sit below the threshold `25_000`.

```python
import joblib
import superglm as sg
from superglm import cat, s

splice = sg.Splice(
    sg.LogNormalLS(),
    threshold=25_000,
    terms=[s("DrivAge", k=8), cat("Region"), "BonusMalus"],
    method="layer",
).fit_reml(
    claims,
    claims["paid"],
    sample_weight=claims["count"],
    censored=claims["at_limit"],
)

splice.predict_survival(new, 25_000)                         # P(Y > u | x) = 1 - F_body(u | x)
splice.predict_quantile(new, 0.995)                          # 99.5th percentile
splice.predict(new)                                          # mean severity
splice.predict_layer(new, attachment=10_000, limit=40_000)   # 40k xs 10k, straddling u
splice.plot_distribution(new.iloc[[0]], kind="survival")
print(splice.summary())
joblib.dump(splice, "large-loss.joblib")
```

Save and reload a fitted `Splice` with `joblib.dump` and `joblib.load` (the
saved file carries the fitted pieces and threshold, not the training data
frame, so `summary()` on a reloaded splice needs `X_train=`, the frame it was
fitted on). When few rows lie above the threshold, quote a limited mean via
`splice.predict_layer(new, attachment=0, limit=...)` rather than the unlimited
mean `splice.predict(new)`: because the tail's unlimited mean diverges as its
shape approaches 1, sampling variation in the tail shape makes the unlimited
mean much more variable than a mean up to a limit.

**2. Split method (default).** Omit `method=` for the split method. The
binomial exceedance GLM receives the same `terms=` unless you pass
`exceedance_terms=[...]`, and is accessible on `splice.exceedance_`. Every
censored policy limit must be at or above `25_000`.

```python
import superglm as sg
from superglm import cat, s

splice = sg.Splice(
    sg.GammaLS(),
    threshold=25_000,
    terms=[s("DrivAge", k=8), cat("Region"), "BonusMalus"],
).fit_reml(claims, claims["paid"], censored=claims["at_limit"])

print(splice.exceedance_.summary())
```

**3. A generalised gamma body.** When neither `GammaLS` nor `LogNormalLS`
follows the claims up to $u$, pass `sg.GeneralizedGammaLSS()`. Its third
parameter, Prentice's `shape`, contains both (`shape = 0` is the log-normal and
`shape = scale` the gamma) as well as the Weibull (`shape = 1`), so the fit
finds the body's shape between them from the claims. `terms=` goes to its
`mean`; its `scale` and `shape` stay intercept-only unless you declare them.
`Splice` takes the default mean parametrisation and refuses
`parametrisation="location"`, whose mean may not exist: the mean severity and
every layer loss cost need it.

```python
import superglm as sg
from superglm import cat, s

splice = sg.Splice(
    sg.GeneralizedGammaLSS(),  # mean parametrisation; scale and shape intercept-only
    threshold=25_000,
    terms=[s("DrivAge", k=8), cat("Region")],
).fit_reml(claims, claims["paid"], censored=claims["at_limit"])

splice.predict_layer(new, attachment=10_000, limit=40_000)   # 40k xs 10k, straddling u
```

**4. Different terms per parameter, fixed smoothing, and full control.** Pass
positional parameter declarations built from the same `body` or `tail` family
instance to override individual parameters. Each declaration replaces that
parameter's default terms and offset completely; pass `tail=tail` whenever you
override a tail parameter so `Splice` can route it. Here `terms=` is left empty,
so pass `exceedance_terms=[...]` to give the split method's exceedance model its
risk factors; without them it is intercept-only, and `summary()` says so.

To hold smoothing fixed, call `.fit()` with one flat `lambdas=` dictionary with
piece-qualified keys (`"body.<name>"`, `"tail.<name>"`, `"exceedance.<term>"`);
`splice.lambdas_` returns the fitted values under those exact keys, ready to
pass back. `.fit()` needs every smoothing strength of the body and the tail
named, and of the exceedance model once you name any of its own; an exceedance
model named nowhere keeps its configured `spline_penalty`. Passed to
`.fit_reml()`, the same `lambdas=` are starting values, and REML still chooses
every strength.

```python
import superglm as sg
from superglm import cat, s

body = sg.LogNormalLS()
tail = sg.GeneralizedParetoLSS()

splice = sg.Splice(
    body,
    body.mean(s("DrivAge", k=8), cat("Region"), "BonusMalus", offset="log_index"),
    body.scale(cat("Region")),
    tail.scale(s("VehPower", k=5)),  # tail.shape keeps its intercept-only default
    tail=tail,
    threshold=25_000,
    exceedance_terms=[s("DrivAge", k=8), cat("Region")],
).fit(
    claims,
    claims["paid"],
    lambdas={
        "body.mean:DrivAge#wiggle": 3.0,
        "tail.scale:VehPower#wiggle": 10.0,
        "exceedance.DrivAge": 2.0,
    },
)

splice.lambdas_
```

When you need piece-specific settings that the constructor does not expose —
such as binning only the body (`discrete=True`, `n_bins=64`; the constructor's
`discrete=` bins every piece) or a fixed `spline_penalty` on the exceedance
GLM — build the pieces directly and hand them to `sg.Splice.from_models`.
All passed pieces must declare the same `weight_semantics` (`"frequency"`,
`"case"`, or `"prior"`); `Splice` validates that consistency, preserves it on
unfitted copies, and never fits or alters your originals. Here the exceedance
model is named nowhere in `lambdas=`, so `.fit()` keeps its
`spline_penalty=0.5`:

```python
import superglm as sg
from superglm import cat, s

splice = sg.Splice.from_models(
    body=sg.SuperLSS(
        sg.LogNormalLS(),
        mean=[s("DrivAge", k=8), cat("Region")],
        discrete=True,
        n_bins=64,
    ),
    tail=sg.SuperLSS(sg.GeneralizedParetoLSS(), scale=[s("VehPower", k=5)]),
    exceedance=sg.SuperGLM(
        family="binomial",
        terms=[s("DrivAge", k=8), cat("Region")],
        spline_penalty=0.5,
    ),
    threshold=25_000,
    method="split",
).fit(
    claims,
    claims["paid"],
    lambdas={"body.mean:DrivAge#wiggle": 3.0, "tail.scale:VehPower#wiggle": 10.0},
)
```

#### Policy limits, weights and offsets

**Policy limits.** Store the paid claim amount — or the policy limit when a
claim hit its limit — in `y`, and pass a boolean per row in `censored=` (`True`
for capped claims, `False` for complete claims). In the split method, every
censored limit must be at or above $u$: a claim capped below $u$ could have
fallen on either side of $u$, so its exceedance indicator is unknown and the
three-piece fit no longer separates. In the layer method, a censored limit may
sit anywhere: limits below $u$ right-censor the body at the limit and do not
enter the tail, while limits at or above $u$ right-censor the body at $u$ and
enter the tail as right-censored excesses $\text{limit} - u$.

**Weights.** Choose how `sample_weight=` is interpreted via `weight_semantics=`:

- `"frequency"` (default): exact non-negative integer replication counts; a row
  of weight $w_i$ stands for $w_i$ identical independent observations.
- `"case"`: non-negative real observation weights entering the weighted
  log-likelihood $\sum_{i: w_i > 0} w_i \log f_{\text{unit}}(y_i \mid x_i)$ on
  unit single-observation row laws. Spline/bin geometry follows physical rows,
  group total variances in `actual_expected` scale as $w_i^2 \operatorname{Var}_{\text{unit}}(Y_i)$,
  and paired score comparisons use HC1 sandwich standard errors. Model-based
  Hessian standard errors and REML smoothing read $w_i$ as effective
  information mass rather than survey variance; `tail_qq` evaluates unweighted
  physical exceedances, while `chance_above`, `splice_mean_excess`, and
  `crps_by_threshold` draw one outcome per physical row weighted by $w_i$.
- `"prior"`: unit weights only ($w_i \in \{0, 1\}$). Non-unit prior weights are
  refused because reproductive dispersion scaling ($\phi / w$) requires closure
  under arithmetic averaging, which fails for `GeneralizedParetoLSS`,
  non-reproductive body families, and a fixed scalar threshold $u$ (see
  [Families and Dispersion Estimation](../explanation/families-and-weights.md#why-non-reproductive-families-and-splice-refuse-non-unit-prior-weights)).

Rows with zero weight are dropped before response and offset checks under all
three contracts.

**Offsets and threshold-$u$ interaction.** An **offset** is a fixed known term
added on a parameter's link scale with coefficient 1. Declare offsets either
via the ergonomic `offsets=` mapping on `Splice(...)` — keyed
`"body.<param>"`, `"tail.<param>"`, or `"exceedance"` (split method only) — or
directly on the parameter helpers (`body.mean(..., offset=...)`,
`tail.scale(..., offset=...)`) and `exceedance_offset=`. `Splice.fit` and
`Splice.fit_reml` take no `offsets` argument; column-name offsets are read from
`X` automatically at fit and prediction time, while array offsets are sliced to
each piece's rows during fitting and replaced via `offsets=` at prediction and
scoring time (for example `splice.predict(new, offsets={"body.mean": new_off})`).

Because the splice threshold $u$ is a **fixed scalar on the unscaled response
$Y$**, a link-scale offset shifts a piece's distribution relative to that fixed
$u$:

- On a log-linked body mean (or location) predictor, adding an offset $o_i$
  scales the body distribution by $e^{o_i}$ while $u$ stays fixed. In
  `method="layer"`, the exceedance probability $q_i = 1 - F_{\text{body}}(u \mid x_i)$
  moves automatically with $o_i$. In `method="split"`, $q_i$ comes from the
  separate binomial model, so body offsets do not change $q_i$ unless an offset
  or covariate is also supplied to the exceedance predictor.
- On the log-linked tail scale predictor, an offset scales the excess
  distribution $Y - u \mid Y > u$ while $u$ stays fixed.
- If the threshold itself should scale multiplicatively with a known positive
  index $E_i$ (a row-varying threshold $u_i = u E_i$), transform the response
  before fitting — fit the splice on the deflated response $Y_i / E_i$ (and
  deflated censoring limits) at the fixed scalar threshold $u$, and rescale
  predictions back by $E_i$.

#### What each answer means

Every prediction method takes `X` first (plus `offsets=` when any piece uses an
array offset) and combines the fitted body and tail consistently in both
methods:

- **Quantile (`predict_quantile(X, p)`):** each row's $p$-quantile for
  $0 < p < 1$. For $p \le 1 - q(x)$ it inverts the body (the uncut body
  directly in the layer method, or scaled to total body mass $1 - q(x)$ in the
  split method); for $p > 1 - q(x)$ it returns
  $u + G^{-1}(1 - (1 - p) / q(x))$, where $G$ is the GPD excess CDF.
- **Mean severity (`predict(X)`):** each row's expected ground-up claim amount
  $E[Y \mid x]$, adding the capped body expectation up to $u$ to the tail
  contribution $q(x)\,\sigma / (1 - \xi)$, where $\sigma$ and $\xi$ are the
  tail's scale and shape.
- **Layer loss cost (`predict_layer(X, attachment, limit)`):** each row's
  expected payment in an insurance layer of width `limit` starting at
  `attachment` (`limit` excess of `attachment`),
  $E[\min(\max(Y - \text{attachment}, 0), \text{limit}) \mid x]$, in either
  method. When a layer straddles $u$
  ($\text{attachment} < u < \text{attachment} + \text{limit}$), it adds the body
  integral over $[\text{attachment}, u]$ and the tail integral over
  $[u, \text{attachment} + \text{limit}]$.
- **Survival and CDF (`predict_survival(X, y)`, `predict_cdf(X, y)`):** each
  row's $P(Y > y \mid x)$ and $P(Y \le y \mid x)$. At $y = u$,
  `predict_survival(X, u)` returns $q(x)$; above $u$, survival is computed
  directly as $q(x)\,(1 - G(y - u))$ rather than $1 - \text{CDF}$ so small
  far-tail probabilities stay accurate.
- **Row-law plot (`plot_distribution(row, kind=...)` and
  `distribution_curve(row, kind=...)`):** draws or returns one row's fitted
  `"density"`, `"survival"` (on log-log axes), or `"mean_excess"`
  (expected excess $E[Y - v \mid Y > v]$ above $v$) curve across body and tail
  in Matplotlib or Plotly, marking $u$ and showing the density step where the
  two pieces meet. These two, with `predict_pdf` and `predict_mean_excess`, are
  experimental.

### Choosing a tail threshold

Choosing `u` is a modelling decision, not a fitted parameter, and the tail fit
is conditional on it. Before fitting a body-plus-tail model, inspect candidate
thresholds directly on the claims with `mean_excess` / `plot_mean_excess` and
`threshold_stability` / `plot_threshold_stability`.

All of the threshold functions and the per-row distribution methods in the next
subsection are **experimental**: their names, arguments and return layouts may
change in a minor release without a deprecation period, while their numbers are
held to the same tests as the rest of `superglm`. The first call to any of them
in a session emits one `ExperimentalWarning`; silence it with the standard
warnings filter:

```python
import warnings
import superglm

warnings.filterwarnings("ignore", category=superglm.ExperimentalWarning)
```

The examples below use the public French motor third-party liability severity
book `freMTPL2sev` (OpenML 41215, CC0), inner-joined on `IDpol` to
`freMTPL2freq` (OpenML 41214, CC0) for driver age (`DrivAge`, clipped to 18–90).
Fetch both files with:

```bash
uv run python scripts/fetch_fremtpl.py --dest data/
```

Joining the 26,639 severity rows to the 678,013 policies yields 26,444 claims
ranging from 1.00 to 4,075,400.56 (median 1,172.00, mean 2,265.51; all amounts
are unit-free). The committed script `docs/scripts/row_law_figures.py`
reproduces every figure and number in this section.

```python
import numpy as np
import pandas as pd
from superglm import (
    mean_excess,
    plot_mean_excess,
    plot_threshold_stability,
    threshold_stability,
)

sev = pd.read_parquet("data/freMTPL2sev.parquet")
freq = pd.read_parquet("data/freMTPL2freq.parquet")
claims = sev.merge(freq, on="IDpol", how="inner", validate="many_to_one")
claims["DrivAge"] = claims["DrivAge"].clip(18, 90)
y = claims["ClaimAmount"].to_numpy(dtype=np.float64)

me = mean_excess(y)
plot_mean_excess(me, threshold=20_000)

candidates = [
    2_000, 3_000, 4_000, 5_000, 6_000, 7_500, 10_000, 12_500,
    15_000, 17_500, 20_000, 25_000, 30_000, 35_000, 40_000, 50_000,
]
stability = threshold_stability(None, y, thresholds=candidates)
plot_threshold_stability(stability)
```

```{figure} ../images/row-law/mean_excess.png
:name: fig-row-law-mean-excess
:alt: Empirical mean excess over candidate thresholds for the 26,444 joined freMTPL2sev claims with a 95% pointwise band, a vertical marker and fitted generalized Pareto tail line from 20,000, and grey shading where fewer than 50 claims remain.

Empirical mean excess on the 26,444 joined `freMTPL2sev` claims (163 default
candidates from 1.00 to 369,131.88, trimming the top five claims), with a
chosen threshold at 20,000 (215 claims above). The orange line is the classical
generalized Pareto tail fitted above 20,000 (scale 23,266, shape 0.769). Grey
shading starts at 85,552 (47 claims remaining), and the unclipped lower 95%
band dips below zero from 200,885 (19 claims remaining) onward.
```

```{figure} ../images/row-law/threshold_stability.png
:name: fig-row-law-threshold-stability
:alt: Two-panel threshold stability plot for freMTPL2sev showing fitted generalized Pareto tail shape with walls at 0 and 1 on the left and threshold-free modified scale on the right across thresholds from 2,000 to 50,000, with 7,500 drawn hollow at the upper wall and both panels levelling out from 20,000 onward.

Classical threshold stability (one scale and one shape) on `freMTPL2sev` across
16 candidates from 2,000 (3,843 claims above) to 50,000 (88 claims above). At
7,500 (738 claims above), the fit presses against the upper wall 1 and is drawn
hollow with a full-width band. From 20,000 onward, the shape stays level
between 0.717 and 0.775 and the threshold-free scale stays level within its 95%
band.
```

**How to read each plot.**

- *Mean excess plot:* look for the lowest threshold above which the observed
  mean excess runs approximately straight. Above a valid generalized Pareto
  threshold $u$, the theoretical mean excess is linear with slope
  $\xi / (1 - \xi)$. Passing `threshold=20_000` to `plot_mean_excess` marks
  the candidate and draws the straight line of a classical tail fitted to the
  excesses above it.
- *Threshold stability plot:* look for the lowest threshold above which the
  fitted tail shape stays level within its band — and, when one scale and one
  shape are fitted for all claims, above which the threshold-free modified
  scale $\sigma_u - \xi u$ stays level within its band too. On `freMTPL2sev`,
  the shape climbs from 0.776 at 2,000 to the upper wall 1 at 7,500, then
  settles at 0.769 (20,000), 0.767 (25,000), 0.765 (30,000), 0.775 (35,000),
  0.729 (40,000) and 0.717 (50,000), while the threshold-free scale holds near
  7,885 to 6,764 across 20,000–35,000 and stays inside its band through 50,000.

**Limits of the mean excess band and the trim.** The band on `mean_excess` is a
normal-theory interval on the sample mean of excesses, which requires finite
excess variance — a tail shape strictly below $1/2$. At a shape of 1 or above,
the mean excess has no finite limit and the plot is not usable. On
`freMTPL2sev`, the fitted tail shape sits near 0.72–0.77 (above $1/2$), so read
the empirical mean-excess band here as rough visual context rather than a
calibrated confidence band, and lean on the stability plot and tail diagnostics.
Where few claims remain, the lower band can dip below zero (from 200,885 with
19 claims left down to $-50{,}300$ at 369,132 with 5 claims left): it is an
unclipped normal-theory band on a mean of few claims, not a statement that
excesses can be negative. Trimming the top five claims (`min_above=5`) is a
convention because the top few order statistics average too few observations;
`plot_mean_excess` also shades the stretch with fewer than 50 claims above
(`few_claims=50`).

**What the plots do not show.** Every band is per point, and neighbouring
thresholds share almost all of their claims, so the bands are pointwise rather
than simultaneous across the whole curve. Neither plot shows that the
generalized Pareto tail actually fits the excesses above `u`. Once you choose a
threshold, check the fitted tail with `plot_diagnostics` (for the `u = 20,000`
tail fitted below on the 215 excesses, the PIT Kolmogorov–Smirnov statistic is
0.0310, $p = 0.982$, with quantile residual mean $-0.012$ and standard
deviation 1.021). Pair the plots with a held-out log score of the claims above
a high fixed point — scoring every claim below it as censored there, since a
whole-model log score is dominated by the body and favours low thresholds — and
check that the predictions or layers you care about are stable around `u`.

**Flags and walls.** On the stability plot, hollow points mark a candidate
whose fit did not converge or sits at a wall of the shape (on the mean excess
plot, a flagged fitted line is drawn dashed with a `ConvergenceWarning`). The
default shape walls are 0 and 1, so a tail with no positive shape shows at the
lower wall 0, and a tail whose data push past an infinite mean shows at the
upper wall 1 (as at 7,500 on `freMTPL2sev`). Estimates and bands at flagged
candidates reflect where the fit stopped rather than the claims alone; inspect
`stability.table[["threshold", "converged", "wall", "notes"]]`.

**Censored claims.** Pass `censored=` to `threshold_stability` when policy
limits cap some claims (passing the limit in `y`), assuming the policy limits
do not depend on the loss itself. At candidate `u`, censored claims with a
limit at or above `u` are kept as right-censored excesses `limit - u`; a claim
censored below `u` is left out at that candidate and counted in
`stability.table["notes"]`. `mean_excess` reads complete claims only and
refuses rows flagged censored, pointing you to `threshold_stability(...,
censored=...)`. Both functions accept integer frequency counts via
`sample_weight=`.

**Tail fits with curves.** Pass your own `SuperLSS(GeneralizedParetoLSS(), ...)`
specification as `tail=` to `threshold_stability` to refit covariate terms at
every candidate threshold without modifying the object you passed. The tail
also sets how each candidate is fitted: a tail you have already fitted is
refitted the same way, with `fit` or `fit_reml` and the same keywords (such as
fixed `lambdas`), and an unfitted tail is fitted with `fit_reml`, which chooses
the smoothing of its curves. To fit a smooth tail with fixed smoothing, fit it
that way once and pass it:

```python
from superglm import GeneralizedParetoLSS, SuperLSS, s

X = claims[["DrivAge"]]
fixed = SuperLSS(
    GeneralizedParetoLSS(), scale=[s("DrivAge", kind="cr", k=8)]
).fit(X[y > 5_000], y[y > 5_000] - 5_000, lambdas={"scale:DrivAge#wiggle": 10.0})
stability = threshold_stability(X, y, thresholds=candidates, tail=fixed)
```

A `Splice` passed as `tail=` stands for its tail: once fitted, its `tail_`,
refitted the way it was fitted; before that, the tail it declares, fitted by
REML. So the terms you choose the threshold with are the ones the splice fits.

How the result reads with terms in the tail:

- With curves (or an offset) on the **shape**, the plotted value is the
  frequency-weighted mean fitted shape over the whole book, evaluated on the
  same rows at every threshold so changes reflect the model rather than a
  shrinking subset of claims.
- With curves (or an offset) on the **scale**, there is no single
  threshold-free scale, so the stability plot draws the shape panel alone.
  Because a log-link scale model does not preserve its functional form as the
  threshold moves, a drift in the fitted shape across thresholds can come from
  the scale's functional form as well as from the tail itself (Northrop and
  Jonathan 2011, reporting Eastoe and Tawn 2009).
- With curves in the tail, a book's empirical mean excess is a mixture over
  rows and is not a straight line even when the model is right. Compare a
  fitted `Splice` against the observed mean excess at any amount `v` by
  forming the model's book curve from `predict_mean_excess` and
  `predict_survival`:

```python
w = np.ones(len(claims))  # or integer frequency counts
sv = splice.predict_survival(X, v)
book_mean_excess = np.sum(w * splice.predict_mean_excess(X, v) * sv) / np.sum(w * sv)
```

For the `Splice` fitted at `u = 20,000` below, that book curve tracks the
empirical mean excess closely across the tail: 43,932 against 43,295 at 10,000;
90,861 against 81,647 at 20,000; 119,090 against 105,238 at 30,000; and 174,903
against 153,606 at 50,000.

### Seeing the fitted law of one row

Once a threshold is chosen and the model is fitted, four experimental methods —
with the same names on both `SuperLSS` (for any continuous scalar family) and
`Splice` — let you inspect individual rows' fitted laws directly:

- `predict_pdf(X, y)`: each row's fitted probability density at `y` (for
  `Splice`, the body up to and including `u`, and the tail above `u`, with the
  step at `u`).
- `predict_mean_excess(X, v)`: each row's expected excess $E[Y - v \mid Y > v]$
  at `v` (above `u` on `Splice`, the exact linear tail formula
  $(\sigma + \xi(v - u)) / (1 - \xi)$).
- `distribution_curve(row, kind=...)`: the underlying grid and values for one
  row (`kind="density"`, `"survival"`, or `"mean_excess"`), with `.to_json()`.
- `plot_distribution(row, kind=..., engine=...)`: draws that curve in
  Matplotlib or Plotly, colouring body and tail separately, marking the
  threshold, and joining the density step at `u`.

Fitting a `Splice` in the split method on the joined `freMTPL2sev` claims at
`u = 20,000` (all three pieces converge cleanly under REML, with no wall hit):

```python
from superglm import LogNormalLS, Splice, s

u = 20_000.0
X = claims[["DrivAge"]]

splice = Splice(LogNormalLS(), threshold=u, terms=[s("DrivAge", kind="cr", k=8)]).fit_reml(X, y)

row = pd.DataFrame({"DrivAge": [45.0]})
grid = np.linspace(100.0, 60_000.0, 300)

fig_density = splice.plot_distribution(row, kind="density", y=grid)
fig_density.axes[0].set_yscale("log")

fig_me = splice.plot_distribution(row, kind="mean_excess", y=grid)
```

For a heavy-tailed book where the threshold sits near the 99th percentile, the
tail's 0.999 quantile lies far beyond the bulk and the body's mode is orders of
magnitude taller than the density at `u`. Passing an explicit `y` grid and
putting the density axis on a log scale makes both the body peak and the step
at `u` legible in one view (for survival probabilities, `kind="survival"`
already draws on log-log axes).

```{figure} ../images/row-law/row_density.png
:name: fig-row-law-density
:alt: Log-scale density of a 45-year-old driver from a Splice fitted at threshold 20,000 on freMTPL2sev, showing the blue log-normal body peaking near small claims, a small upward step at the dashed threshold 20,000, and the orange generalized Pareto tail extending to 60,000.

Fitted density for a 45-year-old driver from `Splice(LogNormalLS,
GeneralizedParetoLSS, split)` at threshold 20,000 (log density scale). The row's
exceedance probability is 0.692%, its body mean is 1,643.01 (scale 1.081), and
its tail has scale 20,348.86 and shape 0.733. At the threshold, the density
steps from $3.14 \times 10^{-7}$ (body left limit) to $3.40 \times 10^{-7}$
(tail right limit, ratio 1.082).
```

```{figure} ../images/row-law/row_mean_excess.png
:name: fig-row-law-row-mean-excess
:alt: Fitted mean excess curve of a 45-year-old driver from a Splice at threshold 20,000, rising smoothly in blue across the body to 76,350 at 20,000 and continuing as a straight orange line above 20,000 to 186,432 at 60,000.

Fitted mean excess for the same 45-year-old driver. Starting from the row's
unconditional mean (2,239.16 at 0), the expected excess rises continuously
across the threshold (76,349.87 at 20,000) into the generalized Pareto tail's
straight line with slope $\xi / (1 - \xi) = 2.752$ (reaching 131,390.80 at
40,000 and 186,431.74 at 60,000).
```

Families without a continuous scalar density — `TweedieLSS` (point mass at
zero), `NegativeBinomialLS` and `PoissonLS` (counts), `ZIP`,
`ZINB`, `ZIT` and `Hurdle` (a chance of zero), `DirichletLSS` (shares) and `MultinomialLSS`
(named classes) — refuse
`predict_pdf`, `predict_mean_excess`, `distribution_curve` and
`plot_distribution` with a `NotImplementedError` pointing to `predict_cdf()`
(where available) or `predict_parameters()`. `distribution_curve` and
`plot_distribution` require a single-row frame such as `X.iloc[[0]]`.

**Oracles.** `scipy.stats.genpareto(c=shape, scale=scale)`; gamlss `GP` with
`mu = scale/shape`, `sigma = 1/shape`.

## Tweedie mean–dispersion–power model

`TweedieLSS` has response support `[0, ∞)`, including a point mass at zero. Its
parameters — and `SuperLSS` keywords — are `mean`, `dispersion` and `power`;
its family helpers are `mu`, `phi` and `p`:

```python
from superglm import LambdaPolicy, SuperLSS, TweedieLSS, s

estimate = LambdaPolicy.estimate()
model = SuperLSS(
    TweedieLSS(power_lower=1.08, power_upper=1.92),
    mean=[s("DrivAge", kind="cr", k=10, lambda_policy=estimate)],
    dispersion=[s("DrivAge", kind="cr", k=8, lambda_policy=estimate)],
    power=[s("DrivAge", kind="cr", k=8, lambda_policy=estimate)],
).fit_reml(
    train_df,
    y_train,
    lambdas={
        "mean:DrivAge#wiggle": 1.0,
        "dispersion:DrivAge#wiggle": 1.0,
        "power:DrivAge#wiggle": 1.0,
    },
    max_reml_iter=120,
    reml_tol=1.0e-4,
    max_log_step=1.0,
    practical_reml=False,
)

parameters = model.predict_parameters(holdout_df)
```

`parameters` has columns `mean`, `dispersion`, and `power`; `predict()` returns
the conditional mean. Construction helpers map `mu` to `mean`, `phi` to
`dispersion`, and `p` to `power`. Offsets, prediction columns, fitted results,
smoothing keys, and serialized parameter identities keep the canonical names
`mean`, `dispersion`, and `power`.

The configured power walls are part of the fitted family
and artifact. They must satisfy `1 < power_lower < power_upper < 2`, and the
power link keeps fitted values strictly inside those walls.

Both fixed smoothing parameters and automatic smoothing support dense or grouped
discrete execution with observed coefficient curvature. `TweedieLSS` has no
Fisher information; when the observed curvature at the end of a fit is not a
proper maximum, the fit uses the nearest positive semidefinite curvature
instead and warns (see "Curvature choice").

The example sets the outer iteration policy explicitly for reproducibility.
Always inspect reported convergence, the terminal residual, and curvature
provenance before relying on a fitted distributional model.

Prior precision is the default weight semantics: a row weight `w` acts through
Tweedie dispersion divided by `w`; it is not a row count. With explicit
`weight_semantics="frequency"`, integer weights instead reproduce the complete
normalized row law and learned geometry of literal replication.

**Functionals.** `predict_cdf(X, y)` and `predict_quantile(X, p)` evaluate the
unit compound Poisson–gamma law, including its atom at zero. Weight-aware
residual, scoring and posterior APIs use the separate prior-weighted CDF and
quantile when prior weights change the row law. The Poisson sum has a
20,000-order safety cap. At that cap the evaluator checks the actual omitted
tail mass and continues only when it is at most 10⁻¹²; an uncertified tail is
refused with the mass in the error. `TweedieLSS` does not currently certify
expected shortfall.

## Gaussian parameterization and scale floor

For response $y_i$,

$$
y_i \mid x_i \sim N(\mu_i, \sigma_i^2), \qquad
\mu_i = \eta_{\mu i}, \qquad
\sigma_i = b + \exp(\eta_{\sigma i}).
$$

`GaussianLS(scale_floor=b)` serializes `b` as family configuration. The floor is
part of the model, not a post-fit clip. Consequently,

$$
\frac{\partial \sigma}{\partial \eta_\sigma}
= \frac{\partial^2 \sigma}{\partial \eta_\sigma^2}
= \exp(\eta_\sigma)
= \sigma-b.
$$

A scale coefficient therefore acts on $\log(\sigma-b)$. For example, a
coefficient of `-0.07` means a one-unit increase multiplies the excess scale
$\sigma-b$ by $\exp(-0.07)$, about `0.932`. It does not directly subtract
`0.07` from standard deviation.

## Weights and offsets

`weight_semantics` declares what a `sample_weight` entry says about a row, on the
same contract the scalar path uses. Under `"prior"` — the default on `SuperLSS`
— a weight enters the row's own distribution as an EDM precision (Gaussian
variance and Gamma dispersion divide by `w`, while an NB2 rate row obeys
`wY ~ NB2(wμ, wθ)`, and `StudentTLSS` divides its scale by `sqrt(w)` for known
relative precision, which is not the law of an average of `w` Student-t readings). Under `"frequency"` — the default on `Splice` — an exact
integer weight repeats the complete normalized unit row law `w` times. Under
`"case"`, a nonnegative real weight enters the weighted log-likelihood
$\sum w_i \log f_{\text{unit}}(y_i \mid \theta_i)$ on the unit single-observation
row law without requiring integer counts or reproductive EDM closure.

The declaration decides one thing beyond bookkeeping: whether learned geometry —
spline knot placement, discretized-bin geometry — follows weight mass or physical
rows. Frequency weights are replication mass, so geometry follows them. Prior
and case weights each correspond to one physical observation per row, so under
both contracts geometry follows the positive-weight physical rows instead, which
is the geometry unweighted rows would have produced. Knot strategies that read
the weight (`quantile_rows`, `quantile_tempered`) move under the declaration;
`uniform` and plain `quantile` do not depend on it.

Scores follow the same declaration. Prior weights change each row's predictive
law, while score comparisons average over retained physical rows. Frequency
weights leave the row law at unit weight and contribute literal replication
mass to log score, CRPS, threshold-weighted CRPS, Murphy curves, paired standard
errors and default Murphy thresholds. Case weights leave the row law at unit
weight, weight per-row scores and averages by `w_i`, and compute paired standard
errors with the scale-invariant HC1 sandwich over the physical rows. Zero-weight
rows are omitted. Candidates with different declarations may be compared only
when every retained weight is exactly one.

Declare offsets on the predictor to which they belong. Column names are read
from the fitting frame; numeric arrays align with its original rows. A list of
columns or a list of numeric arrays adds its contributions on the link scale:

```python
from superglm import GaussianLS, SuperLSS, offset

model = SuperLSS(
    GaussianLS(),
    location=["age", offset(["baseline_location", "location_adjustment"])],
    scale=[offset([scale_offset, scale_adjustment])],
).fit(X_train, y_train, sample_weight=case_weights)
```

Offsets are fixed contributions, with coefficient one; they are not fitted
terms or weights. `SuperLSS.fit` and `fit_reml` have no `offsets` argument.
Prediction-time `offsets={parameter: new_row_values}` remains available for
new rows. See [predictor offsets](specify-distributional-offsets.md) for alignment,
replay and prediction details. `SuperGLM` keeps its separate API.

## Truncated and censored rows

Some rows are only part of an observation. The main use is the large-loss
model (see "Large-loss model: body plus tail" under `GeneralizedParetoLSS`):
its body is censored or truncated at the threshold, and its tail is censored
where policy limits cap claims. `fit` and `fit_reml` take two optional
arguments:

- `censored=`: the row's recorded response is a bound, not the claim itself.
  `True` (or `"right"`) means the claim was strictly greater than the recorded value: a
  claim capped at the threshold, or settled at its policy limit. `"left"`
  means it was at most the recorded value. Pass one entry per row; `False` or
  `"none"` marks a complete row, and a missing entry (`None`, NaN or `pd.NA`)
  is refused rather than read as complete. Record the capped value itself,
  for example `np.minimum(loss, u)` with `censored=loss > u`. A censored row
  contributes the probability beyond its recorded value.
- `truncation=(lower, upper)`: the row could only have been recorded inside
  `lower < Y <= upper`. Each side is `None`, one number, or one number per row. The
  split method's body is `truncation=(None, u)`. A deductible is
  `truncation=(d, None)` only when claims under it never reach the data; if
  they are recorded at their ground-up amount, no bound is needed. A
  truncated row contributes its density divided by the probability of its
  window.

```python
import numpy as np
from superglm import LogNormalLS, SuperLSS, s

capped_at_u = SuperLSS(LogNormalLS(), mean=[s("age")])
capped_at_u.fit_reml(X, np.minimum(loss, u), censored=loss > u)

below_u = SuperLSS(LogNormalLS(), mean=[s("age")])
below_u.fit_reml(X_small, y_small, truncation=(None, u))
```

The fit estimates the uncut law, so `predict`, `predict_cdf` and
`predict_quantile` describe it, not the law inside the bounds: after a body
fit censored or truncated at `u`, `predict` is the mean of the uncut law. A
response outside its truncation window is refused, as is a censored row whose
window leaves nothing beyond its recorded value; the error names the first
such row. Bounds that touch no row leave the fit an ordinary complete one.

For continuous families with CDF/quantile support, diagnostics read the same bounds. `residual_set`, `residuals`, `check`,
`check_2d`, `scores` and the diagnostic plots take `truncation=` and
`censored=`: a truncated row's PIT is read inside its window, and a censored
row's is drawn at random beyond its bound, so a well-fitted model's PIT is
uniform again. `scores` gives the log score of a bounded row; the CRPS scores
are for complete rows and refuse bounded ones, so ask for
`scores(..., which=("log",))`. `actual_expected` and `calibration`
read every row as complete. `compare` accepts `truncation=` and `censored=` for
two `SuperLSS` models and compares their bounded log scores, as in
`sg.compare(a, b, X, y, censored=...)`. Each of these warns when a model fitted
with bounds is called without them. `cross_validate` accepts `truncation=` and
`censored=` for `SuperLSS` too, and refuses a model fitted with bounds unless
bounds are supplied (pass `truncation=(None, None)` for complete rows); see
[Cross-validate censored or truncated rows](check-a-distributional-fit.md#cross-validate-censored-or-truncated-rows).

`BetaLSS`, `GammaMixtureLSS`, `PoissonLS`, `ZIP`, `ZINB`, `ZIT` and `Hurdle` accept complete observations only. The fifteen
other scalar families take these bounds, including `NegativeBinomialLS`,
`TweedieLSS`, both two-piece families, `LomaxLSS` and `LogLogisticLSS`. Each
supplies core likelihood, score and Hessian channels, including the combined
censoring numerator and truncation denominator. General interval censoring is
not supported. Dirichlet compositions and multinomial class responses accept complete observations only.

The [family capability table](../api/distributional/families.md#observation-and-weight-support)
lists optional bounded directions. NB, Tweedie and both two-piece families
explicitly decline analytic bounded third/fourth directions; the smoothing
endgame uses its existing numerical fallback. `outer="efs"` needs neither.
Bounded Fisher information is unavailable for every scalar family.

Atoms and count endpoints matter: a zero lower bound excludes the NB/Tweedie
zero atom, left censoring at zero includes it, and right censoring at zero
excludes it. Prior NB rates use represented binary64 `k/w` endpoints; censor
limits need not themselves be lattice points. Positive continuous laws accept
right-censor limits at or below zero, while exact responses retain their own
support validation. Bounds are validated before clipping to support.

Residuals of bounded rows are refused for the two families with point masses,
`NegativeBinomialLS` and `TweedieLSS`. Their bounded log scores are available;
a probability
window capability alone does not promise PIT, QQ, worm or CRPS diagnostics.
Numerically unresolved finite-probability trials may exhaust a range or work
limit and be declined. This is different from a data-impossible empty event;
public window queries report numerical refusal instead of returning zero.

A window that keeps only a small share of the law, such as a body truncated
above at its own 5% point, says little about the law beyond the bound: the fit
can be correct and still have a very wide mean. Check the mean's standard
error before reading `predict()` on such a fit. `GeneralizedGammaLSS` takes
frequency weights with bounds, as it does without them, and still refuses
non-unit prior weights.
`coefficient_curvature="fisher"` is refused for these rows, because expected
information describes complete rows.

## Separated cells

A categorical level that carries exposure but whose responses all sit on the
response boundary (every burn cost zero for Tweedie, every count zero for
NB2) has no finite effect: the likelihood keeps increasing as the level's
predictor walks to infinity. `separation="warn"` (the default)
scans every `Categorical`, `CategoricalInteraction`, `OrderedCategorical`
`specials=`, `Numeric` term whose off-boundary responses all sit at one value
with other rows on one side (such as a flag or start year), and per-level
numeric slope on every escaping predictor (mean and dispersion for `TweedieLSS`;
mean and theta for `NegativeBinomialLS`). It warns with remedies (no cap: group
a level, use `RandomEffect` in the mean, or drop a numeric column). Unlike
`SuperGLM.fit_reml()`, `SuperLSS` holds only spline-by-factor curves and leaves
other separated rows in the fit, so they can move other predictions; affected
numeric (and coupled intercept) standard errors are blank in `summary()`, and
values past a separated number's claim-bearing value clamp to it across
`predict()`, `predict_link()`, `predict_cdf()`, quantiles, rating tables and
saved models (hand-editing clears the notice and stop). `"error"` refuses
levels, cells, specials and single numbers; `"ignore"` disables the scan, held
curves, clamping and held draws. Without an intercept, a number is flagged only
when its off-boundary responses sit at `0`. `GaussianLS` and `GammaLS`
have no reachable boundary and are never scanned for it.

Count hurdles have a second separation case. In `Hurdle(PoissonLS())` and
`Hurdle(NegativeBinomialLS())` under their default `parametrisation="base"`,
the untruncated count law's `mean` has no finite estimate in any group whose
positive counts are all `1`. Unless constrained by a fit-time rule, that `mean`
approaches `0` and every predicted positive count equals `1`.
`separation="warn"` names affected categorical levels, crossed cells,
`OrderedCategorical` `specials=` and two-value `Numeric` terms (such as `0`/`1`
indicators, with the same no-intercept rule) once; `"error"` refuses the fit
and `"ignore"` skips the scan. Predictions remain valid, and prediction
intervals reflect uncertainty in the zero probability. To obtain a finite
estimate, group affected levels with neighbours (`collapse_levels` or
`Categorical(grouping=...)`) or fit the term as a `RandomEffect`. If an
affected level is the reference level, choose another reference with `base=`
(otherwise no level of that factor has a finite estimate).

Censoring has the same failure. A level whose rows are all censored on the
same side, such as a policy type whose every claim was paid at its limit, has
only a bound on its response, so its effect walks to infinity along any
predictor that moves every such bound probability one way: the location or
mean of `GaussianLS`, `StudentTLSS`, `SHASHLSS`, `BoxCoxTLSS`, `LogNormalLS`, `GammaLS`, `GeneralizedGammaLSS`, `GB2LSS`,
`TweedieLSS`, `NegativeBinomialLS` and the two-piece families, the scale of
`LomaxLSS` and `LogLogisticLSS`, and both predictors of
`GeneralizedParetoLSS`. A fit with censored rows scans the same terms (`Categorical`,
`CategoricalInteraction`, `OrderedCategorical` `specials=` and two-value
`Numeric` terms, with the same rule when there is no intercept) on those
predictors for such levels, values and cells, under
the same `separation` policy. When every row is censored on the
same side, as with `censored=True` for all rows, the predictor's intercept has
no finite estimate either, and the scan reports the predictor itself. The scale
of `GaussianLS`, `StudentTLSS`, `SHASHLSS` and `LogNormalLS` is scanned only on its default floored log
link: given another link, such as `link="logit"`, it is not scanned, because a
bounded link can stop short of the limit the scale runs to and leave the level
a finite estimate. The other predictors are scanned on their default link and
on the identity, log, logit, probit, cloglog and cauchit links: a censored
row's probability moves one way along them, and these links reach the end of
their range only as the predictor runs off. A link that reaches an end at a
finite value, such as `link="sqrt"`, whose mean `eta**2` stops at 0, can give
the level its estimate there, so it is not scanned.

The scan reads only what the data decide before the fit:
- A generalized Pareto row with an upper truncation bound anchors its level
  along the shape, since its conditional probability can peak at a finite
  shape. Along the scale it does not, so the scale is still scanned.
- A `StudentTLSS` row censored inside a truncation bound on the same side
  retains a finite mean, because far from the mean its density flattens across
  the window; only open-sided censored rows are scanned on `mean`.
- The scale predictor of `GaussianLS`, `StudentTLSS`, `SHASHLSS` or `LogNormalLS` is scanned where every
  censored row's scale runs off:
  - In the mean form of `LogNormalLS`, a left-censored level with no lower
    truncation bound.
  - In `GaussianLS`, `StudentTLSS`, `SHASHLSS` and the location form of `LogNormalLS`, a level
    right-censored above a lower truncation bound with no upper one, such as
    claims at their limit above a deductible, and the mirror case.
  - Any finite truncation bound counts here, however far away. Pass `None` or
    `inf` for a side with no bound, not a sentinel such as `-1e200`: the fit
    reads a sentinel as no bound, but the scan reads it as a bound.
- Elsewhere a scale level of those two families censored on one side may or
  may not have a finite estimate, and only the fit decides which, with no
  warning. Without truncation bounds, for `GaussianLS` and the location form of
  `LogNormalLS` a right-censored level has one only when its fitted location
  lies below at least one of its limits and above their average, both read on
  the log scale for `LogNormalLS` (mirrored for left-censored rows), so with
  one shared limit it has none. In the mean form it has one when its fitted
  mean is below at least one of its limits, and none when the mean is above all
  of them.
- Truncation bounds change both rules. A bound on the same side as the
  censoring can give a level an estimate it would otherwise lack, and a bound
  on the far side only, as in the scanned cases above, takes it away.
- The scale of `GammaLS` (its coefficient of variation) is not scanned. At a
  fixed mean, a right-censored claim's probability rises as the scale shrinks
  when its limit is below the mean, and peaks at a finite scale when the limit
  is above it, so whether a level censored on one side has a finite scale
  depends on its fitted mean.
- The scale and shape of `GeneralizedGammaLSS`, `GB2LSS`'s scale, shape and tail, `SHASHLSS`'s skew and tail, and `BoxCoxTLSS`'s scale, power and df are not scanned. Where a
  censored claim's probability runs along either depends on the fitted
  location and on the other one.

The ordered levels of an `OrderedCategorical` smooth and a normal or log-normal
scale on a link other than its default are not scanned. On a sqrt or power link
only the censoring
side that walks to an end the link reaches as its predictor runs off is
scanned: right-censored rows under sqrt or a positive power, left-censored
rows under a negative power. Predictors of a custom family on those links are
not scanned. The scan does not cover all separation patterns, and
`fit.curvature_indefinite` is a curvature diagnostic, not a separation detector.
The absence of either warning does not rule out separation.

## Fixed penalties and EFS

`fit()` performs a fixed-smoothing-parameter fit. Fully qualified names prevent
terms on different predictors from colliding:

```python
model.fit(
    X_train,
    y_train,
    lambdas={
        "location:DrivAge#wiggle": 0.4,
        "location:VehAge#wiggle": 0.7,
        "scale:DrivAge#wiggle": 1.2,
    },
)
```

A `LambdaPolicy.fixed(value)` on a feature is authoritative and need not be
duplicated in `lambdas`. Every other penalty component needs a supplied value for
`fit()`.

### How smoothing parameters are chosen

`fit_reml()` estimates every component whose policy is `LambdaPolicy.estimate()`
by minimising the negative Laplace-approximate marginal likelihood (LAML) in
log λ over a box. By default (`max_lambda=None`) each component's box is
`[1e-6, 1e10]` times its term's information unit (the mean expected information
per row of that term's parameter at the start, rounded to a power of two), with
the upper limit never below `1e10`, so rescaling the response or the weights
moves the optimum and the relative limits together. A
number for `max_lambda` gives the absolute box `[1e-6, max_lambda]`. A fit whose
search still points past a bound warns and names the term. `outer="efs"` uses the generalised
Fellner–Schall fixed-point iteration alone, safeguarded by objective
backtracking. The default, `outer="efs+finish"`, runs that iteration until the
objective and fitted parameters stop moving, then finishes with the Newton
endgame described below, at a tenth of `reml_tol` and for at most 16 iterations
(that 16-iteration cap is lifted whenever the search also steps an unpenalised
size, tail shape, Tweedie power, extra-zero probability or scale, described
next). A finish that cannot reach a stationary point leaves the fit at its
plateau. In families with smooth curvature (all built-in families except the
two-piece ones), any unpenalised column of a size, tail shape, GB2 tail, SHASHLSS scale/skew/tail, BoxCoxTLSS power/df, beta precision, Tweedie power,
untied extra-zero probability, standard deviation, coefficient of variation or
dispersion is estimated alongside the smoothing parameters on the same LAML
criterion, with its rows and columns left out of the Laplace determinant
(Wood, Pya and Säfken 2016, sec. 3.3), even when there is nothing to smooth.
For scale parameters this accounts for the degrees of freedom used by the mean:
a Gaussian model with a single `scale` gives `scale**2 = RSS / (n - p)` without
smooths and `RSS / (n - edf)` with smooths, as in R's `lm` and mgcv's
`gaussian()`, whereas mgcv's `gaulss` and `gammals` give `RSS / n`. Default
mean-parametrised `GeneralizedGammaLSS()` and `GB2LSS()` are the exceptions: their `scale` stays
on the penalised log-likelihood (understating spread beside groups with few
rows), because a finite mean exists only inside a shape- and scale-dependent
region (`scale * |shape| < 1` at negative `shape` for `GeneralizedGammaLSS()`,
and `scale * (sqrt(shape^2 + 2 * tail) - shape) < 2` for `GB2LSS()`) and an
inner fit at a held scale may have no solution; both with
`parametrisation="location"` use the LAML scale.
Penalised terms inside a scale — smooth curves and random effects — are
estimated inside the inner fits rather than held out, so a random effect inside
a scale has the maximum-likelihood variance, `(K - 1) / K` of REML's for `K`
levels. `fit()` estimates all of these coefficients from the penalised
log-likelihood instead, so refitting at `fit_reml()`'s smoothing parameters
gives a slightly different estimate.
Set `outer="efs+newton"` for a
two-stage search with a shorter warm-up, which hands over on any Fellner–Schall
stop:

1. **Warm-up.** The generalised Fellner–Schall (EFS) fixed-point iteration of
   Wood and Fasiolo (2017), safeguarded by objective backtracking, moves λ from
   its start while its steps are large. It hands over once its largest accepted
   step falls to 0.5 in log λ, or after ten iterations, whichever comes first.
   An interior practical plateau shortens this warm-up. A sustained outward
   plateau can finish practically before the handoff, under the evidence checks
   described below.
2. **Endgame.** Newton using the full LAML gradient and Hessian formulas in log λ,
   the construction of Wood, Pya and Säfken (2016): the implicit derivative of
   the coefficient mode through the observed penalised Hessian, the derivative
   of `log|H|` through the third derivatives of the row log-likelihood, and
   the Hessian through its fourth derivatives. Every built-in family supplies
   both analytically; a family or link without them, or a two-piece row on its
   kink, falls back to finite differences of the packed row curvature, and
   each carries a certificate. An indefinite Hessian is replaced by its
   absolute-eigenvalue modification (Gill, Murray and Wright 1981, as Wood 2008
   applies it), so only its indefinite directions change, and the next step
   forms the exact Hessian again; the step is capped at `max_log_step`
   and accepted by Armijo backtracking; a term whose diagonal is not more than
   ten times the Hessian's certificate (a concave term among them) steps by
   damped BFGS on its own, while the others keep the Newton step on theirs
   (Wood, Pya and Säfken 2016, §3.1 steps 4(b) and 4(e)); when that step's
   line search fails, the full BFGS step is tried from the same point. The search stops at a stationary point of the box-constrained
   problem: the largest projected gradient component below
   `reml_tol * (1 + |LAML|)`, the objective change below the same bar, and the
   estimated remaining quadratic improvement below the same bar. Under
   `outer="efs+stationary"` it also forms the exact Hessian there, and goes on
   if that is not positive definite on the terms still free to move.

`outer="efs"` runs the warm-up alone until its own stop. That stop asks for
the fixed-point residual below `reml_tol` without scaling it by the objective,
so it is much stricter than the endgame's bar, and the plateau stop is off
while any term sits at `max_lambda`. On fits where some terms are not needed,
so that their λ climb to the cap, it often runs to `max_reml_iter`, and the
terms it leaves at the cap can change with rounding. The default finish stops
such fits at a stationary point once they reach a plateau, usually in far fewer
iterations. A fit that stops some other way first, such as with a term whose
λ wants to pass the cap, keeps that stop. `outer="efs+newton"` also takes those
fits to the endgame, at a cost in fit time that depends on the model: on some
fits it is faster than the warm-up alone, on others slower.

`TwoPieceNormalLSS` and `TwoPieceLogNormalLSS` also default to
`outer="efs+finish"`. Their row curvature jumps where the two pieces meet, so
the LAML score can jump whenever an observation crosses the join, whereas
Newton's quadratic model assumes a smooth objective (Wood, Pya and Säfken
2016). When a search with a finish stops at such a jump, it reports
`objective_rejected` with `converged=False` and the warning notes the possible
curvature jump. Another start can converge to materially different curves, so
refit from another `initial_lambda` and compare before relying on the fit; a
lower `reml_diagnostics()["objective"]` is not proof of a better model if a
shape parameter sits at its limit.

Here, `smoothing_certified_` reports the existing numerical stationarity
contract in log smoothing parameters, together with converged coefficient fits
and accepted curvature authority. For differenced derivatives, the reported
certificates propagate refinement indicators; they are not complete error
enclosures for the exact profiled gradient, coefficient-mode error and linear
solves. Passing these checks is not a proof of a local or global LAML minimum
or a bound on coefficient error. The objective-scaled stopping bar depends on
the objective convention: adding a constant changes that bar without changing
the gradient or optimum.

The [C3 stress evidence](https://github.com/StrudelDoodleS/superglm/blob/master/notes/research/2026-09-c3-stress-evidence.md) reproduces
the original correlated Tweedie and GPD failures, records the strict Newton
settings that pass these checks, and reports across-start sensitivity and the
limits of independent references.

To compare a practical fit with a stricter smoothing search, set both options:

```python
model.fit_reml(X_train, y_train, outer="efs+newton", practical_reml=False)
print(model.smoothing_convergence_reason_)
print(model.smoothing_certified_)
model.diagnose()
```

Selecting `outer="efs+newton"` alone still permits the outward practical stop
described above. Disabling practical stopping requests stronger completion
checks; it does not guarantee that the fit will pass them. Inspect the returned
reason and diagnostics, including iteration limits and unresolved derivatives.
When assessing inference, compare predictions and their standard errors on the
same rows. A small change in LAML alone does not bound their change, and a norm
of the coefficient-covariance difference is not a percentage error in every
prediction interval. The [completion comparison](https://github.com/StrudelDoodleS/superglm/blob/master/benchmarks/lss_newton_completion.md)
records examples where stricter search helps and where it remains unresolved.

Under `outer="efs+newton"`, if fresh LAML gradients become unavailable after an
accepted endgame fit, the solver retains that fit and resumes EFS for the
remaining outer iterations, with further Newton handoffs disabled. Under the
default, a finish whose gradients become unavailable leaves the fit at its plateau. Unavailable terminal derivative fields
are cleared. A state already released beyond the configured upper bounds keeps
an explicit `derivative_unavailable` stop instead of being clipped into the EFS box.
Hessian-only failures retain the BFGS fallback.

With `outer="efs"`, `practical_reml=True` permits a sustained
objective-and-parameter plateau to stop the fit, and under the default it starts
the finish. `smoothing_convergence_reason_` reports how the search ended.
`stationary` is the endgame's converged stop; `practical_plateau` is a plateau
that stood; `lambda_change` and `objective_plateau` are the Fellner–Schall fixed
point's. `gradient_unresolved` carries evaluated gradient evidence whose
certificate cannot resolve stationarity. `derivative_unavailable` means fresh
derivative evaluation failed at a retained fit already released above the cap;
smoothing remains nonconverged. Available certificates are published in
`training_telemetry()`; unavailable derivatives are represented by `None`.

A component at `max_lambda` whose gradient still points outward beyond the bar
is assessed at the exact face: the endpoint LAML derivative at τ = 1/λ = 0
decides whether the optimum is infinite (the term is linear and becomes an
exact face, `exact_face_components_`, `converged=True`) or finite. A finite
verdict with the cap still under pressure starts a bracketed search on
dF/dτ between the cap and the conditioning limit (`1e14`, or `1e14` times the
information unit under the default box when that is larger); a root there
releases the component above `max_lambda` (`beyond_cap_components` on the
smoothing result) and the endgame resumes. A cap never certifies an infinite
optimum: without a root or an endpoint certificate the fit reports
`lambda_cap_unresolved`, and `smoothing_unresolved_upper_bound_` names the
component. A component at the cap whose gradient is within the bar is a
stationary point of the box and is reported as such.

A penalty heading for infinity is not walked to `max_lambda` a step at a time.
Once the Fellner–Schall evidence says its own working problem keeps improving
all the way to the cap, and no other penalty still proposes more than one log
unit, the search tries it at the cap once. The trial is kept only if the REML
score there is no worse and the evidence at the cap still points outward; a
penalty whose trial is refused takes ordinary steps from then on. A penalty the
trial puts on its cap is held there while the other penalties finish, so their
fits stay ordinary ones, and its exact face is assessed once, where they stop:
before the Newton steps of `"efs+finish"`, or at the practical plateau or the
fixed point of `"efs"`. A plateau reads one round's change, which a slow steady
drift keeps small, so while a search holds such a cap, or has a term on an
exact face, its plateau stands only if the REML score is also not on course to
fall further than the plateau's tolerance: with falls `d'` then `d` in its last
two rounds, by `d a / (1 - a)` at the rate `a = d / d'` (Aitken's estimate).
Otherwise the search goes on, to a later plateau, its fixed point or
`max_reml_iter`.

The Newton steps make the same trial for a penalty whose evidence first
qualifies there: the first point their line search tries has that penalty on
its cap, and a search about to stop tries it there before it does. They keep
it when the REML score is no worse, and their next exact gradient takes the
penalty back if it asks for a smaller value. Under
`"efs+newton"` and `"efs+stationary"` the exact gradient is taken with such a
penalty at its cap. A gradient in log λ is inside any bar that far out, whether
the optimum is infinite or only just beyond the cap, so when it leaves the
search stationary the exact-face check is made on the penalties a trial put
there. If the check supports the face the gradient is taken again on it and
the fit reports `stationary` with the term in `exact_face_components_`; if
not, the stationary fit stands with the penalty at its cap and the refused
check in the search history. Next to another penalty's cap no exact face can
be promoted, so there the exact gradient alone decides.
Only a penalty alone on its coefficients is tried this way, so a tensor
margin never is, and a search with `acceleration="multisecant"` makes no trial.
A history row lists the penalties it tried in `endpoint_components`; an
accepted row with `step_source="endpoint"` is a trial that was kept.

Every exact face is checked once more where the search stops, on the fit it
stopped on. If the other penalties have moved so that a term's endpoint
derivative is now negative, the term leaves its exact face and the search
carries on to the finite optimum. Only a check that cannot decide the sign
ends the fit, as `endpoint_revalidation_failed` with `converged=False`.

`smoothing_certified_` (`matched_certified`) is `True` only for a strict stop
off every bound. The terminal stop carries its own authority — the projected
gradient and every gradient certificate within the bar for `stationary`, the
Fellner–Schall residual within `reml_tol` otherwise — no curvature fallback
occurred, no endpoint assessment was refused, and no term ended on an exact
face, pushing against its cap or, after a `stationary` stop, resting on it. A
fit with a term on an exact face is therefore never certified, whatever its
endpoint evidence: read `exact_face_components_` beside the flag. When the Newton
endgame computes the exact Hessian of the LAML in log λ, it publishes that
matrix as `smoothing_hessian`, with its certificate, for smoothing-parameter
uncertainty. A stationary fit can stop before that Hessian pass; under
`outer="efs+stationary"`, only when no term is still free to move. If it retained
the authenticated training rows, corrected-covariance inference can replay the
Hessian once without mutating or republishing fit state; a compact fit without
a published Hessian gets the fixed covariance and a `ConvergenceWarning` saying
why.

With `practical_reml=True`, practical convergence requires small relative LAML
and fitted-parameter changes over the configured number of accepted updates
(default three). The rowwise parameter change from source `a` to candidate
`b` is `abs(b - a) / (1 + max(abs(a), abs(b)))`; all natural parameters
are checked, including scale and shape. The existing interior route also checks
the trend in smoothing steps.

An additional outward route permits lambda to keep growing when the fit is
insensitive to that growth. Every exempt coordinate must have fresh outward EFS
pressure, monotone accepted movement, and a total log-lambda increase of at least
one (a factor of `e`) within the window. Both individual and cumulative
objective/parameter changes must be small. Lower-bound pressure, oscillation,
and duplicate states or proposed movement beyond the cap cannot substitute for
actual accepted movement. Other
coordinates retain their ordinary trend or small-residual checks. Saved results
carry the full signed terminal EFS-step map so replay can check the same rules.

Under `outer="efs"` or `outer="efs+newton"`, this stop reports
`practical_plateau`, retains the finite fitted penalties and any upper-pressure
evidence, and leaves `matched_certified=False`. It is
observed practical stability, not an exact infinite-penalty face or an error
bound on inference. Tiny cap excursions retain the existing endpoint checks.
`practical_reml=False` keeps the strict stopping policy.

Under the default `outer="efs+finish"`, the fit runs the Newton finish here
instead, as it does at any other plateau, unless a penalty sits at its cap under
outward pressure, or its Fellner--Schall step would send it to infinity. It then
reports `stationary` if the finish reaches a stationary point, and
`practical_plateau` if the finish stalls. If the finish takes a climbing penalty
to its cap with the gradient still pointing outward, the fit reports
`lambda_cap_unresolved`, unless an exact face settles it. In the two excepted
cases the fit keeps the stop described above. When neither `initial_lambda` nor
`lambdas` is supplied and a search ends with unsettled coefficient fits,
`fit_reml()` retries once with penalised terms on spread parameters starting
1,000 times smoother (keeping a converged fit over an unconverged one, or the
second fit when both converge or neither does and it lowers the objective by
more than 0.01). Fits can remain
start-dependent: refit from different `initial_lambda` values and compare
`reml_diagnostics()["objective"]`, keeping the lower score (provided neither
fit warns about undetermined terms or has a shape parameter sitting at its
limit).

A Fellner--Schall step can also fail outright: the LAML rises at the full step
and at every shorter one. Under `efs` and `efs+finish` the fit stops there and
reports `objective_rejected` with `converged=False`; `efs+newton` runs its
Newton steps from that point. `efs+finish` makes one exception, for a search
holding a penalty at the cap a trial put it on. A penalty that walks to its cap
lowers the LAML a little every round, and on that fall the other penalties'
steps are accepted until the search reaches its plateau and the Newton finish.
The trial takes the whole fall at once, so the same steps can then fail. A step
that fails beside such a cap therefore runs the Newton finish, after the
exact-face check on the cap. The fit reports `stationary` if the finish reaches
a stationary point. If the finish stalls, the fit is the one the failed step
left and reports `objective_rejected` with `converged=False`.
Once the smoothing penalties have settled, a step of a held size, tail shape,
Tweedie power, extra-zero probability or scale can fail at every trial length
too; when that step predicted a LAML drop above the stopping bar set by
`reml_tol`, the fit stops with `objective_rejected` and `converged=False`.

While a penalty is held at its cap, a term that is not fitted in its penalty's
own coordinates (a spline subclass, or a spline whose rows do not identify its
unpenalized part) leaves the LAML undetermined by more than the tolerance a step
is tested against: about 1e-8 of the LAML at a cap of 1e10, against 1e-9. A
Fellner--Schall step whose LAML rises by less than that rounding is taken at its
full length: the LAML cannot say that it rose, and a shorter step chosen inside
rounding would differ between machines. A larger rise shortens or refuses the
step as before. A built-in spline fitted in its penalty's own coordinates, the
usual case, has an exact LAML at its cap, where every rise beyond the tolerance
shortens the step.

A search can also push a penalty to its cap long before any plateau. If the
exact-face check does not settle that penalty, `efs+finish` and `efs+newton` ask
the exact gradient next, so the fit reports `lambda_cap_unresolved` only if the
gradient leaves the penalty unresolved too. Plain `outer="efs"` has no exact
gradient. It holds that penalty at its cap while the other penalties finish,
then repeats the exact-face check where they stop, and reports
`lambda_cap_unresolved` only if that check does not settle it either. A penalty
held this way moves again as soon as the search wants a smaller value for it,
and a fit that runs out of rounds first reports `max_iterations` and still
names the held penalty in `smoothing_unresolved_upper_bound_`.

LAML takes every row as separate evidence. Where rows share noise within a
patient or machine, pass the grouping column as `cluster=` so `fit_reml()` does
not fit waves to the groups and reports standard errors that allow for the
shared noise; add a group random effect (`re("group")`) instead when you want
an estimated level for each group (see
[When rows belong together](../explanation/how-reml-chooses-smoothness.md#when-rows-belong-together)).

```python
model.fit_reml(X_train, y_train)

# The Fellner--Schall fixed-point route without the exact-LAML endgame:
efs_model.fit_reml(X_train, y_train, outer="efs", practical_reml=False)
```

The coefficient engine is established IRLS/PIRLS/Fisher–Newton: repeated
penalized weighted least-squares solves using the chosen joint curvature. The
outer EFS/LAML layer chooses smoothing parameters around those coefficient fits.
The engineering work is in normalized family laws and derivatives, weight and
carrier contracts, joint curvature, automatic smoothing, assembly, inference,
and certification. IRLS itself is old, standard machinery and is not an
originality claim.

## Prediction and inference

The complete joint covariance and effective degrees of freedom use one terminal
curvature source:

```python
import numpy as np
import pandas as pd

result = model.result_

coefficient_table = pd.DataFrame(
    {
        "estimate": pd.Series(model.coef_),
        "standard_error": np.sqrt(np.diag(model.covariance_)),
    },
)

print(result.total_effective_df)
print(dict(result.predictor_edf))
print(dict(result.intercept_edf))
print(dict(result.term_edf))
print(result.curvature_telemetry.to_dict())
```

The covariance is in the same qualified global coordinates as `model.coef_` and
retains location–scale cross-blocks. EDF is computed by solves from the joint
influence matrix, with predictor intercepts and qualified terms separately
attributed. Negative local EDF contributions, if present, are retained rather
than clipped.

Coefficient Wald calculations are possible from this state, but smooth-basis
coefficients are not usually the scientific estimand. Prefer parameter surfaces,
out-of-sample likelihood, interval calibration, and whole-term EDF when
interpreting smooth distributional models.

Distribution functions answer query points outside the response support. For a
positive continuous law, every finite threshold `y ≤ 0` has CDF zero; this does
not relax likelihood admission, which continues to enforce the family's
declared response support. Tweedie's CDF instead includes its atom at zero.

Expected shortfall is owned by `ExpectedShortfallFamily`, not synthesised by
generic quantile quadrature. The certified unit-law implementations are
`GaussianLS`, `GammaLS`, `LogNormalLS`, `GeneralizedGammaLSS`, `GB2LSS`,
`GeneralizedParetoLSS`, `LomaxLSS`, `SHASHLSS`, `GammaMixtureLSS`, `BetaLSS`, `StudentTLSS` and `BoxCoxTLSS`. Only Gaussian, Student-t and gamma also certify non-unit
prior-weighted expected shortfall. `TweedieLSS`, both two-piece families,
`NegativeBinomialLS`, `PoissonLS`, `ZIP`, `ZINB`, `ZIT`, `Hurdle` and `LogLogisticLSS` refuse it. Structural support does not promise that every
float64 tail is resolvable: Gamma, log-normal and generalized-gamma rows refuse
when their numerical tail certificate fails. Generalized-gamma location form
returns `+∞` when the first moment does not exist, while mean form rejects that
cell as outside its model. Named posterior intervals refuse a non-finite plug-in
value or any non-finite posterior draw rather than reducing it.

### Inference suite

`SuperLSS` carries checking, inference, and story-telling tools on top of the
fitted state. Parameter and term inference use the fitted coefficient state.
Quantile residuals, calibration, tail surfaces, predictive simulation, and
non-log scores additionally require a family implementing
`DistributionFunctionFamily`; methods refuse when that capability is absent.
Available tools include the six-panel diagnostic, binned checks and calibration
tables, per-parameter term effects with Wood (2013) tests and a summary table,
posterior bounds on derived quantities, risk curves, the tail spread
within predicted-mean bins, portfolio totals, and proper-score comparison between
candidates.

```python
r = model.residuals(X_holdout, y_holdout)          # randomised quantile residuals
figure = model.plot_diagnostics(X_holdout, y_holdout)
table = model.summary()                            # edf, statistic, p per (parameter, term)
effect = model.term_inference("scale", "x")        # bands on one term of one parameter
bounds = model.posterior_bounds(X_new, ("quantile", 0.99), level=0.9)
```

By default the suite holds smoothing parameters fixed. With
`covariance="corrected"`, it uses a trusted smoothing Hessian published by a
stationary fit or performs one authenticated, on-demand replay from retained
training rows. That replay is ephemeral. A fit that did not stop stationary is
corrected about its fitted smoothing parameters, with a warning. A fit saved
without its training rows and with no Hessian for its fitted point (a compact
fit that did not stop stationary has none, even if an earlier endgame published
one), or one whose terminal state cannot be authenticated, gets the fixed
covariance and a warning naming the cause. `summary()` then says
"corrected covariance unavailable: fixed shown" in the `note` of every row, and
`term_test()` carries the same text in its `note`.
A fit whose final curvature fell back is corrected with the curvature it used,
whether from its published Hessian or a replay, and warns that it did.
Term effects, plots and summaries validate their requested work before
resolving the covariance, and resolve it at most once per top-level call. The
simultaneous critical value is floored at the pointwise normal critical value,
so simulation cannot produce a narrower simultaneous band.

For robust standard errors by row or by cluster across all parameters jointly
(holding smoothing parameters fixed), call `model.sandwich_covariance()` or
`model.sandwich_covariance(cluster=...)` and pass the result as `covariance=`:

```python
import numpy as np
import pandas as pd

import superglm as sg

rng = np.random.default_rng(0)
n, n_sites = 1200, 60
site = rng.integers(0, n_sites, n)
df = pd.DataFrame({"x": rng.normal(size=n), "site": site})
y = rng.normal(1.0 + 0.4 * df["x"] + rng.normal(0, 0.3, n_sites)[site], np.exp(0.2 * df["x"]))

model = sg.SuperLSS(sg.GaussianLS(), location=["x"], scale=["x"]).fit(df, y)
robust = model.sandwich_covariance(cluster=df["site"])
model.summary(covariance=robust)
model.mean_interval(df.head(), covariance=robust)
```

Every inference reader accepts the result (`summary`, `term_inference`,
`term_test`, `predict_link`, `term_contributions`, `mean_interval`, `mean_curve`,
`posterior_draws`, `posterior_bounds`, `posterior_predictive`, `risk_curves` and
`plot`). Unpenalised blocks keep Wald tests when the cluster count allows;
penalised terms keep standard errors and bands without robust p-values. Clustered
covariance is unavailable when the model includes a `RandomEffect` or
`FactorSmooth` (row-level robust errors remain available), and cluster-robust
errors read too small with fewer than about 40 clusters.

Every builder returns a payload with a JSON-clean `to_json()`, and
`model.plot_data(kind, ...)` returns that dictionary directly.
[Checking a distributional fit](check-a-distributional-fit.md) walks the whole
suite in the order a review asks its questions, with a "how to read it" box per
figure and the papers each method comes from.

## Worked FreMTPL2 severity comparison

This example asks a concrete question: does policy information explain
conditional variation in claim severity after it has already entered the mean?
It aggregates multiple claim rows to one claimant policy, models
`log(total claim amount)`, and compares:

1. a conventional Gaussian location model with one constant scale; and
2. the same location predictor plus policy features in the scale predictor.

This is a severity example. Exposure is not used as a weight because the sample
is already conditional on a claimant policy.

```python
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import chi2, norm

from superglm import GaussianLS, SuperLSS

data_dir = Path("data")
frequency = pd.read_parquet(data_dir / "freMTPL2freq.parquet")
severity = pd.read_parquet(data_dir / "freMTPL2sev.parquet")

severity = severity.groupby("IDpol", as_index=False)["ClaimAmount"].sum()
data = severity.merge(frequency, on="IDpol", validate="one_to_one")
data["LogDensity"] = np.log1p(data["Density"])
data["LogClaimAmount"] = np.log(data["ClaimAmount"])

rng = np.random.default_rng(20260723)
order = rng.permutation(len(data))
train = data.iloc[order[:20_000]].copy()
holdout = data.iloc[order[20_000:]].copy()

columns = ["DrivAge", "VehAge", "BonusMalus", "LogDensity"]
for column in columns:
    centre = train[column].mean()
    scale = train[column].std()
    train[column] = (train[column] - centre) / scale
    holdout[column] = (holdout[column] - centre) / scale


def fit_candidate(scale_columns):
    return SuperLSS(
        GaussianLS(scale_floor=0.05),
        location=columns,
        scale=scale_columns,
    ).fit(
        train[columns],
        train["LogClaimAmount"].to_numpy(),
        retain_rows=False,
    )


constant_scale = fit_candidate([])
location_scale = fit_candidate(columns)


def holdout_metrics(fitted):
    predicted = fitted.predict_parameters(holdout[columns])
    y = holdout["LogClaimAmount"].to_numpy()
    z = (y - predicted["location"].to_numpy()) / predicted["scale"].to_numpy()
    nll = np.mean(
        np.log(predicted["scale"].to_numpy())
        + 0.5 * np.log(2.0 * np.pi)
        + 0.5 * z**2,
    )
    coverage_90 = np.mean(np.abs(z) <= norm.ppf(0.95))
    return float(nll), float(coverage_90)


likelihood_ratio = 2.0 * (
    location_scale.result_.log_likelihood
    - constant_scale.result_.log_likelihood
)
p_value = chi2.sf(likelihood_ratio, df=4)
```

Using the FreMTPL2 Parquet files fetched with `uv run python scripts/fetch_fremtpl.py --dest data/`,
the deterministic 20,000/4,944 split produced:

| Measure | Constant scale | Location–scale |
| --- | ---: | ---: |
| Holdout mean Gaussian NLL | 1.53048 | 1.52252 |
| Holdout nominal 90% interval coverage | 88.49% | 88.69% |
| Predicted scale, 1st percentile | 1.13492 | 0.89507 |
| Predicted scale, median | 1.13492 | 1.14083 |
| Predicted scale, 99th percentile | 1.13492 | 1.27924 |
| Training AIC | 61,831.92 | 61,622.56 |

This training AIC is computed by hand from the coefficient count; `SuperLSS` does
not print an AIC. With smooth terms it omits what choosing the smoothing cost, so
do not set it beside a `SuperGLM` AIC, which counts it.

The nested likelihood-ratio statistic is `217.35` on four added scale
coefficients (`p = 6.96e-46` under the ordinary model assumptions). The fitted
scale-link effects and joint observed-curvature standard errors were:

| Scale term | Estimate | Standard error | 95% interval |
| --- | ---: | ---: | ---: |
| `DrivAge` | -0.07223 | 0.00576 | [-0.08351, -0.06095] |
| `VehAge` | 0.00656 | 0.00543 | [-0.00407, 0.01720] |
| `BonusMalus` | -0.07761 | 0.00587 | [-0.08911, -0.06611] |
| `LogDensity` | 0.01073 | 0.00534 | [0.00027, 0.02120] |

On this standardized specification, older-driver and higher-bonus-malus rows
have lower conditional variation in log severity after controlling for the
location predictor. `VehAge` has no clear scale effect in this linear
specification. These are associations, not causal effects.

The terminal inference used observed curvature, rank `10/10`, condition estimate
`2.20`, and zero fallback. The holdout log score improves and the model discovers
material scale variation, but nominal coverage remains below 90%. That is useful
model-risk evidence: location–scale structure helps, while a Gaussian model on
log severity still does not fully describe the tail.

This worked example is descriptive, not release-certification evidence. Its
ordinary Wald and likelihood-ratio calculations assume independent policy rows
and an adequate Gaussian log-severity likelihood. Model specification was
explored on this dataset, so the displayed `p` value must not be presented as a
preregistered confirmatory result.

## Discrete fitting

Set `discrete=True, n_bins=256` on `SuperLSS` to compile marginal spline designs
and use bounded row chunks for joint fitting. This route assembles the coupled
observed Hessian, including signed cross-predictor blocks, through the existing
grouped design machinery. It supports observed-only `TweedieLSS`; requesting
Fisher curvature requires the family's expected-information capability, which
`TweedieLSS` lacks.

```python
from superglm import GaussianLS, SuperLSS, s

model = SuperLSS(
    GaussianLS(),
    location=[s("DrivAge", kind="cr", k=10)],
    scale=[s("DrivAge", kind="cr", k=8)],
    discrete=True,
    n_bins=256,
)
model.fit_reml(train_df, y_train, outer="efs+newton")
print(model.training_telemetry().execution_backend_identifier)
print(model.smoothing_convergence_reason_)
```

The automatic chunk size limits row scratch space. Smoothing gradients,
Hessians, stationarity checks and smoothing-uncertainty replay expand bounded
row blocks instead of retaining full observation-by-coefficient designs.
Conditional inference still uses the joint coefficient covariance. Prediction
on new data evaluates the learned spline functions at the supplied covariates.

Two comparisons answer different questions. Expanding the same compiled
discrete design and comparing its algebra with grouped execution tests exact
representation equivalence, subject to floating-point error. When a covariate
has more unique values than `n_bins`, bin centers change its training design.
Compare held-out predictions and uncertainty with a finer grid and with the
continuous fit to assess that approximation. This grid sensitivity is not
bounded by a machine-epsilon coefficient tolerance.

Discrete execution retains row likelihood work and dense coefficient-space
factors; it is not an out-of-core or sparse-factor solver. Smoothing history
keeps every fit's coefficients, score, rank and endpoint evidence, but releases
obsolete `eta` and `theta` arrays, and the penalty and curvature matrices of
every fit but the terminal one, during optimization. The terminal fit and recent
plateau checks retain real rows. For debugging, pass
`retain_history_rows=True` to `fit_reml`, or set it on
`DistributionalEFSConfig`, to keep every historical fit's arrays. The separate
`retain_rows` option controls final row diagnostics and defaults to `True`;
setting `retain_rows=False` also clears the per-row `eta` and `theta` arrays
from the terminal fit and recent plateau checks, unless
`retain_history_rows=True`. Rowless fits expose `eta=None`, `theta=None`, and
their original `row_shape`; a released matrix is `None` too. When using `dataclasses.replace` to give a solver result
new `eta` and `theta` arrays with a different shape, also pass
`row_shape=eta.shape`. Memory still grows with row count, predictor count and
coefficient-space history. Report complete-fit memory and actual backend
dispatch for the intended model. Practical plateaus,
strict stationarity, unresolved caps and curvature refusals retain the same
meaning on both execution routes.

## Curvature choice

The coefficient solve is Newton's method on the observed Hessian for
every family. `coefficient_curvature="fisher"` on `SuperLSS` asks for Fisher
scoring instead and is accepted only for a family that supplies expected
information. For complete rows, the built-ins except `TweedieLSS`,
`LogLogisticLSS`, `GB2LSS` and `GammaMixtureLSS` supply it; bounded scalar plans refuse it. A family
implementing that capability does not change the default solve. Under either
policy the accepted terminal point is re-examined with the penalized observed
Hessian `A + S`, restricted to the active coefficient subspace when needed. If
it is materially indefinite the solver retries with a tighter tolerance, then
falls back to penalized expected information `F + S` when the family supplies
it. Without usable expected information the fit is not refused: each row's
observed curvature is replaced by its nearest positive semidefinite matrix
(Wood and Fasiolo, 2017; Higham, 1988), the fit warns, and the warning is kept
in `result_.warnings`; telemetry then reports `actual_source` as
`"nearest_semidefinite"`. A `NegativeBinomialLS` fit that ends on Fisher
information warns the same way, converged or not, because 0.40 refused such
fits. The requested policy
is `training_telemetry().curvature_policy`;
the terminal source and any fallback are in `training_telemetry().curvature`
(`actual_source`, `fallback_count`, `matrix_kind`).

```python
from superglm import GammaLS, SuperLSS, s

mean = [s("DrivAge", kind="cr", k=10)]
newton = SuperLSS(GammaLS(), mean=mean)
scoring = SuperLSS(GammaLS(), mean=mean, coefficient_curvature="fisher")
```

## Derivative orders, and which families supply them

Each level of the fit asks the row log-likelihood for two more derivative
orders than the level below it, and there are only two levels, so the ladder
ends at four:

| Level | What is solved | Orders of the row log-likelihood |
|---|---|---|
| Coefficient solve at fixed λ (Newton) | the penalised mode `β̂(λ)` | 0, 1 and 2: value-only backtrack screens, then score and observed Hessian with every cross term included |
| Fellner–Schall fixed point (`outer="efs"`) | λ from `β̂(λ)` and `H` | 2 only: it reuses the Hessian and never differentiates it |
| LAML gradient in log λ (the Newton endgame's step direction, and the stationarity certificate) | `dV/dρ` through `dβ̂/dρ` | 3: the derivative of `H` along the direction the mode moves, which is the third derivative contracted with `X dβ̂/dρ` |
| LAML Hessian in log λ (the Newton endgame's step, and `smoothing_hessian`) | `d²V/dρ²` through `d²β̂/dρ²` | 4: the fourth derivative contracted with two such directions, plus the third contracted with `d²β̂/dρ²` |

The third order appears because the coefficient mode is itself a solution of
the inner problem: by the implicit function theorem its derivative in ρ is
`−(H + S)⁻¹ S_j λ_j β̂`, and differentiating `log|H + S|` along that path
differentiates `H`. The fourth appears the same way one level up. Nothing
needs a fifth: the outer problem is the last one, and its Newton step is the
most derivative-hungry thing anyone runs. Wood, Pya and Säfken (2016) is the
reference for the whole construction.

Every family supports orders 0, 1 and 2. Order 0 supplies likelihood values
without derivatives for inexpensive rejection of repeated backtracks; every
accepted point still receives a full order-2 evaluation. Wherever order 2 is
valid, order 0 must also be valid and return the same optimizing values and
carrier terms.
Built-in families supply orders 1 and 2 analytically as one fused row kernel
(`evaluate_natural`: log density, score and the packed cross-derivative
Hessian in its natural parameters, chained through the links by the solver).
Order 3 is optional (`PredictorCurvatureDirectionalFamily`, the directional
derivative of the packed curvature along a predictor direction); when a family
does not implement it the endgame differences the packed rows with a
four-point stencil per axis and carries a certificate. Order 4 is optional in
the same way (`PredictorCurvatureSecondDirectionalFamily`, the curvature's
second directional derivative from the row's fourth derivatives). Complete
built-in laws offer it within their numerical and regularity restrictions.
A family or observation plan without it, a link without a fourth inverse
derivative, or a two-piece row on its join falls back to second differences of
the packed rows.

The following table describes complete scalar observations. Bounded-plan
refusals and the log-logistic small-shape restriction are listed in the
[family reference](../api/distributional/families.md).

| Family | Row log-likelihood | Fused order-2 kernel | Analytic order 3 | Order 4 |
|---|---|---|---|---|
| `GaussianLS` | smooth to every order | yes | yes (built-in links only) | yes (built-in links only) |
| `GammaLS` | smooth to every order | yes | yes (built-in log links only) | yes (built-in log links only) |
| `NegativeBinomialLS` | smooth to every order in mean and size (log-gamma and its derivatives) | yes | yes (built-in log links only) | yes (built-in log links only) |
| `TweedieLSS` | smooth in mean, dispersion and power on `1 < p < 2` (Wright function series) | yes | yes | yes |
| `LogNormalLS` | smooth to every order | yes | yes (built-in links only) | yes (built-in links only) |
| `GeneralizedGammaLSS` | smooth to every order; `Q = 0` is removable and the kernel's series cover it | yes | yes | yes |
| `GB2LSS` | smooth to every order, and as `tail` goes to 0 | yes | yes | yes |
| `GeneralizedParetoLSS` | smooth to every order on `0 < ξ < 1` | yes | yes | yes |
| `LomaxLSS`, `LogLogisticLSS` | smooth on the interior of their density support | yes | within numerical admission | within numerical admission |
| `BetaLSS` | smooth to every order | yes | yes | yes |
| `GammaMixtureLSS` | smooth to every order | yes | yes | yes |
| `StudentTLSS` | smooth to every order | yes | yes | yes |
| `BoxCoxTLSS` | smooth except at `power = 0`, where `power` derivatives of order above `df` do not exist (smooth to every order with `heavy_tails=False`) | yes | within numerical admission | within numerical admission |
| `PoissonLS` | smooth to every order | yes | yes (log link only) | yes (log link only) |
| `ZIP`, `ZINB`, `ZIT`, `Hurdle` | as the base law, and smooth in the zero part | yes, composed from the base law's | where the base law has it and the zero link is `LogitLink` or `ZeroCloglogLink` (`Hurdle`'s `"cloglog"`), or default links on `mean`, `zero_level` and `zero_slope` with `tied=True` | the same |
| `SHASHLSS` | smooth to every order, including as `tail` approaches 0 | yes | yes | yes |
| `TwoPieceNormalLSS`, `TwoPieceLogNormalLSS` | `C¹` only: the curvature jumps at the mode `w = 0` | yes, away from the kink | yes away from the kink; a path through the kink is refused and differenced, because there the third derivative is a point mass | yes away from the kink, with a certificate near it; refused and differenced on it |

For the two-piece families a path through the kink takes the differenced
route with its certificate, which is the correct method there, not a
shortcut: the engine sees rows cross the kink and the
certificate reports when it cannot resolve the gradient (`gradient_unresolved`,
seen at small `n`). The same holds for any likelihood with a kink or a
boundary, the Laplace, quantile and Huber losses among them: they fit on the
Fellner–Schall route and are certified by differences, and no analytic
endgame exists for them. A family is a candidate for the analytic hook exactly
when its row log-likelihood is `C³` in every natural parameter over the whole
support the links can reach.

Two-piece rows close enough to the kink that one derivative step
(`derivative_step`, `1e-3` by default) along either direction or their sum
could carry them across it keep their analytic fourth derivatives,
but report a certificate scaled by the curvature jump there, so the endgame
trusts that Hessian no more than a differenced one.

## Telemetry and saving

`training_telemetry()` returns compact immutable fit metadata without requiring
retained training rows:

```python
telemetry = model.training_telemetry()
print(telemetry.curvature_policy)
print(telemetry.curvature.actual_source)
print(telemetry.rank, telemetry.converged)
print(telemetry.discrete, telemetry.n_bins)
```

Save the complete fitted revision with joblib:

```python
import joblib

joblib.dump(model, "severity.joblib")
restored = joblib.load("severity.joblib")
restored_parameters = restored.predict_parameters(scoring_data)
```

The file keeps the family configuration, links, compiled predictor state,
penalties, coefficients, joint covariance, EDF, convergence and fallback
telemetry, null model, and discrete configuration. It also keeps row-level
fit state, one value per training row:

- with the default `retain_rows=True`: the response, the likelihood weights,
  the offsets, and the fitted and null linear predictors and parameters
  (including those kept for the smoothing history's plateau checks);
- with any setting: each predictor's offsets and compiled design (each row's
  level code or bin index, plus the basis values of any curve fitted without
  `discrete=True`), which `summary()` reads.

It does not keep the training frame, so term-level reading methods on a
restored model take `X_train=`. Treat the file as you treat the training
data: `retain_rows=False` drops the first group, and no option drops the
second. A joblib file is a pickle: load it only from sources you trust.

`SuperLSS.to_bytes()` and `SuperLSS.from_bytes()` were removed. To convert a
file that `to_bytes()` wrote, open it with superglm 0.41 and save the model
again with `joblib.dump`.

### Diagnosing a fit

`diagnose()` explains solver and smoothing behaviour from the accepted fitted
revision without reading any training rows:

```python
report = model.diagnose()
print(report)  # compact: the work profile, then finding headlines
print(report.render(detail="full"))  # adds evidence, caveats, and limitations
payload = report.to_dict()  # plain JSON containers; report schema_version 2
```

The report leads with the fit's work profile (`report.profile`):

- rows, coefficients, and the wall time of the fit this object ran;
- the work done: smoothing rounds (iterations of the smoothing search),
  coefficient fits, coefficient-solver steps, and how many smoothing steps
  were rejected or shortened and retried;
- the time distribution over the recorded phases (setting up the terms,
  building the penalties, evaluating the likelihood, computing slopes and
  curvature, solving for coefficients, trying smaller smoothing steps, final
  standard errors and the comparison model, ...) with each phase's share of
  the fit and its call count; time the phases do not cover is reported as
  "Other (not timed separately)". A phase's time leaves out any phase that
  runs inside it, so the shares add up to the whole fit. The phase names in
  `report.profile.phases` are unchanged;
- one row per smoothing component: initial and final lambda, the rounds in
  which it moved, the share of rounds in which it moved the most, the rounds
  spent at the largest lambda allowed, the term's flexibility (its effective
  degrees of freedom), and its result: `finite` (settled), `fixed` (set by
  you), `upper_bound` (at the largest smoothing allowed), `unresolved_cap`
  (at the largest allowed, not resolved), or `exact_face` with the round that
  smoothed it to its limit and what was left (`linear_only`, a straight line
  for a plain cubic regression spline; `null_space_only`, the simplest shape
  its penalty allows; `fully_suppressed`, smoothed away completely; or
  `unresolved`).

The text report opens with one plain sentence on the result and the status
code beside it. Findings name a term as you wrote it, say what happened and
what it means for the numbers you read, and name the argument to change.
How the search went (one term moving most, a smoothing value rising every
round, shortened steps) is `info`; only findings that change a number you
read are `warning` or `error`.

Findings follow the profile, ranked as before. Phase timings are measurements
of this fit on this machine, not benchmark claims or per-feature attribution.
A model with no recorded fit timing renders the same work counts and smoothing
metrics and says that timing is unavailable.

## Current limits

What a distributional model does not do yet, and what it refuses, in the
order you are likely to meet them.

- **Shape rules hold from `Constraint.fit` only.** A fit-time rule
  (`Constraint.fit.*`) is enforced: the smoothing is chosen without the rules
  and the model is then refit with them; see
  [Rules On A Distributional Model](constrain-a-smooth.md#rules-on-a-distributional-model).
  The fit can also [find where a rule starts or
  stops](constrain-a-smooth.md#on-a-distributional-model). A post-fit rule
  (`Constraint.postfit.*`) is not applied, and
  `ShapeConstraintIgnoredWarning` says so when the model is compiled.
- **Each predictor is penalised on its own.** A penalty cannot tie a term in
  the mean predictor to a term in the scale predictor.
- **Offsets belong to predictors.** Use `offset=` on a family helper or
  `bind_predictor`, with columns or row-aligned numeric arrays (including lists
  of either); prediction-time replacements remain predictor-keyed.
- **`predict()` returns the mean on the scale you fitted.** `LogNormalLS`
  fits `y` itself and returns the mean of `y`. A Gaussian model fitted to a
  response you logged by hand returns the mean of the logged response;
  turning that into a mean of `y` is your modelling decision, and
  `LogNormalLS` is the supported way to make it.
  `BoxCoxTLSS` is the exception: `predict()` and out-of-fold predictions
  return the median (`predict_quantile(X, 0.5)`), so their sum is not an
  expected total.
- **Truncation and left/right censoring cover fifteen scalar families**, excluding
  `BetaLSS`, `GammaMixtureLSS`, `PoissonLS`, `ZIP`, `ZINB`, `ZIT` and `Hurdle` (which take complete
  observations only).
  General interval censoring, bounded Dirichlet compositions and bounded
  multinomial class responses are unsupported.
  Optional higher derivatives and diagnostics have narrower capabilities than
  the core likelihood.
- **Bounded rows have no CRPS.** The log score covers truncated and censored
  rows; the CRPS scores, `actual_expected` and `calibration` do not. Pass
  `truncation=` and `censored=` to `scores`, `compare` or `cross_validate` to
  compute the bounded log score.
- **Negative binomial's size cannot run to an exact Poisson face automatically**;
  use `PoissonLS` when you want a Poisson model in `SuperLSS`.
- **Zero-inflated and hurdle families (`ZIP`, `ZINB`, `ZIT`, `Hurdle`)** accept complete
  observations only, refuse non-unit prior weights and Fisher curvature, and do not
  implement expected shortfall.
- **Tweedie has no Fisher approximation.** Dense, chunked and discrete
  designs all work. If a fit ends where the exact curvature does not describe
  a proper maximum, its standard errors and effective degrees of freedom use
  the nearest positive semidefinite curvature, and the fit warns.
- **`smoothing_certified_` is strict, and `False` is not a defect on its
  own.** It is `True` only for a converged interior stop with every check
  passed: no `practical_plateau` stop (the default `practical_reml=True`
  allows one), no curvature fallback, no term left pushing against the
  finite cap, no term on an exact face. A term selected away or shrunk to
  its null space voids it whatever the family. Read
  `smoothing_convergence_reason_`, `exact_face_components_` and
  `smoothing_unresolved_upper_bound_` before reading anything into `False`.
- **Automatic smoothing aims at a stationary point, not a proven global
  optimum**, and under the default `practical_reml=True` it may stop
  earlier, on a practical plateau, with the smoothing residual still above
  the stationarity tolerance. Fits can depend on the start: where the choice
  matters, refit from two or three values of `initial_lambda` and compare
  `reml_diagnostics()["objective"]`, preferring the lower score when neither
  fit has warnings on undetermined terms or a shape parameter at its limit.
- **Not built yet:** confidence bands for interaction surfaces, and more
  count families. The joint covariance those will need is already kept on
  the fit.

The scale predictor is not a second expected loss. For an ordinary expected-loss tariff,
the selected technical severity remains the conditional mean. Scale becomes
decision input when an explicitly chosen business functional needs conditional
quantiles, prediction intervals, layer costs, capital, or a risk margin.
