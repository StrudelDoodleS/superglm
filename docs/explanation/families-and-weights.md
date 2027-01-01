# Families and Dispersion Estimation

## Supported families

| Family | Variance function | Default link | Use case |
|--------|------------------|-------------|----------|
| `Gaussian()` | V(μ) = 1 | identity | Continuous outcomes |
| `Poisson()` | V(μ) = μ | log | Counts and rates (e.g. event counts, claim frequency) |
| `NegativeBinomial(theta=1.0)` | V(μ) = μ + μ²/θ | log | Overdispersed counts and rates |
| `Gamma()` | V(μ) = μ² | log | Positive continuous outcomes (e.g. durations, costs, claim severity) |
| `Tweedie(p=1.5)` | V(μ) = μᵖ | log | Non-negative outcomes with zeros (e.g. rainfall, pure premium) |
| `Binomial()` | V(μ) = μ(1 − μ) | logit | Binary outcomes (0/1) and multi-trial proportions |

The native API examples below assume `features` is an explicit mapping from
input columns to feature specs, such as `{"age": Numeric()}`. SuperGLM does
not guess an omitted native feature configuration at fit time.

## Binomial (binary classification)

For binary outcomes (y in {0, 1}):

```python
from superglm import SuperGLM

model = SuperGLM(family="binomial", selection_penalty=0, features=features)
model.fit(df, y)
probabilities = model.predict(df)  # returns P(Y=1)
```

### Rows of several trials

A row can represent several independent yes/no trials, such as 30 successes in 200 trials. Pass
the proportion of successes as `y` and the number of trials as `sample_weight` under the default
`weight_semantics="prior"` (matching R's `glm(..., weights = trials)`):

```python
import pandas as pd
from superglm import Categorical, SuperGLM

letters = pd.DataFrame(
    {"subject": ["short", "short", "long", "long"], "sent": [200, 150, 180, 40], "opened": [30, 27, 18, 5]}
)
model = SuperGLM(family="binomial", selection_penalty=0, features={"subject": Categorical()})
model.fit(letters, letters["opened"] / letters["sent"], sample_weight=letters["sent"])
```

Pass the same `sample_weight` to every method that takes `y` (`metrics`, `drop1`,
`cross_validate`, `compare`, `actual_expected_table`, `offset_check`, and the other row-scoring
diagnostics).

**What comes out.** Expanding the rows to one 0/1 row per trial gives the same curves, standard
errors, degrees of freedom and p-values whenever both fits use the same knots and blank-row
values. Three outputs reflect the grouped trial structure directly:

- **Log-likelihood, AIC and BIC** include the binomial coefficient counting the ways to choose
  each row's successes among its trials—an additive constant that cancels when comparing models
  on the same rows.
- **Deviance** is measured against the saturated model that matches each row's proportion, so
  `explained_deviance` shows how much of the between-row variation the model explains.
- **Overdispersion is visible.** `metrics().pearson_chi2 / (n - effective_df)` sits near 1 when
  trials within a row are independent with a common probability, and rises above 1 when rows
  vary more than that; quantile residuals and the diagnostic checks built on them detect it too.
  On single-trial 0/1 rows, neither can.

**Where rows are counted rather than trials.** Under `weight_semantics="prior"`, each grouped row
counts once regardless of its trial count in model geometry (`missing="average"`, knots placed by
`knot_strategy="quantile_rows"` or `"quantile_tempered"`, and curve centring), in BIC (as in R),
and in diagnostics or standard errors estimated from between-row spread (`sandwich_covariance()`
without `cluster=`, `offset_check()`, `curve_check()`, `compare()`, and `vuong_test()`). To count
individual trials in all of these, pass each row twice—as `y = 1` with its successes and `y = 0`
with its failures in `sample_weight`—and set `weight_semantics="frequency"`, which reproduces the
expanded one-trial-per-row fit.

**Input rules.**

- **Snapping proportions to whole counts:** Both fitting and scoring read each proportion as the
  nearest whole number of successes over its trials (for example, `0.333` of 3 trials becomes
  `1/3`). A proportion must lie strictly within `0.001` of that whole count, so three decimal
  places are enough (R's `glm` warns once the count is `0.001` off and fits the typed proportion
  as-is). Proportions further off are refused; `np.rint(y * trials) / trials` rounds coarser
  inputs to whole counts. Above 500 trials every value lies within `0.001` of a whole count, so
  precision lost at input cannot be detected there.
- **Whole trial counts and zero-trial rows:** Trial counts must be whole numbers, with tiny
  floating-point drift such as `0.07 * 100` snapped back to `7`. Filter out zero-trial rows
  before dividing: `0 / 0` produces `NaN`, which the fit refuses.
- **Weight contract and continuous proportions:** Grouped proportions require
  `weight_semantics="prior"` (the default); under `"frequency"` and `"case"`, `sample_weight`
  weights 0/1 rows rather than counting trials. For a proportion that is not a count out of a
  number of trials (such as the fraction of a day spent asleep), use `SuperLSS` with `BetaLSS`.

The default link is logit. Alternative links can be passed via `link=`:

```python
from superglm import SuperGLM, ProbitLink, CloglogLink

# Probit link (latent variable interpretation)
model = SuperGLM(
    family="binomial",
    link=ProbitLink(),
    selection_penalty=0,
    features=features,
)

# Complementary log-log (asymmetric alternative)
model = SuperGLM(
    family="binomial",
    link=CloglogLink(),
    selection_penalty=0,
    features=features,
)
```

For sklearn-compatible binary classification, use `SuperGLMClassifier`:

```python
from superglm import SuperGLMClassifier

clf = SuperGLMClassifier(selection_penalty=0, spline_features=["age"])
clf.fit(df, y)
clf.predict(df)            # hard labels (0/1)
clf.predict_proba(df)      # (n, 2) class probabilities
clf.decision_function(df)  # log-odds
```

Scale is known (phi = 1) for binomial, so no dispersion estimation is needed.

With three or more classes, the same estimator fits a multinomial model backed
by `SuperLSS` and `MultinomialLSS`: `predict_proba` returns shape `(n, K)` and
`decision_function` returns `(n, K)` log odds against the reference class (the
class with the largest total weight, or the most common class without
`sample_weight`). See [Model three or more classes](../how-to/model-more-than-two-classes.md).

## Weight semantics

What `sample_weight` says about a row is a **declared modelling choice**, not a
consequence of the family. Set it with `weight_semantics`:

```python
features = {"vehicle_age": Spline(n_knots=8), "region": Categorical()}

# The default: sample_weight is a precision, e.g. exposure beside an average.
model = SuperGLM(family="gamma", features=features, weight_semantics="prior")

# Literal replication counts (exact nonnegative integers).
model = SuperGLM(family="gamma", features=features, weight_semantics="frequency")

# Fractional observation / case weights on the unit row law.
model = SuperGLM(family="gamma", features=features, weight_semantics="case")
```

- **`"prior"` (default on `SuperGLM` and `SuperLSS`)** — an EDM prior weight, a statement of *precision*:
  `Var(Y_i | x_i) = phi * V(mu_i) / w_i`, contributing
  `log f(y_i; mu_i, phi / w_i)`. This applies when the response is an arithmetic average of $w_i$
  unit observations from a reproductive exponential dispersion model. It matches R's `glm` and glum's
  single weight argument, statsmodels' `var_weights`, and Stata's `aweight`.
- **`"frequency"` (default on `Splice`)** — a literal replication count $w_i \in \mathbb{Z}_{\ge 0}$,
  contributing `w_i * log f(y_i; mu_i, phi)`. Row `i` stands in for `w_i` identical independent
  observations, so an integer weight is exactly equivalent to repeating it. This matches
  statsmodels' `freq_weights`, Stata's `fweight`, and SAS `GENMOD`'s `FREQ`.
- **`"case"`** — a nonnegative real observation weight $w_i \in [0, \infty)$ entering the weighted
  log-likelihood (pseudo-log-likelihood) $\sum_{i: w_i > 0} w_i \log f_{\text{unit}}(y_i \mid \theta_i)$
  on the **unit single-observation law** $f_{\text{unit}}$. Each positive-weight row remains one
  physical observation (so spline/bin geometry follows physical rows, per-row variance of $w_i Y_i$
  is $w_i^2 \operatorname{Var}_{\text{unit}}(Y_i)$, and paired score comparisons use scale-invariant
  HC1 sandwich standard errors). Unlike `"frequency"`, fractional weights are first-class; unlike
  `"prior"`, $w_i$ never enters the family's dispersion or shape parameter. Because model-based
  Hessian standard errors and REML smoothing read $w_i$ as effective information mass (rescaling all
  $w_i$ by $c$ scales model-based SEs by $1/\sqrt{c}$ and shifts REML smoothing), `"case"` is a
  weighted estimating-equation / pseudo-likelihood contract rather than a survey-variance estimator.

The three contracts coincide only at `w == 1`. Integer weights do **not** make `"prior"` and
`"frequency"` coincide: at `w == 2` the likelihood size is `n` under `"prior"` and `2n` under
`"frequency"`, so the residual degrees of freedom, `phi`, every Wald standard error and BIC all
differ. Likewise, `"case"` and `"frequency"` share the same weighted log-likelihood objective
$\sum w_i \log f_{\text{unit}}(y_i)$, but differ in geometry (physical rows vs replication mass),
admissible weights (real vs exact integers), and observation-level uncertainty ($w_i^2 \operatorname{Var}$
and HC1 sandwich on $n$ physical rows vs $w_i \operatorname{Var}$ on $\sum w_i$ literal copies).

### Why non-reproductive families and `Splice` refuse non-unit `"prior"` weights

Under `weight_semantics="prior"`, a weight $w > 0$ changes the **row's own distribution** by moving
the dispersion from $\phi$ to $\phi / w$. That construction is well-defined because exponential
dispersion models (EDMs) are **reproductive under arithmetic averaging**: if
$Y_1, \dots, Y_w \stackrel{\text{iid}}{\sim} \mathrm{EDM}(\mu, \phi)$, then their arithmetic mean
$\bar Y = \frac{1}{w}\sum_{j=1}^w Y_j$ stays inside the same parametric family with the same mean
$\mu$ and scaled dispersion $\phi / w$ (for example, Gaussian variance $\sigma^2 \mapsto \sigma^2 / w$,
or Gamma shape $\alpha = 1/\phi \mapsto w / \phi$ and scale $\mu\phi \mapsto \mu\phi/w$).

That reproductive closure fails for non-EDM distributional families and for spliced models:

- **`LogNormalLS`, `GeneralizedGammaLSS`, and `GeneralizedParetoLSS`:** None of these families is
  closed under arithmetic averaging. The arithmetic mean $\bar Y = \frac{1}{w}\sum_{j=1}^w Y_j$ of
  i.i.d. log-normal, generalized gamma, or generalized Pareto random variables does not belong to
  the log-normal, generalized gamma, or generalized Pareto family (the sum of log-normals has no
  log-normal density; a GPD average is not GPD; and no dispersion parameter divides by $w$ to yield
  the distribution of $\bar Y$). Non-unit `"prior"` weights therefore define no valid likelihood law
  on these families and are refused with `UnsupportedLikelihoodContractError`.
- **`Splice`:** A spliced law joins a body distribution and a `GeneralizedParetoLSS` tail at a
  **fixed scalar threshold** $u$ on the unscaled response $Y$. Even when the body family itself is
  reproductive (`GammaLS`), two independent obstructions prevent non-unit `"prior"` weights:
  1. The `GeneralizedParetoLSS` tail is not closed under arithmetic averaging.
  2. A fixed scalar threshold $u$ is not invariant to rescaling or averaging $Y$ by $w$: replacing
     $Y$ by an average $\bar Y = \frac{1}{w}\sum_{j=1}^w Y_j$ changes concentration around the mean
     and does not map the truncation/censoring boundary $\{Y \le u\}$ vs $\{Y > u\}$ into a scaled
     splice at the same scalar $u$.

Accordingly, `LogNormalLS`, `GeneralizedGammaLSS`, `GeneralizedParetoLSS`, and `Splice` accept
`weight_semantics="prior"` **only** when all positive weights equal `1` (unit weights). Use
`weight_semantics="case"` for fractional observation weights on the unit row law,
`weight_semantics="frequency"` for exact integer replication counts, or an **offset** when a known
covariate should scale a parameter on the link scale.

For scalar Poisson and negative-binomial models, prior-weighted rates may be
fractional or deliberately adjusted, such as a 20% uplift. No count-integrality
warning is emitted, and fitting and likelihood evaluation do not round them.
If `sample_weight * y` is fractional, the reported likelihood uses a
gamma-function continuation, not an exact count probability; see the
[count-likelihood caveat](../development/migrations/weight-semantics-prior.md#counting-families-have-a-lattice).
Frequency-replication and prior-weighted binomial warnings are unchanged.

### What the choice moves

With the same family parameters, design and penalty, all three contracts give the
same mean score equations. This does **not** guarantee identical complete fits:
estimated NB `theta`, REML smoothing parameters, and learned design geometry
can differ and change the fitted means. Other affected quantities include:

| quantity | `"prior"` (reproductive EDM) | `"frequency"` (integer counts) | `"case"` (fractional observation weights) |
|---|---|---|---|
| row contribution | `log f(y_i; theta_i, phi / w_i)` | `w_i * log f_unit(y_i; theta_i)` | `w_i * log f_unit(y_i; theta_i)` |
| row predictive law | dispersion scaled by `1 / w_i` | unit single-observation law | unit single-observation law |
| admissible positive weights | finite real `w_i > 0` (unit-only on non-EDM & `Splice`) | exact integers `w_i >= 1` | finite real `w_i > 0` |
| learned spline knots & bins | physical rows | weight mass (`w_i`) | physical rows |
| `Var(sum w_i Y_i)` in A/E | `sum w_i^2 Var(Y_i \| w_i)` | `sum w_i Var_unit(Y_i)` | `sum w_i^2 Var_unit(Y_i)` |
| paired score comparison SE | HC1 on `n` physical rows | replication SE on `sum w_i` rows | HC1 sandwich on `n` physical rows |
| observation count (BIC, residual d.f.) | physical positive-weight rows | `sum(sample_weight)` | physical positive-weight rows |
| `SuperGLM` REML/profile mass | physical positive-weight rows | `sum(sample_weight)` | `sum(sample_weight)` (rescale positive weights to mean 1) |
| `SuperLSS` `likelihood_count` | physical positive-weight rows | `int(sum(sample_weight))` | physical positive-weight rows |

Unweighted fits and fits with `w == 1` are identical under all three.

A zero weight is admissible under all three contracts and means the row leaves the
likelihood: under `"frequency"` it drops out of `sum(w)` on its own, and under
`"prior"` it is excluded from the row count, matching R's rule that
"observations with zero weight [are] not used for calculating dispersion". The
one exception is a Tweedie fit under `"prior"`, which requires strictly positive
weights — its compound-Poisson normalizer carries `log w`, so `w = 0` is an
unevaluable density rather than an uninformative row.

### Replication parity

The frequency-weight replication statement is conditional on an identical
constructed design. Main-effect spline boundaries and the `quantile_rows` and
`quantile_tempered` knot strategies use frequency mass and ignore zero-weight
rows, matching integer row expansion and omission without materializing copies.
Prior weights intentionally leave spline geometry determined by physical rows.
Tensor-interaction marginal centering and interaction-local spline geometry use
that same stream, so a scalar integer-frequency tensor fit matches literal row
expansion through fitting, REML smoothing selection and prediction. Legacy
custom tensor marginals that cannot accept a geometry stream are accepted only
for unit/physical geometry and refuse non-unit replication mass explicitly.

One limitation is declared rather than silent: `estimate_p` profiles the
Tweedie power against the prior-weight likelihood, so it refuses
`weight_semantics="frequency"` with non-unit weights rather than answer under
the wrong one. Expand the rows the counts stand for, or profile under
`"prior"`.

`sample_weight` never enters the linear predictor; use an offset when exposure
should scale the conditional mean.

## Negative binomial: estimating theta

For overdispersed count data where the Poisson variance assumption is too restrictive:

```python
import numpy as np

from superglm import SuperGLM, NegativeBinomial

log_exposure = np.log(exposure)

# Fixed theta
model = SuperGLM(
    family=NegativeBinomial(theta=1.0),
    selection_penalty=0.01,
    features=features,
)
model.fit(df, y, offset=log_exposure)

# Profile estimate theta (alternating GLM fit + safeguarded profile solve)
result = model.estimate_theta(df, y, offset=log_exposure)
print(result.theta_hat)  # estimated dispersion
```

Here `y` contains raw counts, so exposure enters through the log offset rather
than through `sample_weight`.

With `NegativeBinomial("auto")`, `fit()` and `fit_reml()` estimate theta
automatically. Under `fit_reml`, theta is first calibrated at the configured
smoothing and then — since 0.29.0 — **re-estimated at the REML fit and
alternated with warm-started refits to a joint fixed point**, because a theta
frozen before smoothing selection absorbs lack-of-fit at the calibration
smoothing into spurious overdispersion (biasing theta low and overstating
`V(mu) = mu + mu²/theta`). The published `family.theta`,
`model._nb_profile_result.theta_hat`, and the fit always describe the same
final state.

Under `fit_reml()`, theta is chosen by the REML criterion itself alongside the
smoothing parameters (Wood, Pya & Säfken 2016, §3.3), rather than by maximising
the likelihood at the fitted means alone. Subtracting the theta-derivative of
half the log-determinant charges for the degrees of freedom spent estimating
the mean, which prevents flexible smooths and random effects from making
residuals appear less dispersed than they are. Models fitted with `fit()` have
no smoothing selection and use the fixed-mean profile likelihood.

When a model includes a random effect with very few rows per level (around four
or fewer), the data barely separate the negative binomial size from variation
across levels, because a larger size with wider spread between levels fits
almost as well. In that regime `fit_reml()` warns, naming the random effect.
When the search converges, the fit still reaches the REML optimum and the
warning estimates how much wider the size's confidence interval should be on
the log scale, measured at the published size. If the search does not converge,
or its final steps do not agree on that width, the warning omits the factor and
notes only that the interval is too narrow. The interval that `summary()` shows
treats the fitted means as known: it is well calibrated from about 20 rows per
level, and roughly 1.4 to 1.8 times too narrow on the log scale at two rows per
level.

After `fit_reml()`, `summary()`, the editor and workbook exports therefore mark
that fixed-mean interval as `"approximate"` and never run extra fits. The
profiled interval instead profiles the REML criterion by re-estimating the
smoothing and random effects at each endpoint (following Bates et al. 2015,
section 5.1, for a variance parameter). Calling `result.ci()` or
`result.interval()` on the result of `estimate_theta()`, or passing `ci_alpha=`
to `estimate_theta()`, computes it once using typically two to seven REML refits
(just two when smoothing barely varies with the size, as on large datasets).
Once computed, `summary()` displays the profiled interval without the
`"approximate"` mark. Profiling requires the retained training rows and
converged refits: with `retain_fit_state=False`, if the input data have been
mutated since fitting, or if a refit fails to converge, `ci()` warns that the
interval could not be profiled and returns the approximate interval.

`estimate_theta()` uses the classical alternating scheme (Venables & Ripley
2002, ch. 7.4): fit the GLM at the current theta, then update theta by a
bracketed root find on the closed-form NB2 profile score given the fitted
means (Lawless 1987), started from a method-of-moments estimate. Converges
in 2–3 outer iterations. The theta search range defaults to the numerical
guard rails `(1e-8, 1e8)`; an estimate that lands on an active bound is
reported with `converged=False` plus an `NBThetaBoundWarning` rather than
published as a converged interior value.

On a model last fitted with `fit_reml()`, both `estimate_theta()` and
`estimate_p()` publish a REML refit by default (`fit_mode="inherit"` for
`estimate_theta()`, and `fit_mode=None` for `estimate_p()`), so smoothing
parameters are re-selected rather than reset to the configured default. Under a
REML refit, `estimate_theta()` uses a fixed-smoothing alternation as a starting
value and then solves jointly for theta and the smoothing parameters just as
`fit_reml()` does with `NegativeBinomial("auto")`. `estimate_p()` searches
candidate powers under REML as well, ranking them by the same REML criterion
that chooses the smoothing parameters. Pass `fit_mode="fit"` to search and
publish with ordinary fits instead.

### Profile confidence interval

```python
ci = result.ci(alpha=0.05)  # (lower, upper) via profile likelihood ratio
```

After `fit()`, the interval holds the fitted means fixed; after a REML fit, it
profiles the REML criterion by re-estimating smoothing at each endpoint (see above).

The interval is centred on the best theta for the published mean. That is
`theta_hat` itself unless the alternation stopped before it settled. The
interval is still given then. A caution explains why when the alternation did
not settle, or when `theta_hat` falls outside the interval.

### Profile plot

```python
result.profile_plot()  # likelihood-ratio statistic + CI region
```

## Tweedie: estimating the power parameter

The examples below assume `y` is a per-exposure response, such as pure premium
per unit of exposure.

Fit with a fixed Tweedie power:

```python
from superglm import SuperGLM, Tweedie

model = SuperGLM(
    family=Tweedie(p=1.5),
    selection_penalty=0.01,
    features=features,
)
model.fit(df, y, sample_weight=exposure)
```

Or estimate the power via profile likelihood:

```python
model = SuperGLM(
    family=Tweedie(p=1.5),
    selection_penalty=0.01,
    features=features,
)
result = model.estimate_p(
    df,
    y,
    sample_weight=exposure,
    p_bounds=(1.1, 1.9),
    ci_alpha=0.05,
)
print(result.p_hat)  # estimated Tweedie power
print(model.summary(alpha=0.05))
```

How the estimate is made under ordinary fitting (Dunn & Smyth 2005):

- *p* is the power that maximises the profile likelihood. At each candidate
  power the mean is refitted, so every candidate is a full fit.
- φ is the maximum-likelihood dispersion at that candidate's fitted mean.
- A bounded search over `p_bounds` picks the power; the model is then refitted
  at it and returned.
- The confidence interval inverts the likelihood-ratio test on the same
  profile.

The result's `evaluations` table lists every power the search tried, with its
negative log-likelihood and dispersion. An estimate at an end of `p_bounds` is
warned and recorded in `result.warnings`, because the best power may lie beyond it. Near
*p*=1 such an edge maximum can be an artefact of rounded responses rather than
a property of the data.

`sample_weight` follows the exponential-dispersion-model prior-weight convention:
`Var(Yᵢ | xᵢ) = φ μᵢᵖ / wᵢ` (equivalently, observation-specific dispersion
φ / wᵢ). These are prior weights, not replication counts. Zero-weight observations must be removed
consistently from `X`, `y`, `sample_weight`, and `offset` before profiling; the
profiler rejects non-positive prior weights.
`sample_weight` does not enter the linear predictor or automatically scale the
conditional mean. Use an explicit offset when exposure should also enter the mean.

After `fit_reml()`, or with `fit_mode="reml"`, each candidate power is judged by
its REML criterion — the same criterion that chooses the smoothing parameters,
with φ profiled inside it and every term in *p* kept (Wood, Pya & Säfken 2016,
§3.3). mgcv's `tw()` minimises the same criterion. Ranking candidates by the
likelihood at the fitted means ignores the degrees of freedom those means use,
pulling *p* too low when a model has many parameters for its rows: on 300 groups
of three rows drawn at *p* = 1.5, profile likelihood averages about 1.38 while
the REML criterion averages 1.50. Free group levels fitted with `Categorical()`
use just as many degrees of freedom, so an unpenalised model under REML is
scored by the same criterion (only a shape-constrained model with every
smoothing parameter fixed falls back to ordinary profile likelihood and reports
`search_fit_mode="fit"`). In `result.evaluations`, `nll` is the REML criterion
divided by the number of rows, and `phi` is its profiled dispersion.

The confidence interval inverts the same REML criterion. Near *p* = 2 with few
rows per group, that interval can be narrow: on 200 simulated datasets of 300
groups of three rows drawn at *p* = 1.9, the 95% interval held 1.9 in 171
datasets.

A REML search usually needs three to five candidate fits. Between fits, it
follows the fixed-mean likelihood at the latest fitted mean (one pass over the
rows) adjusted by the difference from the REML criterion at the powers already
fitted. It stops once the best fitted power is the minimum and a nearby fit
confirms the slope there; if the fits disagree or meet an infeasible power, it
falls back to a bounded search directly on the REML criterion.

### Searching and publishing under different regimes

By default, `estimate_p()` searches and publishes in the same mode — REML after
`fit_reml()`, or ordinary fitting otherwise. Pass `search_fit_mode` when the
candidate search should use a different mode from the published fit. For
example, the call below selects *p* by ordinary profile likelihood at the
configured smoothing and publishes one REML fit at that *p*:

```python
result = model.estimate_p(
    df,
    y,
    sample_weight=exposure,
    fit_mode="reml",        # what gets published
    search_fit_mode="fit",  # what selects p
)
```

Whichever coupling you choose, the published fit is publication-grade.
Candidate fits exist only to rank powers, so they run at a loose smoothing
tolerance; the published refit runs the tight publication default and
re-profiles dispersion against its own fitted mean. `result.phi_hat`, the
coefficients, and their standard errors always describe the model you get
back, never the fits the search discarded.

> **Upgrading from 0.19.x:** a default-tolerance `fit_reml` (and therefore
> every published `estimate_p` fit) now runs the smoothing optimizer to the
> determined answer (`reml_tol` 1e-6 → 1e-9 on the Newton engines), and
> `phi_hat` is re-profiled at the published fit. Standard errors on designs
> with flat log-lambda directions can move by tens of percent relative to
> 0.19.x — once, to the values the old tolerance had left undetermined.
> Predictions are essentially unchanged. This is not a regression to file;
> pass `reml_tol=1e-6` to reproduce the old numbers.

The two couplings differ in which objective *chooses* p, and in what can go
wrong on the way:

- **Agreement.** Selecting *p* under ordinary ML and publishing under REML is an
  approximation. It agrees closely when the model uses few degrees of freedom
  for its row count, and drifts downward when it uses many. Ordinary fitting
  cannot estimate a `RandomEffect`, so this split is unavailable when one is
  present.
- **Robustness.** A coupled search evaluates REML at every candidate power,
  and some powers can have no certifiable penalized mode there; the search
  routes around them and warns when the selected optimum sits against that
  boundary, since the true optimum may lie beyond it (a censored estimate).
  A decoupled search never meets that wall — but its single REML publication
  can then fail at the selected *p*, with a typed
  `superglm.PublicationModeError` that reports the certifiability score and
  names the ways out: search under `fit_mode="reml"`, publish the ML fit, or
  restrict `p_bounds`.

Likelihood-ratio confidence intervals remain available for either coupling,
eagerly via `ci_alpha` or lazily via `result.ci()`. Imperfect convergence is
disclosed, not refused. If the searched winner's fit did not converge, a
caution naming the cause is warned and recorded in `result.warnings` when the
search ends. If a fit the interval evaluates did not converge, its interval
says so. Either way the interval is still computed. It inverts the profile that
was searched, around that profile's own value at `p_hat` (recorded as
`result.search_nll`), so it describes the regime named by `search_fit_mode`;
`result.nll` describes the published fit's re-profiled dispersion. If the
interval's own evaluations find a power below that value, and the drop is real,
the interval is inverted from the lower power, and a caution says so. A drop
larger than the two fits' own error bounds is real. A smaller one can be noise
from the fits or a real difference, so both powers are refitted from cold, each
to within a quarter of the drop, and the refitted values decide; when they
cannot, both are refitted again at tolerance 1e-12. A fit that did not converge
has no error bound, so its power is always refitted. If the refits put the
lowest power above `p_hat`, the next lowest power below `p_hat` is compared in
the same way, until one is confirmed or none is left. If even the 1e-12 refits
cannot tell two powers apart, the interval stays inverted from `p_hat`, with a
caution that the fits cannot confirm that `p_hat` is not the minimum; if those
refits did not converge, the caution says that instead.

The fits' error bounds grow with the size of the log-likelihood, which a change
of currency moves but no likelihood ratio does. Because the refits are set by
the drop itself, these decisions agree in any units of the response while the
fits' error bounds hold. At 1e-12 the bounds still grow with the
log-likelihood, so a drop that small can be resolved in one unit and left
undecided, with its caution, in another. Where a penalty or smoothing parameter
is fixed rather than estimated, the likelihood ratio itself changes with the
response's units, because a fixed penalty weighs differently against a rescaled
deviance, so no agreement across units is claimed there. `profile_plot`
measures each interval from the power it was inverted from. Summaries show a
cautioned interval as "caution", or "censored with caution" when it is also
censored.

### Profile confidence interval

```python
ci = result.ci(alpha=0.05)  # (lower, upper) via profile LRT
```

```{note}
`result.ci()` is explicit and potentially expensive: each new boundary probe
can require a full model refit. It updates the detached returned result, not
the model's independently owned published profile state. Pass `ci_alpha=0.05`
to `estimate_p()` when the interval should be computed transactionally and
cached for `model.summary(alpha=0.05)`. Omitting `ci_alpha` retains the lazy,
no-extra-CI-work path.
```

An end of the interval that does not reach the likelihood-ratio cutoff stops
where the search had to stop: at the widest range the interval may use, or
next to a power where the fit failed. That end is marked censored in
`result.warnings` and in the summary, since the interval may extend beyond it,
and `result.interval()` and `result.ci()` warn about it; the summary reports it
without a warning.

### Search record and profile plot

```python
result.evaluations     # every searched power: p, nll, phi, fit_converged
result.profile_plot()  # likelihood-ratio statistic at the evaluated powers
```

`profile_plot()` draws only the powers already evaluated, by the search and by
any interval computed so far, so it performs no new fits. It shades the
interval once one has been computed for the same `alpha`.

## How REML treats the dispersion

For the estimated-scale families — Gaussian, Gamma, and Tweedie — `fit_reml`
profiles the dispersion out of the Laplace-approximate REML criterion using
the family's **exact saturated log-likelihood** (Wood 2011, Eq. 4; Wood, Pya
& Säfken 2016, §3.3). For Tweedie this matters structurally: the compound
Poisson–gamma response has an atom at zero, so a zero row's saturated
contribution is dispersion-free while positive rows carry the Dunn–Smyth
series normalizer. Since 0.29.0 the criterion evaluates that likelihood
exactly; earlier releases substituted a Gaussian-shaped
`0.5·(n − Mp)·log(Dp)` term that overweighted the deviance arm in proportion
to the zero fraction, which mis-set smoothing on zero-heavy Tweedie fits and
could run weakly identified variance components to the boundary. Poisson,
negative binomial, and binomial fix `phi = 1` and never enter this profile.

A custom, user-supplied distribution with `scale_known=False` has no exact
profiler; `fit_reml` falls back to the Gaussian-shaped substitution and warns
that smoothing selection is approximate for such a family.

## Which dispersion a fit publishes

Every fit of an estimated-scale family (Gaussian, Gamma, Tweedie) publishes two
scales, on every route (`fit`, `fit_path`, `fit_reml`, binned fits, constrained
fits, shape repair and `estimate_p`):

- **`result.phi`** is the Pearson estimator
  `phi = sum(w·(y−mu)²/V(mu)) / (n − edf)`, at the fitted mean of the design
  the fit solved on. Standard errors, confidence intervals, Wald and drop-in
  tests, standardised residuals and Cook's distance read it. It needs only the
  mean–variance relation, which is why McCullagh and Nelder (1989, §8.3.6)
  recommend it for Wald inference, and it is what R's `glm`, statsmodels, H2O
  and mgcv's `bam` report. Under unequal `"case"` weights on the training rows,
  the denominator is `sum(w_i·(1 − h_i))`, where `h_i` is row `i`'s leverage:
  a heavily weighted row pulls the fitted mean towards itself, so scaling by
  `n − edf` leaves `phi` too small on average. With penalised terms this is an
  approximation, just as `n − edf` is under equal weights.
- **`result.phi_likelihood`** is the profile of the family's exact likelihood:
  the REML profile on the REML routes, and the maximum-likelihood scale at the
  fitted mean on `fit` and `fit_path` (`estimate_p` reports it as
  `result.phi_hat`). The log-likelihood, AIC and BIC, held-out NLL, quantile
  residuals, the diagnostic Q-Q envelope, the counts and chances above an
  amount (`above=`), the Vuong test and variance components (`RandomEffect`,
  factor smooths: `tau² = phi_likelihood / lambda`) read it. mgcv makes the
  same split: its covariance carries `scale` and its
  log-likelihood and `gam.vcomp` carry `reml.scale`. A REML-estimated variance
  component always pairs lambda with the REML profile lambda was selected
  against (unlike a user-stated constant below), so
  after `estimate_p(fit_mode="reml")`, whose `phi_likelihood` is the
  maximum-likelihood `phi_hat`, it reads the REML profile at the published fit,
  the value `fit_reml` would publish at the same `p`.
- **Standard errors beside `RandomEffect` or `FactorSmooth`:** row noise and
  ordinary smooths use `result.phi`, while the pull towards the average uses the
  variance component's dispersion (`random_effects(name).phi`: REML's profile
  dispersion, which differs from `result.phi_likelihood` after
  `estimate_p(fit_mode="reml")`), so a level with no training rows reads the
  printed spread $\sqrt{\tau^2}$. For count and binary fits both scales are 1.
- **Checking `posterior_se` by hand:** leaving aside the intercept's and other
  terms' error, a level's error is `spread * sqrt((1 - Z) * (1 - Z + Z * r))`
  rather than the textbook `spread * sqrt(1 - Z)`, where `Z` is `credibility`
  and `r = model.result.phi / model.random_effects("group").phi`.
- **A user-stated constant (`LambdaPolicy.fixed(k)`):** both noise and pull use
  `result.phi`, and `tau² = result.phi / k`. Setting `k = s2 / a` recovers your
  own `a` when `s2` is this fit's `result.phi`: `k` is measured in claims for
  amounts (`s2` and `a` both over the squared mean), expected claims for counts,
  and exposure years times `mean ** (2 - p)` for loss cost.
- **Count and binary fits in `metrics()`:** `coefficient_se`, `intercept_se`
  and `feature_se` keep Pearson's dispersion (which need not be 1) rather than
  the fixed scale 1 used by the tables.

`result.phi_method` and `result.phi_likelihood_method` name the two
estimators, and the summary prints both. On data heavier-tailed than the
family's density, as claim severities usually are, the two differ widely: on
the freMTPL2 severity book Pearson's scale is 9.64 and the REML profile 1.18,
so standard errors are 2.85 times wider than the likelihood scale alone would
make them. A bootstrap of a main-effects Gamma model of the same claims finds
the likelihood-scale SEs too narrow for every coefficient (by 2.8 times at the
median) and the Pearson-scale ones on the wide side. Pearson's estimate is
itself dominated by the largest claims: it is the scale of the data's
variance, not a stable one.

mgcv's `gam` publishes Fletcher's (2012) refinement of Pearson for
conventional families. It equals Pearson for Gaussian and log-link Gamma fits
with an intercept; for Tweedie it differs, and SuperGLM keeps Pearson there.
A model saved before the split has one `phi`, which it keeps for both readers
(`phi_method == "legacy"`). SuperLSS is separate: its standard errors come from
the joint likelihood's Hessian.

### Factors with few non-zero responses per level

When a categorical level holds only a handful of non-zero responses on a Gamma
or Tweedie fit, its fitted mean follows its own rows. Pearson's `phi` then reads
too small, which shrinks level standard errors and makes the joint factor test
in `summary()` reject too often (the same happens in R's `glm`, statsmodels and
mgcv). The table below summarises 400 simulated datasets per row, each with an
inactive 40-level factor beside an inactive 5-level one (nominal targets: 5%
rejection rate and 95% interval coverage):

| Data | Non-zero responses per level | `phi` / true | `summary()` factor line below 0.05 | `drop1()` below 0.05 | 95% level intervals cover |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tweedie, 500 rows | 2 | 0.54 | 45.5% | 39.2% | 87.8% |
| Tweedie, 2,000 rows | 8 | 0.90 | 17.2% | 10.2% | 92.7% |
| Tweedie, 6,000 rows | 25 | 0.97 | 7.2% | 5.8% | 94.8% |
| Gamma, shape 4, 200 rows | 5 | 0.96 | 14.5% | 8.5% | 94.1% |
| Gamma, shape 0.5, 200 rows | 5 | 0.73 | 83.8% | 24.0% | 86.6% |
| Gamma, shape 0.5, 800 rows | 20 | 0.90 | 20.0% | 6.5% | 92.8% |
| Log-normal responses fitted as Tweedie, 2,000 rows | 8 | 0.53 | 56.2% | 5.0% | 90.1% |

On Gamma and Tweedie fits, `summary()` (with ordinary covariance) and
`metrics().summary()` add a note naming each multi-coefficient joint test line
with `p < 0.05` and fewer than 10 non-zero responses per tested coefficient.
Check `drop1()` when the note recommends it: `drop1()` tests main effects outside
any interaction in models without a `RandomEffect` or `FactorSmooth`. For
interactions, variance-component models, or very thin levels, pool thin levels
or compare models on held-out data. Responses as skewed as Gamma shape 0.5 can
still over-reject at 20 non-zero responses per level, where no note appears, so
use `drop1()` there as well.

## What AIC and BIC count

AIC compares models by how well they fit, minus a charge of 2 for each parameter spent. A smooth curve or a random effect also estimates how smooth to be from the same data. If AIC counts only `effective_df`, choosing that smoothing is free, and AIC keeps a useless random effect in 46% to 49% of simulated Poisson books with 40 or 200 levels. Charging for the smoothing's part brings that rate down to about 9%, and brings a useless curve from about 24% down to about 16% on simulated curve books (matching the rate at which AIC keeps one plain useless parameter, because a curve carries its straight line).

`metrics().aic` equals `-2 * log_likelihood + 2 * aic_df`, where `metrics().aic_df` adds three parts (plus the `effective_df` of any terms held in the offset by an editor refit). Whenever `aic_df` prints differently from `Df (effective)`, `summary()` prints it beside the log-likelihood and lists the parts under the table; the editor shows it on hover over **Total EDF** with the breakdown above the terms, and the workbook overview sheet always includes a **Df (AIC)** row.

| Part | What it is | AIC, AICc | BIC, EBIC |
| --- | --- | --- | --- |
| The fit | `effective_df`, `tr(F)` at the fitted smoothing | Yes | Yes |
| The smoothing | What choosing each smoothing parameter on the same data cost (0 for a fixed value) | Yes | No |
| The family | 1 for each dispersion, Tweedie power or negative binomial size this fit estimated | Yes | Yes |

- **Why the smoothing costs degrees of freedom:** `fit_reml` and `fit_ncv` (Gaussian identity and Poisson log only) select how much to smooth from the same data, so the fitted curve follows noise slightly more than `effective_df` reflects. Where the dispersion is known (Poisson, binomial, or negative binomial with a fixed size), each smoothing parameter costs between 0 and about 2 (0 to 4 points on AIC for each): nearly 2 for a term that is barely there, and nearly 0 for one the data settle. One parameter's own share can end slightly below 0 or slightly above 2; only the total stays within 0 to 2 for each smoothing parameter. Where the dispersion is estimated alongside the smoothing (Gaussian, Gamma, Tweedie), the cost is larger when rows per level are few: up to 3 with three rows per level and up to 4 with two, and next to nothing extra when rows are plentiful. With one row per level, nothing separates the levels from noise, so they count as free levels. The calculation is the first-order term of Wood, Pya and Säfken (2016, *JASA* 111(516), arXiv:1511.03864); it is an approximation, for Gaussian data too.
- **BIC, EBIC and AICc:** BIC and EBIC omit the smoothing's part because BIC charges `log(n)` per parameter while the smoothing's part does not grow with `n`. Here `n` is the weight contract's observation count (`sum(w)` under `"frequency"`, positive-weight row count under `"prior"` and `"case"`). AICc uses `aic_df` and returns `inf` when `n <= aic_df + 1`.
- **Comparing with other packages:** mgcv's `gam()` adds a second-order term that SuperGLM omits, so its AIC differs slightly; its `bam()` uses the same first-order term and agrees with SuperGLM within 0.02 across six families. mgcv's `BIC()` uses the same count as its `AIC()`, so the two packages' BICs differ. Counting 1 for an estimated family parameter matches R's `logLik`; statsmodels omits the scale, so a Gaussian `fit()` reads 2 above statsmodels. After `fit()`, Gamma matches glmmTMB and gamlss and Tweedie matches glmmTMB, whereas most other programs read the likelihood at another dispersion and differ (on freMTPL2 severities, Gamma AIC is 449,449 here, 449,885 in R's `glm` and 495,050 in statsmodels): compare differences within one program.
- **Weights and offsets across programs:** With weights or an offset, even AIC differences do not compare between programs. In SuperGLM and statsmodels, a prior weight on an average claim represents how many claims that average summarises; in mgcv, R's `glm` and glum it acts as `w` copies of the row. Dropping one factor from a weighted severity model moves AIC by 58.7 here and by 86.4 in mgcv. In addition, mgcv's `bam(offset=...)` and glum's `aic()` omit the offset from their likelihoods.
- **Fixed versus carried estimates:** Passing a fitted size, power or smoothing value into a fresh model (`SuperGLM(family=fitted.distribution_)`) counts nothing for choosing it, because the new model cannot tell where that value came from. After `NegativeBinomial("auto")`, `fitted.family` remains `"auto"`, so a new model using it estimates and counts the size again. Refits and edits that SuperGLM builds from a fitted model on the same rows — hand edits, post-fit shape repairs, `refit_unpenalised()` and editor refits — carry the source fit's smoothing and family costs forward. `to_python()` adds a comment at the top of the generated script whenever estimated quantities are written as fixed arguments, stating how many degrees of freedom that accounts for.
- **Zero-spread fits:** when a Gaussian fit has zero residuals within float64 rounding, or a Gaussian, Gamma or Tweedie model fits a constant response, the likelihood has no finite upper bound. `log_likelihood` and the information criteria (`aic`, `aicc`, `bic`, `ebic`) are `nan`, and `summary()` prints them as `unavailable`.

### Reading AIC

- **Small differences:** A difference under 2 points is no basis to choose. Keep the term if domain knowledge supports it, or run `cross_validate()`. Held-out rows decide between close models; AIC is a quick first look.
- **False positives remain:** Even with the smoothing's part counted, AIC keeps a useless random effect in about 9% of simulated Poisson books with 40 or 200 levels (46% to 49% before) and a useless curve in about 16% of simulated curve books (about 24% before, matching one plain useless parameter).
- **What the count buys:** The count is calibrated on average, which reduces how often AIC keeps useless terms. It does not promise better out-of-sample predictions: on 15,000-policy books, selections guided by `aic_df` priced no better out of sample than selections guided by `effective_df`.
- **When to read AICc:** AICc is intended for an unpenalised Gaussian `fit()` on small samples. On Gamma amounts with few claims per level, AICc helps but stays too low: 40 territories of six amounts each (true shape 0.5) need a charge of 136, while AIC gives 78 and AICc gives 95. For thin categories use `cross_validate()` or a `RandomEffect`. After `fit_reml()`, read AIC.
- **Settle the family first, then the terms:** AIC compares likelihoods, so a family that allows less variation than the data contain rewards a useless many-level random effect for absorbing the extra spread. On freMTPL2's 678,007 policies, claim counts vary about 5% more than Poisson allows; the table below shows how often Poisson AIC drops by more than 0.1 and keeps a random effect whose levels were dealt out at random:

| Levels | 40 | 200 | 1,000 | 2,000 | 5,000 | 20,000 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| AIC keeps the useless random effect in | 12% | 18% | 39% | 62% | 78% | 100% |
| Without the smoothing's part | 44% | 61% | 82% | 95% | 98% | 100% |

  `summary()` gives no overdispersion warning for Poisson or negative binomial fits (its `Scale (phi)` stays fixed at 1); check Pearson's dispersion via `Pearson chi2` in `summary()` or `metrics().pearson_chi2` divided by `n - effective_df`, which sits near 1 when Poisson fits. For overdispersed counts, `NegativeBinomial("auto")` cures this, and AIC itself prefers it over Poisson.
- **Overdispersed claim amounts and QAIC:** Claim amounts often vary several times more than a Gamma or Tweedie likelihood allows, and `SuperGLM` has no quasi-likelihood family to absorb that. For Gamma and Tweedie fits only, `summary()` warns whenever Pearson's dispersion exceeds 1.3 times the likelihood scale — rescaled to `n - effective_df` after `fit()`, or as printed after `fit_reml()`. In that regime AIC often keeps terms that do nothing while BIC mostly does not: on one set of 6,000 freMTPL2 amounts with three useless terms dealt out at random 60 times, AIC kept a factor whose 40 levels were dealt out at random, a useless curve and a 5-level factor in 100%, 97% and 73% of deals, whereas BIC kept them in 0%, 25% and 5%. The tests in `summary()` use Pearson's scale and `cross_validate()` evaluates held-out rows, so neither suffers from this fault; `term_drop_diagnostics()` reports `delta_aic` without that warning. To adjust AIC on such amounts, compute quasi-AIC (QAIC) for each model's `metrics()` `m` as `-2 * m.log_likelihood + 2 * r * m.aic_df`, using one `r` from the largest fitted model `large`: `(large.result.phi / large.result.phi_likelihood) * (n - large.result.effective_df) / n` after `fit()`, or the plain ratio `large.result.phi / large.result.phi_likelihood` after `fit_reml()`, matching the warning's number in both cases.
- **`fit_ncv()` versus `fit_reml()`:** Compare these with `cross_validate()`, not AIC. For a `fit_ncv()` fit, `aic_df` counts roughly half of what refitting shows its smoothing choice cost.
- **Read compared AICs from the same place:** Compare `metrics()` with `metrics()`, or `summary()` with `summary()`. For a binned fit (`discrete=True`), `metrics()` scores the raw rows while `summary()` uses the binned fit, so their AICs can differ by up to 4 on a large book even though the *change* from adding a term agrees closely (within 0.07).

### What the count leaves out

- **Estimated change points or jumps:** Finding the location of a change point or jump adds no degrees of freedom to `aic_df`.
- **Searches with more than one best smoothing:** If the smoothing search can jump between separate minima, a local approximation misses the jump. For a tensor-product interaction this leaves the count about 0.7 degrees of freedom too low.
- **Binding shape rules:** Under a fit-time shape rule (`increasing`, a relativity cap) that binds, the smoothing's part is evaluated on the constrained active face while the smoothing search ran without the rule. In roughly one small book in nine this shifts AIC by more than 0.5 up or down, and in rare fits AIC can be a few points off, mostly too low (5.5 too low and 3.4 too high were the worst of twelve books held against refits); compare constrained models on held-out rows.
- **Few observations per level with estimated dispersion:** On amounts with few claims per level, it still reads too low by up to 4 points on AIC with two claims a level, 2.6 with three, and 0.6 with ten.
- **`drop1()` p-values:** `drop1()` refits reduced models with smoothing held fixed, so a chi-square test on the deviance drop ignores smoothing uncertainty. Whenever a drop removes any smooth curve (open, closed or `select=True`), `drop1()` takes the `summary()` test of each active removed part (each curve, per-level curve, factor block, blank level or special level) and reports the smallest p-value multiplied by the number of parts, capped at `1`, alongside that part's statistic — a Bonferroni adjustment that stays valid regardless of dependence between the parts (Dunn 1961, doi:10.1080/01621459.1961.10482090). With one active part this equals the `summary()` p-value. If any removed part lacks a test in `summary()`, a drop containing a `Spline(select=True)` curve reports `NaN` for both `statistic` and `p_value` with a warning naming the part; otherwise `drop1()` falls back to the deviance-drop test. In Gamma and Tweedie fits (not Gaussian, where both dispersions coincide), any non-curve term with more than one coefficient — such as a factor with three or more levels, a polynomial or a numeric slope paired with a factor — divides its deviance drop by the larger of two dispersions: the fitted `phi`, and `(P0 - delta_deviance) / residual_df`, where `P0` is the reduced fit's Pearson chi-square. With few non-zero responses per level, the full fit follows the noise in each level and understates `phi` (averaging `61.9` against a true `115.5` at two non-zero responses per level in simulated Tweedie datasets). Across 400 simulated Tweedie datasets with an idle 40-level factor, this gives false-alarm rates at 5% of `5.5%` with 25 non-zero responses per level and `12.5%` with 8 (still elevated at `38.2%` with 2). Whenever such a term has `p_value < 0.05` and fewer than 10 non-zero responses per tested coefficient, `drop1()` warns that the p-value can read too small and recommends merging levels or comparing a `RandomEffect`. For estimated-scale families, `drop1()` also warns whenever a term has `p_value < 0.05` and a single row contributes more than a quarter of the reduced model's Pearson chi-square. A term with a found change point has no p-value in `drop1()`, while `term_drop_diagnostics()` still reports its `delta_aic` without counting the change point's location.

## No quasi families

There is no quasi-Poisson or quasi-binomial path: Poisson and Binomial pin
`phi = 1` with no overdispersion escape hatch. For overdispersed counts use
`NegativeBinomial("auto")` (theta absorbs the overdispersion) or a Tweedie
in `1 < p < 2`; for overdispersed binary data no shipped family applies.
A binomial row may represent several trials (see *Rows of several trials* above). When rows
vary more than the binomial model allows, Pearson's statistic reveals the overdispersion and
model-based standard errors are too narrow; passing `cluster=` widens them for rows that share
a group.
