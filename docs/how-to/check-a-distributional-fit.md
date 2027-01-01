# Checking and Explaining a Distributional Fit

A `SuperLSS` fit predicts a conditional distribution for each row. Check its
spread and tails as well as its mean. This guide covers residual checks,
calibration, parameter effects, portfolio predictions and model comparison.

Start with [Your first distributional model](../tutorials/distributional-model.md)
for a shorter example that includes a train/test split. The examples below
show the available diagnostics on simulated Gamma data. Use held-out rows
when assessing predictive performance.

The methods use different parts of the fitted model. Distributional residuals
need a CDF; posterior intervals and simulations use coefficient uncertainty.
Use [`plot_data`](#payloads-without-figures) to retrieve the data behind
supported figures.

## The example

Everything on this page runs on simulated data with a known truth. Here `x` and
`z` are covariates, `band` is a level factor, and `exposure` is a prior weight.

```python
import numpy as np
import pandas as pd

from superglm import GammaLS, SuperLSS, cat, s
rng = np.random.default_rng(20260903)
n = 20_000
frame = pd.DataFrame(
    {
        "x": rng.uniform(-1.0, 1.0, n),
        "z": rng.uniform(-1.0, 1.0, n),
        "band": rng.choice(["low", "mid", "high"], n),
    }
)
exposure = rng.uniform(0.2, 1.0, n)

mean = np.exp(0.8 + 0.6 * np.sin(np.pi * frame["x"]) + 0.3 * frame["z"] ** 2)
cv = np.exp(-0.4 + 0.3 * frame["x"])
y = rng.gamma(exposure / cv**2, mean * cv**2 / exposure)

model = SuperLSS(
    GammaLS(),
    mean=[s("x", kind="cr", k=8), s("z", kind="cr", k=8), cat("band")],
    scale=[s("x", kind="cr", k=8)],
).fit_reml(frame, y, exposure)
```

The response is a rate: each row's gamma has an exposure inside its own law, so
`exposure` is a **prior** weight and not a count of replicated rows. That single
fact decides how every weight on this page is read; the
[weights section](#weights-rates-are-ratios-of-sums) says how.

```{admonition} Capabilities differ by family
:class: note
Methods that need a fitted CDF or quantile refuse a family that does not
implement `DistributionFunctionFamily`; predictive simulation also draws
through that quantile. All scalar families implement it,
`NegativeBinomialLS` included; `DirichletLSS` (a vector of shares) does not,
and a custom family may not either (`MultinomialLSS` draws class labels in
`posterior_predictive`, and is checked with `calibration` and
`scores(which=("log", "brier"))`). A count model still refuses methods that
require a continuous density — `predict_pdf`, `density_fan`,
`plot_distribution` and `predict_mean_excess` — and its error message points
to `predict_cdf`. Check the family
guide or the method's documented requirement before choosing a diagnostic.
```

Hold out a sample and check on that, exactly as you would for a mean model. The
methods take any frame the model can predict on.

## 1. Is the family right?

For a family implementing `DistributionFunctionFamily`, the residual that
makes this question answerable is the **randomised quantile residual** of Dunn
and Smyth (1996): put the response through its own fitted distribution
function, `u = F(y | θ̂)`, and then through the inverse normal. If the family
and fitted parameters are right, `u` is uniform and the residual is standard
normal.

```python
r = model.residuals(frame, y, sample_weight=exposure)      # Φ⁻¹(u), one per row
u = model.residuals(frame, y, kind="pit", sample_weight=exposure)
```

One figure carries the whole answer:

```python
figure = model.plot_diagnostics(frame, y, sample_weight=exposure)
```

Six panels: the Q-Q plot with a simulated envelope, the worm plot, the PIT
histogram, the residual density against the standard normal, the residuals
against the first parameter's linear predictor, and the residual standard
deviation in bins of the second's.

```{admonition} How to read the Q-Q panel
:class: note
The points are the sorted quantile residuals against their theoretical
order statistics; the shaded band is the envelope of Fasiolo, Nedellec,
Goude and Wood (2020), simulated from the fitted model itself, so it is a
statement about *this* fit at *this* sample size rather than a generic
reference line. Points inside the envelope mean the family is not
contradicted. A run of points above the band at the right-hand end is a
tail heavier than the family allows; below it, a tail that is too light.
Curvature through the middle is a shape problem, not a tail problem.
```

````{admonition} How to read the worm
:class: note
The worm is the Q-Q plot with the diagonal subtracted (van Buuren and
Fredriks 2001), which is what makes small departures visible at all. A
flat worm inside its band is a fit with nothing to explain. The shape
names the defect: a vertical shift means the location is off, a rising
or falling slope means the residuals are too spread out or too tight, a U
(or inverted U) means the skewness is wrong, and an S means the tails
are too heavy or too light. Passing a covariate splits it into one panel
per interval of that covariate, so the defect can be located:

```python
worm = model.plot_data("worm", X=frame, y=y, covariate="x", sample_weight=exposure)
```
````

```{admonition} How to read the PIT histogram
:class: note
The bars are the PIT values in twenty bins with a pointwise 95% binomial
band (Gneiting, Balabdaoui and Raftery 2007), so about one bin in twenty
leaves the band by chance on a calibrated model; a shape across bins is
the evidence. Flat is calibrated. A U shape means the predictive
distributions are too narrow — reality lands in the tails more often than
the model says. A hump in the middle means they are too wide. A slope
means a systematic bias in location.
```

For a family with a point mass — `TweedieLSS` has one at zero, and a count law
has one at every whole count — the transform
is *randomised* across the jump, which is what keeps it uniform; the payload
reports how many rows were randomised, and how many had to be clipped away from
0 or 1.

A CDF query is not likelihood admission. Positive continuous families return
zero at every finite threshold `y ≤ 0`, including in a vector that also has
interior thresholds, while fitting still enforces the family's declared
response support. Tweedie is different at zero: its CDF includes the atom.

## 2. Where is it wrong, and in which moment?

A Q-Q plot says *that* the residuals are wrong; it does not say where. Binned
checks do (Fasiolo, Nedellec, Goude and Wood 2020): cut the rows by a covariate
and look at the residuals' mean, standard deviation and skewness per bin, each
with a bootstrap band.

```python
check = model.check(frame, y, "x", sample_weight=exposure)     # column name or array
pair = model.check_2d(frame, y, "x", "z", sample_weight=exposure)
```

```{admonition} How to read a binned check
:class: note
Three rows of panels against the covariate: the mean should sit at zero,
the standard deviation at one, the skewness at zero, each within its
bootstrap band. A band clear of its reference marks both *where* the fit is
wrong and *in which moment*. A mean away from zero over part of the range
is a location term that has not been given enough freedom; a standard
deviation away from one is the scale predictor missing that covariate; a
skewness away from zero is a family that cannot bend that far, which is an
argument for a three-parameter family rather than for another knot. The
two-dimensional version shows drift in a joint region that neither
one-dimensional check reveals.
```

The same question, asked in the money units rather than in residual units, is
the actual-versus-expected table:

```python
table = model.actual_expected(frame, y, "band", sample_weight=exposure)
```

```{admonition} How to read actual against expected
:class: note
Per bin or level: the realised total `Σ w y`, the predicted total
`Σ w μ̂`, their ratio, and the standard error of that ratio under the
fitted law. Every number is a ratio of **sums**, never a mean of per-row
ratios. A ratio more than about three standard errors from one is a bin
the model is not paying for correctly. The `variance_law` field on the
payload names which law the standard error was read from, so a table built
on simulated variance is never mistaken for one built on a closed form.
```

Pass `above=` to ask the same table how many rows had an outcome above a given
amount against how many the model expects (the sum of each row's exceedance
probability; outcomes equal to the amount are not counted). Use `above=0` for
policies with a claim, `above=25_000` for large claims, or one amount per row
such as `above=frame["excess"]`. A model fitted to claims or cost per year with
exposure as `sample_weight` is asked per year too: `above=1.5 / exposure`
counts policies with two or more claims (halfway between one and two, so rate
rounding does not affect the count). Rows far in the tail keep a non-zero
expected count, ratio and standard error rather than dropping out of the table.
See [Check claim-free policies](check-claim-free-policies.md) for a worked
example by column.

```python
large = model.actual_expected(frame, y, "band", sample_weight=exposure, above=5.0)
```

In both `SuperGLM` and `SuperLSS`, checks grouped by a column (`by=`) place blank values in a trailing `(missing)` group for text and numeric columns alike (`actual_expected_table` and `SuperLSS.actual_expected` bin numeric columns into named ranges, whereas `compare(by=)` and `portfolio(by=)` group by distinct value), count rows above `above=` on blank rows as on any other group, and draw `(missing)` as the last bar in both plotting engines. Cross-validation folds, `clusters=` and direct calls to `worm.q_statistics` still require a non-blank label on every row; see [Rate policies with a blank value](rate-blank-values.md).

Calibration asks the four questions a review asks of the *whole* distribution
rather than of its mean:

```python
calibration = model.calibration(
    frame, y, thresholds=(5.0, 10.0), sample_weight=exposure
)
calibration.coverage      # realised coverage per interval level, overall and by decile
calibration.tails         # expected against realised exceedances per threshold
calibration.quantiles     # realised exceedance rate of each predicted quantile
calibration.reliability   # CORP reliability curve per threshold
```

```{admonition} How to read the calibration panels
:class: note
*Coverage*: the realised share of rows inside each central predictive
interval against its nominal level — a 90 % interval that holds 78 % of
rows is a model that is too confident, and the per-decile rows say for
which kinds of row (rows sharing a predicted value share a decile, so a
parameter with few distinct values has fewer, uneven deciles). *Tails*:
`Σ P(Y > t)` against the realised count, with a Poisson-binomial standard
error; this is the number a reinsurance conversation actually turns on. For a
model of claims per year weighted by exposure, `thresholds` (and
`posterior_bounds` exceedances) are read per year: a threshold of 1 means more
than one claim a year, whereas more than one claim regardless of exposure is
`actual_expected(..., above=1.5 / exposure)`. *Quantiles*: each predicted `p`-quantile
should leave `1 - p` of the rows above it. On a family with a point mass
(a Tweedie burn-cost model is mostly zeros) both of these are read on the
randomised PIT rather than on the response: a zero response would
otherwise count as inside every central interval whose quantiles sit on
the atom, and the 50 % interval would read 0.85 on an 83 %-zero book.
`calibration.calibration_law` says which reading was used
(`"response"` or `"randomised_pit"`). *Reliability*: the CORP diagram
of Dimitriadis, Gneiting and Jordan (2021) recalibrates the exceedance
forecast by isotonic regression, which chooses its own binning rather than
taking one from you; the consistency bands show how far a diagram can
stray while the forecast is in fact calibrated. A curve below the diagonal
at high forecast probabilities means the model over-predicts that event.
```

The worm plot's numeric companion is the set of Q-statistics of Royston and
Wright (2000): per interval, the standardised mean, variance, skewness and
kurtosis of the residuals, each ~ N(0, 1) under the null. `|z| > 2` in the
variance column of one interval and nowhere else is a scale term that needs a
covariate, and it says so without anyone squinting at a curve.

## 3. What drives each parameter?

```python
figures = model.plot()                      # one figure per parameter, keyed by name
scale_figure = model.plot(parameter="scale")
effect = model.term_inference("scale", "x")
```

`term_inference` sweeps one term over its training range with every other
covariate held at its training centre, and reports the effect on that
predictor's own link scale. The training centre is the median of a numeric
column that no term reads with levels, and otherwise the most frequent fitted
level, both ignoring missing values. So an integer-coded categorical, random
effect or factor smooth group takes its mode, not its median. A tie goes to the
level listed first in the fitted level order. A grouped categorical counts its
rows by group and is held at the group's most frequent label, chosen among the
labels every term reading the column fitted, when there are any. The surfaces in
section 4 fill any column the reference leaves out by the same rule, and sweep a
categorical covariate or factor smooth group over the same fitted levels.

The model keeps an owned copy of the positive-weight training rows for these
defaults. Excluded outliers and later edits to the caller's training frame do
not change the term range or reference values. An explicit `X_train=` still
uses the supplied post-fit frame, including its row index.

```{admonition} How to read a term panel
:class: note
The curve is the term's contribution to its parameter's linear predictor;
the filled band is the Bayesian pointwise interval of Marra and Wood
(2012), and the outlined one is the max-deviation simultaneous band of
Ruppert, Wand and Carroll (2003). Use the pointwise band to read one point
and the simultaneous band to make a claim about the whole curve — "the
effect is not flat" is a whole-curve claim, and the pointwise band will
tell you so too often. Where the link is a log-type link the payload also
carries `multiplier = exp(effect)`, which is the relativity a rating table
would print. A categorical term reports one entry per fitted level with the
reference level reading back as an exact zero. An ordered band declared
with `specials=` carries its special levels as extra entries, flagged in
`effect.special` and drawn in the flagged-point style, because their
coefficients live in a separate `<term>:special` block of the layout.
The simultaneous critical value is floored at the pointwise normal critical value,
so Monte Carlo variation can never make the
simultaneous band narrower than the pointwise band.
In `model.summary()`, the printed report shows special levels under `special levels`
measured from the base level (with their test against the ordered levels' average),
whereas the underlying `DataFrame` row `"<term> (special level)"` holds the contrast
against the ordered average (so `exp()` of that table entry is not the relativity to
the base). Its `note` column (printed as a line under the term) says `"absorbed by
<interaction>"` when a categorical's coefficients are aliased by a factor-smooth
deviation on the same feature: the coefficient is then a by-product to rebase, never
a number to read.
```

The summary over all parameters:

```python
summary = model.summary()
print(summary)
```

```text
╔══════════════════════════════ SuperLSS Results ══════════════════════════════╗
║ Family:                        Gamma    Rows:                         20,000 ║
║ Log-likelihood:            -35,806.6    Effective df:                   16.3 ║
║ Fit:                            REML    Converged:                       yes ║
╠══════════════════════════════════════════════════════════════════════════════╣
║ Term                  coef   std err        z    P>|z|   [0.025   0.975] Sig ║
╠══════════════════════════ mean: log link, edf 14.3 ══════════════════════════╣
║ The mean: the expected value of the response.                                ║
║ Intercept           0.8950    0.0105    85.56   <0.001    0.875    0.916 *** ║
║ x                [curve, chi2(7) = 4,589.9, p <0.001] ***                    ║
║                   edf 6.8, λ 5.8, error 0.012 to 0.041                       ║
║ z                [curve, chi2(5.4) = 216.1, p <0.001] ***                    ║
║                   edf 4.5, λ 272, error 0.011 to 0.025                       ║
║ band             [3 levels, chi2(2) = 0.3, p = 0.853]                        ║
║   high              0.0072    0.0146     0.50    0.620   -0.021    0.036     ║
║   low               0.0002    0.0145     0.01    0.989   -0.028    0.029     ║
║   mid                    0      base                                         ║
╠══════════════════════════ scale: log link, edf 2.0 ══════════════════════════╣
║ Coefficient of variation (CV): standard deviation ÷ mean. A positive         ║
║ coefficient raises scale, which widens the spread.                           ║
║ Intercept          -0.4008    0.0045   -89.90   <0.001   -0.409   -0.392 *** ║
║ x                [curve, chi2(1) = 1,478.8, p <0.001] ***                    ║
║                   edf 1.0, λ 2.0e+10, error 2.4e-05 to 0.0077                ║
╚══════════════════════════════════════════════════════════════════════════════╝
```

How to read the report:

- **Fit line:** `given smoothing` means fixed `lambdas=`, `ML` means no smoothed term,
  and `, binned` means `discrete=True`; fit-wide notices (non-convergence, truncated or
  censored rows, post-fit edits or repairs, unavailable corrected errors) print once
  under the heading.
- **Intercept:** the linear predictor with every factor (including ordered factors) at
  its base level, every curve at its training average, and every `Numeric` slope at `0`.
- **Term tests and curves:** each term's line tests whether it has any effect (Wood
  2013 for curves, spline-backed ordered factors and random effects; a simulated
  restricted likelihood ratio for `"fs"` curves by level; Wald chi-square for factors,
  non-spline ordered factors, cells and slopes). `no test` appears for `"fs"` curves
  under case weights other than 1, a searched change point, a separated base or
  all non-base levels separated, collinear terms, a common curve beside an `sz` smooth,
  a random effect on a parameter with a limit (such as `theta`) where part of the term
  sits near its limit, or a post-fit repair. Where some levels or cells are dropped on their own alongside
  others with standard errors, the test covers the others and notes how many it leaves
  out. Under a smooth, `edf` and `λ` appear, plus `error a to b`
  (smallest to largest standard error along the curve) on an ordinary curve or
  polynomial (not ordered factors, curves by level or surfaces).
- **Levels, cells, slopes and knots:** each line is the link-scale contrast against the
  base (matching `term_contributions(se_fit=True)` in coefficient and standard error);
  under a log link, `exp(coef)` is the rating-table relativity (`exp(-coef)` for
  negative binomial `theta` overdispersion). Ordered levels and a `Numeric` term's
  `(missing)` line omit z and p; searched change points omit intervals too. Beside an
  interaction, a factor's levels and test hold at the other factor's base level, at `0`
  of a `Numeric`, or at a curve's training average — read the interaction's test line
  too. Omitted interaction cells (up to three named, then `and N more`) have no training
  row combining both levels, or hold every row of one level.
- **In place of an error:** `SEP: no finite estimate` marks a boundary-only level or
  cell (excluded from the test) or a level whose cell at the other factor's base has
  none; when the **base level** itself lies on the boundary, every other level and the
  intercept print `SEP`, the term prints `no test`, and the note asks for a healthy
  base. `not determined by the training rows` marks an aliased coefficient (dropped on
  its own by the fit, or collinear with another term, an `sz` smooth with a thin level,
  or the intercept). A level or cell dropped on its own is left out of the term test
  with a note when other levels or cells have standard errors; one tied to another term
  makes the term print `no test`. `no training rows: read as the base` marks a declared
  level absent from training.
- **Underlying `DataFrame`:** ten columns (`parameter`, `term`, `edf`, `lambda`,
  `statistic`, `rank`, `p_value`, `estimate`, `se`, `note`) with one row per intercept
  and per term, plus rows for special levels, non-categorical `(missing)`, jumps, kinks
  and each curve of a curve-by-level interaction. On a `(special level)` row, `estimate`
  is against the ordered levels' average (not the base, so `exp()` is not the base
  relativity). Call `summary.copy()` to view the raw columns.

A random effect's row asks whether its levels differ at all. Its levels are
shrunk, so the statistic is read against what shrinkage leaves rather than
against one degree of freedom per level: `rank` is the effective degrees of
freedom, which is what the statistic would average if there were no effect
(Wood 2013, *Biometrika* 100(4)). With no effect the p-value is below 0.05 in
about 5% of fits, and it is large where the fit puts the variance at zero. On a
parameter with a limit such as negative binomial `theta`, when part of the term sits
near the Poisson limit the test has no valid null distribution, so the p-value
is left blank with a note to compare the fit without the term (even if another
group has real extra spread).

````{admonition} The training frame
:class: note
Term grids and covariate sweeps need the positive-weight training rows the
model was fitted on. The fitted model keeps its own copy in memory, but it
is not saved when you pickle or dump the model with `joblib`. After
reloading, pass `X_train=` to `summary()`, `term_inference()`,
`term_test()`, `plot()`, `risk_curves()`, `mean_curve()` or
`density_fan()`:

```python
import joblib

joblib.dump(model, "model.joblib")
restored = joblib.load("model.joblib")
restored.summary(X_train=frame)
restored.term_inference("mean", "x", X_train=frame)
```
````

Bands and tests treat the smoothing parameters as fixed at their fitted
values by default. Passing `covariance="corrected"` adds the first-order
smoothing-parameter correction of Wood, Pya and Säfken (2016). On families
with smooth curvature, default `fit_reml()` already finishes with Newton
steps (`outer="efs+finish"`), so a stationary fit can use its published
smoothing Hessian or recompute it once from the retained training rows
without changing stored fit state. If smoothing did not stop at a
stationary point — for example after `outer="efs"`, or on a plateau — the
correction is computed about the fitted smoothing parameters and a
`ConvergenceWarning` notes that it is not centred on a stationary maximum
(refitting with `outer="efs+newton"` or `outer="efs+stationary"` can reach
one).

When no correction can be formed — a model fitted with `retain_rows=False`
and no published smoothing Hessian, an unconverged coefficient fit, a
binding shape rule, or a smoothing Hessian that fails its numerical check —
the fixed covariance is returned with a `ConvergenceWarning` naming the
cause, and bands and draws report `covariance_kind="fixed"` (a hand-edited
model raises `ValueError` instead). If the fit replaced an indefinite final
curvature with Fisher information or the nearest positive semidefinite
matrix, the correction uses that replacement too and warns. Multi-panel
calls (`plot()` and `summary()`) compute the correction once for the whole
call rather than term by term.

For robust standard errors by row or by cluster across all parameters jointly
(holding smoothing fixed), compute `robust = model.sandwich_covariance(cluster=...)`
and pass `covariance=robust` to `summary()`, `term_inference()`, `term_test()`,
`predict_link()`, `term_contributions()`, `mean_interval()`, `posterior_draws()`,
`posterior_bounds()` or `plot()`. Unpenalised blocks keep Wald tests when the
cluster count allows, while penalised terms keep standard errors and bands without
robust p-values; clustered covariance is unavailable beside a `RandomEffect` or
`FactorSmooth`.

## 4. What does it mean for a policy and for a book?

The parameters are not the story a business reads. These four views turn a
fitted law into statements about a policy and about a book.

```python
reference = {"z": 0.0, "band": "mid"}
curves = model.risk_curves(reference, "x", quantiles=(0.5, 0.9, 0.99))
fan = model.density_fan(reference, "x")
```

Density fans support continuous families. A family declaring atoms raises
`NotImplementedError`: the CDF's left limit alone cannot enumerate a complete
atom payload. The response grid must be finite and strictly increasing; a
numerically unresolvable grid or nonfinite differenced density raises
`ValueError`.

Both surfaces accept predictor-keyed `offsets=` and positive `weights=` per
**swept point**, after the numeric grid or categorical levels determine its
length. These weights select each point's prior-weighted response law, as in
`risk_curves`; they default to the unit law and are not training-row counts.
A family without the required weighted CDF/quantile methods refuses non-unit
weights.

```{admonition} How to read the risk curves and the density fan
:class: note
The curves are predicted quantiles of the **response** along one covariate,
with everything else held at a reference row, each with a posterior band
from one shared draw set (so the curves are coherent with one another, not
independently simulated). A median that barely moves while the 99th
percentile doubles is the whole argument for modelling the scale: the
average policy is unchanged and the tail is not. The density fan shows the
same sweep as a whole conditional density per point, which is where a shape
change — mass moving into the tail, a mode splitting — becomes visible at
all.
```

```python
spread = model.parameter_spread(frame, threshold=25.0, sample_weight=exposure)
spread.identically_predicted    # per prediction bin: n, the mean prediction, and the tail-risk spread
```

With frequency semantics, the spread matches literal replication:
equal-count bins of the predicted mean, linear-interpolated percentiles, and
integer histogram counts. Rows of one prediction, and so a row's copies, always
share a bin; tied predictions give uneven bins, and the table lists the filled
bins under their index. Large counts stay compact. With prior semantics the
bins, percentiles, and histogram counts use retained physical rows, while mean
predictions are weighted.
`parameter_spread` and `portfolio` accept `offsets=` aligned to the input book.
Zero-weight rows are removed before prediction or simulation, together with
their offsets and external segment labels; call-time weights belong to this
book, independently of the original training rows.

```{admonition} How to read the spread
:class: note
Rows are binned by predicted mean, so a bin groups rows whose predicted means
are close.
Within each bin the table reports the 5th and 95th percentiles of
`P(Y > threshold)` and their ratio. A ratio of 20 says that among rows a
mean model predicts almost alike, one is twenty times likelier to breach the
threshold than another. That number is invisible to a mean model by
construction: it is the quantity the second predictor exists to see.
```

```python
book = model.portfolio(frame, by="band", sample_weight=exposure)
book.total_quantiles       # median, 90th and 99th percentile of the simulated book total
book.by_segment            # the same per segment, means summing to the book mean
```

```{admonition} How to read the portfolio total
:class: note
Each row is simulated on its own predictive law and the draws are summed
across rows, so the reported quantiles are of the **book** total and carry
the dependence the shared coefficient draws induce — which is why the book
99th percentile is not the sum of the rows' 99th percentiles. With prior
weights, what the book pays is `Σ w y`: the rate times the exposure that
bought it.

For families with a single log-linked mean parameter (`PoissonLS`, `GammaLS`,
`TweedieLSS`, `NegativeBinomialLS`, mean-parametrised `LogNormalLS`, and
log-linked `GaussianLS` or `StudentTLSS`), simulated totals centre on the weighted sum of
`predict` rather than carrying the `exp(v / 2)` normal-draw inflation from
thin levels, so on Poisson training rows `total_mean` matches the observed
total. When a random effect is present, each row retains a family-specific
share of the random effect's link-scale variance given the other coefficients:
`0` for Poisson, `1` for Gamma, the variance power minus `1` for Tweedie,
`mean / (mean + theta)` for negative binomial, `1/2` for log-normal and `-1`
for Gaussian and Student-t (holding 88% to 90% coverage of 90% intervals for future totals
in controlled simulations). Totals of a `Hurdle` over `GammaLS` and of `ZIP`,
`ZINB` and `ZIT` (each in its default overall-mean form) are centred in the
same way: the Gamma hurdle uses Gamma's share, and each zero-inflated family
uses a share near its base family's. Other families — including generalised
gamma, two-piece log-normal, tied zero-inflated models, base-form zero laws and
other hurdles — keep uncentred normal draws, which average `exp(v / 2)` times
`predict` where `v` is the row's link-scale variance.

For `LomaxLSS`, draws are normal on the tail index (`1 / shape`) rather than on
`log(shape)`, matching `GeneralizedParetoLSS`, with any negative index clamped
at `0` (the exponential limit). A draw with tail index `1` or more has no finite
mean, which can occur with few rows on a heavy tail: `mean_interval` then has an
`inf` upper end and `total_mean` does not settle across draws, so read the
median and quantiles of the total instead (`portfolio` warns with the share of
affected draws). Keeping `scale / shape` at its drawn value shifts each row's
drawn `scale` slightly with its own `shape`, even when `scale` is shared across
rows or fixed by an offset. Intervals for the mean, a ratio of group means and
the total still match parametric refits; for uncertainty on `scale` alone, call
`posterior_bounds(X, ("parameter", "scale"))` rather than a custom function over
the joint draws.

`posterior_bounds` keeps uncentred draws for every family, so the
sum of its `mean` column is not the portfolio total: use `portfolio`.
```

Under all four sits one primitive, and you can call it directly for any
quantity:

```python
bounds = model.posterior_bounds(
    frame, ("quantile", 0.99), level=0.9, n_draws=1000, sample_weight=exposure
)
draws = model.posterior_predictive(frame, 200, sample_weight=exposure)
total = model.posterior_predictive(frame, 500, reduce="sum", sample_weight=exposure)
```

A few rules apply across these draw-based checks:

- **Levels never seen in training** (for a `RandomEffect` or `FactorSmooth(basis="fs")`): one warning names the level, and each draw samples one between-level effect shared across all rows of that level (different unseen levels draw independently). Intervals are therefore wider, and on a log link the draws' mean sits around `exp(tau^2 / 2)` times `predict` — where `tau^2` is the estimated link-scale variance between levels (`1` divided by the term's smoothing parameter, such as `smoothing_parameters_["mean:site#wiggle"]`) — including inside `reduce="sum"` and `portfolio` over unseen levels. That sits closer to the average unseen level than `predict` except on sparse counts averaging under about one claim per level (where the draws' mean is 1.19 times the true average against 0.87 for `predict`), and is not the average itself; see [A level the book never had](how-sure-is-a-quote.md#a-level-the-book-never-had) for how to calibrate against the book. Known levels draw only from the fitted parameter posterior.
- **Undetermined rows**: `posterior_bounds` leaves `mean`, `sd`, `lower`, and
  `upper` as `NaN` on rows whose parameters are undetermined by training data —
  keeping `estimate` (the fitted model's value) — with one warning naming the
  cause, while all other rows answer just as when scored alone.
  `posterior_predictive` and `portfolio` emit the same warning and still draw
  those rows, except in the held-parameter cases below.
- **Levels or pairs with only zero responses in `mean`**: in
  `posterior_predictive` and `portfolio`, rows whose `mean` is scored at a
  categorical level or pair whose training responses are all 0 (including an
  unseen level routed to such a base level) keep their fitted value (near 0) in
  every draw, because that effect has no finite estimate. **The simulated total
  does not carry the risk of those rows** — they add neither expected claims nor
  spread, however many rows there are, so do not read those draws as a posterior
  for that segment. One warning and `portfolio(...).held_rows` report how many
  rows were held. Merge each affected level (or the base level, when an unseen
  level is routed there) with a level that has responses above 0, or fit the
  term as a `RandomEffect` with `fit_reml()`, and refit, to include their risk.
  A numeric term whose responses above 0 all lie at one value (such as a 0/1
  indicator or start year) is held in the same way on its zero-response rows;
  drop the column and refit to include their risk.
  Free levels (`specials=`) of an ordered factor with only zero responses, and
  multi-factor level combinations that separate jointly, are held in the same
  way.
- **Levels with only zero responses in `theta` (and non-mean range refusals)**:
  in a `size` predictor (`theta`) outside count hurdles, a level (or numeric
  indicator, per-level slope or ordered special level) whose matching training
  responses are all 0 has no finite estimate of `theta` — the fit pushes it
  towards 0 — while the `mean` can still be estimated. Under the default
  unfloored log link, `posterior_predictive` and `portfolio` draw those rows as
  Poisson counts at the predicted mean, so their average agrees with `predict()`;
  **any extra spread beyond Poisson on those rows is omitted from the total.**
  One warning names `theta` and counts those rows, and with
  `parameter_uncertainty=True` `portfolio(...).held_rows` counts them under
  `"theta"`. Merge each affected level with one that has responses above 0 or
  remove the term from `theta` and refit (and add the term to `mean` too if
  lower counts are expected there). Where another term determines `theta` on
  those rows, draws use the fitted negative binomial law; where a fit-time cap
  or link floor keeps `theta` finite, draws hold `theta` at its fitted value.
  Whenever a draw leaves a non-mean parameter's supported range — such as a
  single-observation
  level driving a `LogNormalLS`, `GaussianLS`, or `TwoPieceLogNormalLSS` `scale`
  to its floor — draws are refused; when that parameter has `Categorical` terms,
  the error names the parameter and the categorical levels on the first affected
  row so you can remove the term from that parameter or merge that level and
  refit.
- **Undetermined scalar `theta` (`NegativeBinomialLS`)**: in
  `posterior_predictive` and `portfolio`, when `theta` is a single intercept
  with the default unfloored log link and its log-scale standard error is
  missing or above 1, every draw keeps `theta` at its fitted value on every row
  while the mean is drawn as usual, with one warning and
  `portfolio(...).held_rows` counting every row under `"theta"`. This means the
  data do not determine `theta` — for example on a small book or one with little
  overdispersion — not that overdispersion is absent. On a small book with real
  overdispersion, predictive intervals omit `theta`'s parameter uncertainty and
  can hold next year's total a few percentage points less often than their
  nominal level (a 90% interval held 84.8% against 87.7% with `theta` drawn on
  simulated small overdispersed books). To test sensitivity to another fixed
  `theta` (here `1.0`), pass a link-scale offset:
  `model.portfolio(frame, offsets={"theta": np.log(1.0) - model.predict_link(frame)["theta"]})`.
  When `theta` has terms under the default log link, rows whose log-scale
  standard error is missing or above 1 instead draw `1 / theta` along its tangent
  and floor it at `0` (the Poisson limit), so Poisson-like groups produce
  Poisson predictive draws while groups with real extra spread keep their
  uncertainty.
- **Combining two models**: if you multiply draws from two separate models draw by draw, pass two different `seed` values so their draws stay independent.

`quantity` may be `("parameter", name)`, `("quantile", p)`,
`("exceedance", t)`, `("expected_shortfall", p)` or any callable of the `(m, k)`
parameter matrix, so a derived quantity gets a posterior interval without any
new machinery.

Expected shortfall is nevertheless a family-owned capability, not generic
quantile quadrature. `GaussianLS`, `GammaLS`, `LogNormalLS`,
`GeneralizedGammaLSS`, `GB2LSS`, `GeneralizedParetoLSS`, `LomaxLSS`, `SHASHLSS`, `GammaMixtureLSS`, `BetaLSS`, `StudentTLSS` and `BoxCoxTLSS` implement the certified unit
law through `ExpectedShortfallFamily`; only Gaussian, Student-t and gamma also implement
the non-unit prior-weighted law. `TweedieLSS`, both two-piece families,
`NegativeBinomialLS`, `PoissonLS`, `ZIP`, `ZINB`, `ZIT`, `Hurdle` and `LogLogisticLSS` refuse the named quantity. Structural support does not
promise that every float64 tail is resolvable: Gamma, log-normal and
generalized-gamma rows refuse when their numerical tail certificate fails.
Generalized-gamma location form returns `+∞` when the first moment does not
exist, while mean form rejects that cell as outside its model; the same holds
for `GB2LSS`, and `BoxCoxTLSS` returns `+∞` where the mean does not exist. Named posterior
bounds require finite plug-in values and finite values on every posterior draw,
and refuse instead of reducing an interval containing infinities.

## 5. How do candidates compare?

Proper scores, and only proper scores: a rule is proper when the true
distribution is the one that optimises its expectation, which is what makes a
lower average evidence rather than an artefact (Gneiting and Raftery 2007).

```python
scores = model.scores(frame, y, which=("log", "crps"), sample_weight=exposure)
comparison = model.compare(other_model, frame, y, which="log", by="band")
comparison.overall     # mean difference, its standard error, the paired t and n
comparison.by_segment  # the same per segment
```

```{admonition} How to read a score comparison
:class: note
The comparison is paired row by row, so its standard error is that of the
mean *difference* and not of two independent means — this is the difference
between a comparison that resolves and one that never leaves the noise. A
negative mean difference favours the model the method was called on. The
per-segment table says whether the win is broad or comes from one corner of
the book; a candidate that wins overall and loses on the largest segment is
a candidate to look at again.
```

To score a model on rows no fit has seen, across the whole book, cross-validate
it. Each fold fits on its training rows, choosing its own smoothing, and is
scored on its held-out rows:

```python
from sklearn.model_selection import KFold

from superglm import cross_validate

folds = cross_validate(
    model, frame, y, cv=KFold(5, shuffle=True, random_state=7),
    sample_weight=exposure, fit_mode="fit_reml", return_estimators=True,
)
folds.fold_scores    # one row per fold: its scores, EDF, fit time and convergence
folds.mean_scores    # "nll" (the log score), "crps", "gini" and "actual_expected"
folds.pooled_scores  # nll, crps and actual_expected over all held-out rows, as ratios of sums
```

For a `SuperLSS` or `Splice`, declare offsets on the model before calling
`cross_validate` rather than passing `offset=` (see
[Specify offsets in distributional predictors](specify-distributional-offsets.md)).
The `"nll"` of a `SuperLSS`, a `Splice` and a `SuperGLM` are the same quantity,
so candidates can be compared on the same folds. `std_scores` says how far the
folds spread. It is not a standard error of the mean, because the folds share
training rows (Bates, Hastie and Tibshirani 2024). Pass the result to
`superglm.editor.edit(model, cv=folds)` to see it in Cross-validation, under
Assess, with each term drawn by fold.

A `Splice` takes the same `cross_validate` call. Each fold refits the whole
splice on its training rows at its declared threshold, tail family and method,
and scores the whole spliced distribution on its held-out rows. To compare
candidate thresholds, run one `cross_validate` per threshold on the same folds.

### Cross-validate censored or truncated rows

For a `SuperLSS`, `cross_validate` accepts `truncation=` and `censored=` in the same forms as
`SuperLSS.fit`: each fold fits on its training rows under their truncation and censoring bounds
and scores its held-out rows under theirs. In the example below, 1,500 parts are observed until
they fail or monitoring stops, and about two-fifths are still running at the end of observation:

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold

import superglm as sg

rng = np.random.default_rng(4)
parts = pd.DataFrame({"load": rng.uniform(0.0, 1.0, 1500)})
life = rng.lognormal(4.0 - parts["load"], 0.5)  # days until each part fails
watched = rng.uniform(20.0, 60.0, 1500)  # days each part was watched
days = np.minimum(life, watched)
running = life > watched  # only known to last longer than `days`

folds = KFold(5, shuffle=True, random_state=7)
for family in (sg.LogNormalLS(), sg.GammaLS()):
    model = sg.SuperLSS(family, mean=[sg.s("load")])
    result = sg.cross_validate(model, parts, days, cv=folds, censored=running)
    print(type(family).__name__, round(result.pooled_scores["nll"], 4))
```

```text
LogNormalLS 2.5131
GammaLS 2.5179
```

`LogNormalLS`, which generated the data, achieves the lower held-out negative log-likelihood.
Without `censored=`, every censored end-of-monitoring time is treated as a failure, and `GammaLS`
scores lower instead (`3.7031` against `3.7116`).

- **The score:** `"nll"` is the default and the only built-in score when any positive-weight row
  carries effective bounds. A complete row scores minus the log of its density or probability
  mass, a censored row minus the log probability of its censored interval, and a truncated row
  adds the log probability of its truncation window. Fold totals are pooled in the same units as
  for complete rows.
- **Why other built-in scores are refused:** `"crps"`, `"gini"` and `"actual_expected"` treat a
  recorded limit as an observed outcome, so the data-generating model need not score best. Common
  adaptations of CRPS and ranking measures to censored data can also favour a wrong model (Rindt
  et al. 2022).
- **What the score assumes:** each row's censoring or truncation limit tells nothing about the
  outcome beyond the covariates (Diks, Panchenko and van Dijk 2011; Rindt et al. 2022). Nothing
  beyond the largest censoring limit is tested, so two models that differ only in that upper
  region receive the same score.
- **Compare on matched folds:** compare candidate models only on the same rows, bounds and folds.
- **Custom scorers:** a callable in `scoring=` does not receive `truncation` or `censored`. Keep
  per-row bounds in extra columns of `X` that no model term uses so the callable can read them
  from its `X` slice, such as `X["running"]`.
- **Out-of-fold predictions:** `oof_predictions` comes from `predict` on the full, unbounded law
  (the conditional mean, or the median for `BoxCoxTLSS`), not the distribution restricted to the
  observed window.
- **Ineffective bounds:** bounds that exclude no probability mass on any positive-weight row
  count as absent and leave all built-in scores available — for example `truncation=(None, None)`,
  `censored=False`, `truncation=(0, None)` on a positive continuous family, or a lower bound below
  `0` on counts and `TweedieLSS`. On counts and `TweedieLSS`, `truncation=(0, None)` excludes the
  zero point mass and therefore remains an active bound.
- **Preflight refusals:** malformed or wrong-length bounds, responses outside their truncation
  window, rows assigned zero probability by the family (such as a positive continuous outcome
  left-censored at `0`, named by its input row position), families that fit complete rows only,
  and folds whose training rows `fit` refuses for their bounds are all refused before the first
  fold is fitted.

`SuperGLM` and `Splice` do not accept `truncation=` or `censored=` in `cross_validate`. For a
`Splice`, fit censored rows with `splice.fit_reml(..., censored=...)` and score a held-out split
with `splice.scores(X, y, which=("log",), censored=...)`.

The continuous ranked probability score is available in closed form for the
Gaussian, Student-t, gamma, log-normal, generalized gamma, GB2 (where the upper
tail index exceeds 1.1), Tweedie and negative binomial
families (the catalogue of Jordan, Krüger and Lerch 2019; for the negative
binomial, Wei and Held 2014) and by quantile-score integration for other supported families.
Numeric integration requires `DistributionFunctionFamily` plus an established
bound or correction for its omitted tails. Finite `VarianceFamily` values give
such a bound; prior-weighted rows require the corresponding
`variance_prior_weighted` value for their retained weights. The scorer also
implements explicit tail corrections for `GeneralizedParetoLSS`, `GB2LSS` and negative-Q
`GeneralizedGammaLSS`, and delegates to `BoxCoxTLSS`'s own log-probability CRPS integral
(finite where the upper tail index exceeds `1/2`). Infinite variance alone does not imply infinite CRPS.
A CDF/quantile-only law without an applicable tail bound raises
`NotImplementedError`: a finite grid cannot determine the existence or size of
an unseen tail. A family without a CDF and quantile has no numeric
CRPS. The numeric quantile-score integral does not support count laws:
`NegativeBinomialLS` uses its closed form by default and refuses
`method="numeric"` and `thresholds=`; use `superglm.crps_by_threshold` to
evaluate threshold scores by count.
Its CRPS refuses a response of 2**53 or more, and a law whose size is below
about 1e-154 of its mean, which binary64 cannot score. Every available score follows the
fitted weight contract. Under prior semantics the weight changes the row's
predictive law and comparisons aggregate the retained physical rows. Under
frequency semantics the predictive law is the unit-weight law and `w` is
literal replication mass. This replication rule covers CRPS, threshold-weighted
CRPS, Murphy curves, paired standard errors and the quantiles that choose the
default Murphy threshold grid, not only the log score.

The numeric scorer integrates finite quantile panels split at the response and
threshold, and includes or bounds the omitted **quantile-score** tails (including
their endpoint/response terms). Separate tail and finite-panel budgets use
`sqrt(float64 epsilon)` scaled by the predictive IQR, distance of the clamped
response from the clamped median, and current score, without a one-unit absolute
floor. Starting at `n_nodes`, at most three doublings check panel convergence.
Agreement between successive panel estimates is a numerical diagnostic, not a
rigorous quadrature error enclosure; the analytic omitted-tail bounds have a
separate justification. A supported finite score whose tail bounds, quadrature,
or required numbers cannot be resolved raises `ValueError`.

For generalized gamma in location coordinates, negative `Q` gives finite CRPS
exactly when `sigma * abs(Q) < 2`; the mean already diverges at one. Divergent
rows return `+inf` for finite responses and finite thresholds, mixed correctly
with finite rows. Mean parametrisation retains its existing finite-mean domain.
The compact heavy-tail evaluator uses an incomplete-gamma series where its
argument is at most one and may refuse extreme finite responses beyond its
upper integration endpoint. It also refuses nonzero `abs(Q) < 1e-8`, where the
family uses a log-normal approximation, and unrepresentable finite tails.
These are explicit numerical limits, not a claim that the finite score diverges.

When the decision is about the tail, score the tail:

```python
tail = model.scores(frame, y, which=("crps",), thresholds=(25.0,))
```

which is the threshold-weighted CRPS of Gneiting and Ranjan (2011). Choose the
threshold before looking at the data; it is a weight function, not a knob. For
threshold `t` the score is `integral_t^infinity (F(z) - 1{y <= z})^2 dz`, computed
by clamping **both** the response and predictive quantiles to `t` (the
transformation identity of [Allen, Ginsbourger and Ziegel, Proposition 1](https://arxiv.org/pdf/2202.12732)).
Responses at or below `t` therefore have the same score. `t=-inf` follows the
unweighted numeric path exactly, while `t=+inf` scores zero on a valid scoring
call, including for a divergent heavy tail. NaN thresholds and nonfinite
retained responses still refuse; finite responses below predictive support
remain valid scoring inputs.

```{admonition} How to read the Murphy diagram
:class: note
Ask for it with `murphy_quantile=`. Every consistent scoring rule for a
quantile is a mixture of elementary scores, one per threshold (Ehm,
Gneiting, Jordan and Krüger 2016), so plotting the two candidates'
elementary scores against the threshold shows *where* one wins. A curve
below the other everywhere means the win holds for every user of that
functional, whatever their loss; curves that cross mean the ranking depends
on the threshold you care about, which is a finding and not a failure.
```

For step-by-step visual guides to the main diagnostic charts — and a map from
each modelling question to the chart that answers it — see:

- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
- [Read a reliability diagram](read-reliability-diagram.md)
- [Read a Murphy diagram](read-murphy-diagram.md)
- [Read claim-body choice](read-claim-body-choice.md)
- [Read CRPS by threshold](read-crps-by-threshold.md)
- [Compare an old model with new data](compare-an-old-model-with-new-data.md)
- [Read an exceedance reliability diagram](read-exceedance-reliability.md)
- [Read a threshold stability plot](read-threshold-stability.md)
- [Read the tail checks](read-tail-checks.md)
- [Read a return-level plot](read-return-levels.md)
- [Read a centile fan](read-centile-fan.md)
- [Read posterior curves](read-posterior-curves.md)
- [Read the offset check](read-the-offset-check.md)

## Weights: rates are ratios of sums

Whenever the suite reports the mean of a rate over a group of rows — a decile, a
bin, a level, a segment, a predicted-mean bin, a portfolio segment — it
computes

$$\frac{\sum_i w_i y_i}{\sum_i w_i} \quad\text{and}\quad \frac{\sum_i w_i \hat\mu_i}{\sum_i w_i},$$

never the mean of per-row ratios. For a burn-cost target with exposure weights
this is total cost over total exposure; for claim-level severity with unit
weights it reduces to the plain mean; for a gamma fitted on per-claim averages
with count weights it is total cost over total claims. One helper does this for
every builder, so no table can take the wrong mean by accident. Quantities that
are not rates — quantile residuals, PIT values, coverage indicators — are
averaged with the replication weights only.

Which slot a `sample_weight` reaches depends on the model's declared
`weight_semantics`:

| Method | Under `"prior"` | Under `"frequency"` |
|---|---|---|
| `residuals` | inside each row's own law; one value per retained row | one value per retained row, from the unit law; the count is not expanded |
| `check`, `check_2d`, `calibration` | inside each row's own law; each retained row is one occurrence | replication: a row with count `w` is `w` occurrences of the unit law |
| `actual_expected` | inside each row's own law, and as the aggregation weight of its sums | replication: a row with count `w` enters its sums `w` times |
| `scores`, `compare` | every requested score that the family supports reads the prior-weighted row law; comparisons give each retained physical row one observation | every requested score that the family supports reads the unit law and uses `w` as literal replication mass, including tail scores, Murphy diagrams, paired standard errors and default thresholds; unsupported score or quantile requests refuse |
| `posterior_bounds`, `posterior_predictive`, `portfolio` | inside each row's own law — a policy at a fifth of a year's exposure is simulated on its own law | refused: a replication count is not part of a row's law, so expand the rows or declare prior semantics |
| `parameter_spread` | both: it weighs the ratio of sums *and* it is part of the law; retained physical rows determine bins, percentiles and histogram counts | literal replication for bins, counts, percentiles, histograms and weighted means; each copy keeps the unit row law |

The sampling checks (the PIT histogram, Q-Q, worm, binned checks, CORP
reliability and the randomised coverage and quantiles) read occurrences, not
rows, and they have a cap. Above 100,000 occurrences (retained prior rows, or
the total of the frequency counts) they read a reproducible subset of 100,000
occurrences drawn without replacement, so no occurrence is read twice and no
row more often than its count. Continuous coverage and the tail totals read
every row with its weight. `residuals()` returns one value per retained
physical row and does not expand frequency counts, so its array lines up with
your rows, not with the occurrences the sampling checks read.

A family that cannot express its weighted law refuses rather than quietly
inverting the unit-weight one. A comparison between candidates with different
weight semantics likewise refuses whenever any retained weight is not exactly
one. Zero-weight rows are omitted from every calculation; input-aligned score
tables mark their positions as `NaN`, while comparison summaries remove them.
They also leave the fit and residual payload, and a covariate passed beside `X`
is cut with them.

For comparisons, `a_offsets=` and `b_offsets=` supply each candidate's own
predictor-keyed offsets, including when predictor names differ. `offsets=`
remains shared shorthand; mixing it with either candidate-specific mapping
raises `ValueError`. Both candidates remove the same zero-weight rows before
validating retained offset values and computing scores or Murphy forecasts.

## Truncated and censored rows

A model fitted with `truncation=` or `censored=` (see
[Truncated and censored rows](fit-a-distributional-model.md#truncated-and-censored-rows))
needs the same bounds when its training rows are checked. Pass them to
`residual_set`, `residuals`, `check`, `check_2d`, `scores` and the diagnostic
plots when the family supplies the required distribution functions. All scalar
families except `BetaLSS`, `GammaMixtureLSS`, `PoissonLS`, `ZIP`, `ZINB`, `ZIT`
and `Hurdle` (which take no bounds) support bounded joint log likelihood and log
scoring. Residuals of bounded rows are refused for the two families with point
masses, `NegativeBinomialLS` and `TweedieLSS`; for counts seen only above zero,
[Check claim-free policies](check-claim-free-policies.md) shows the direct
check `(F(k) - F(0)) / (1 - F(0))` using `predict_cdf`. For supported
continuous families, a truncated row's PIT is read inside its window and a censored
row's is drawn at random beyond its bound, so the PIT of a well-fitted model is
uniform. Without them every row reads as complete and the PIT is not uniform
even for the right family; each method warns when that happens. Because bounded rows
have no complete actual total to compare, `offset_check` refuses them (see
[Read the offset check](read-the-offset-check.md#how-to-run-the-check)). For bounded
rows `scores` gives the log score only, so ask for `which=("log",)`. To choose between models on
held-out bounded rows, pass `truncation=` and `censored=` to `cross_validate` (see
[Cross-validate censored or truncated rows](#cross-validate-censored-or-truncated-rows)).

The same endpoint convention applies to fitting and scoring:
`lower < Y <= upper`, right-censored `Y > c`, left-censored `Y <= c`. In
particular, a lower bound of zero excludes a zero atom. A nonunit prior weight
changes the predictive row law only for Gaussian, Student-t, Gamma, NB and Tweedie;
frequency mass repeats the complete normalized score once per represented row.

One-sided censored data can have no finite optimum. A small optimization
residual does not establish that an effect is identified: read separation
warnings as well as `result_.coefficient_converged`, summary notes and
`diagnose()`. The separation scan runs for families that declare the relevant
recession, NB and Tweedie among them.
If a coefficient fit stops early, its accepted iterate and convergence
disclosure are returned. Numerical range/work refusals during trial evaluation
are distinct from impossible observed events and from successful convergence.

## Payloads without figures

Every payload is JSON-clean, so a front end can draw what the model computed
without holding the model:

```python
import json

payload = model.plot_data("qq", X=frame, y=y, sample_weight=exposure)
json.dumps(payload)          # succeeds: lists, floats and nulls only
```

`kind` is one of `"qq"`, `"worm"`, `"pit"`, `"binned"`, `"actual_expected"`,
`"calibration"`, `"scores"`, `"comparison"`, `"term"`, `"risk_curves"`,
`"density_fan"`, `"spread"` and `"portfolio"`, and the keyword arguments are
those of the method that builds it. Each payload carries what was asked of it —
levels, seeds, bin edges, draw counts — so the figure is reproducible from the
payload alone.

Both rendering engines are available and only the one asked for is imported:

```python
figure = model.plot_diagnostics(frame, y, engine="plotly")
grid = model.plot(parameter="mean", engine="plotly")
```

## Cost

Residual and calibration costs are approximately linear in the number of rows.
Posterior bounds, portfolio simulations, and Q-Q envelopes additionally scale
with the requested draw count. Tweedie quantiles require numerical inversion of
the compound Poisson–gamma distribution and are consequently more expensive
than closed-form Gaussian or Gamma functionals. Reduce `n_draws`, or evaluate
bounds on a representative row sample, when a draw-based diagnostic is too
expensive. The Tweedie evaluator refuses a result when its omitted Poisson-tail
mass cannot be certified below its numerical tolerance.

## Method provenance

| Question | Method | Source |
|---|---|---|
| A residual for a family with a CDF | Randomised quantile residual, `r = Φ⁻¹(F(y \| θ̂))` | Dunn and Smyth (1996), *JCGS* 5(3) |
| Is the predictive distribution calibrated? | PIT histogram; calibration and sharpness | Gneiting, Balabdaoui and Raftery (2007), *JRSS-B* 69(2) |
| Detrended Q-Q; misfit by covariate region | Worm plot with pointwise bands; Q-statistics per interval | van Buuren and Fredriks (2001), *Statistics in Medicine* 20; Royston and Wright (2000), *Statistics in Medicine* 19 |
| Checking a GAM at scale | Binned residual checks with bootstrap bands; simulated Q-Q envelopes (above `max_points` rows, exact order-statistic bands over all rows unless `parameter_uncertainty=True`) | Fasiolo, Nedellec, Goude and Wood (2020), *JCGS* 29(1) |
| Bands on a smooth effect | Bayesian posterior `N(β̂, V)`; across-the-function coverage | Marra and Wood (2012), *Scandinavian Journal of Statistics* 39(1); Wood (2017), *GAMs*, 2nd ed. |
| Smoothing-parameter uncertainty | First-order corrected covariance | Wood, Pya and Säfken (2016), *JASA* 111(516) |
| Simultaneous bands | Max-deviation quantile over posterior draws | Ruppert, Wand and Carroll (2003), *Semiparametric Regression* §6.5 |
| Is a term flat? | Wald test on a rank-truncated pseudo-inverse, rank tied to the EDF | Wood (2013), *Biometrika* 100(1) |
| Do `"fs"` curves by level have any effect? | Restricted likelihood ratio with a simulated null distribution | Crainiceanu and Ruppert (2004), *JRSS-B* 66(1); Greven, Crainiceanu, Küchenhoff and Peters (2008), *JCGS* 17(4) |
| Which model is better? | Log score; CRPS with closed forms per family; CRPS as the quantile-score integral | Gneiting and Raftery (2007), *JASA* 102; Jordan, Krüger and Lerch (2019), *JSS* 90(12); Laio and Tamea (2007), *HESS* 11 |
| Which model is better on truncated or censored rows? | Log score of the observed event (density or interval probability inside the truncation window) | Diks, Panchenko and van Dijk (2011), *J. Econometrics* 163(2); Rindt et al. (2022), *AISTATS* |
| Which model is better *in the tail*? | Threshold-weighted CRPS | Gneiting and Ranjan (2011), *JBES* 29(3) |
| Where does one model win? | Murphy diagram of elementary scores | Ehm, Gneiting, Jordan and Krüger (2016), *JRSS-B* 78(3) |
| Is an exceedance forecast reliable? | CORP reliability diagram with consistency bands | Dimitriadis, Gneiting and Jordan (2021), *PNAS* 118(8) |
| The framework itself | GAMLSS | Rigby and Stasinopoulos (2005), *JRSS-C* 54(3) |
| A Tweedie quantile | Compound Poisson–gamma series summed where its terms live; gamma-initialized, bracketed third-order Householder iteration on `log q`, with bisection whenever a step leaves the bracket or stalls | Dunn and Smyth (2005), *Statistics and Computing* 15(4); Giner and Smyth (2016), *The R Journal* 8(1); Press, Teukolsky, Vetterling and Flannery (2007), *Numerical Recipes*, 3rd ed. §9.4 |

The tail spread within predicted-mean bins (§4) is the one construction on this
page without a citation: it is ours.
