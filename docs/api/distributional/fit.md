# Fit

Construct the model with a family and each modelled parameter as a keyword
mapped to its list of terms, as in
`SuperLSS(GammaLS(), mean=[s("age"), offset("log_cover")], scale=[cat("region")])`.
Any parameter left out is estimated as a single constant across all rows.
{py:func}`~superglm.offset` places a parameter's offset inside its term list;
the family's helper methods declare the same predictors and are needed only for
`link=` or `intercept=False` (or for a parameter whose name matches a `SuperLSS`
option). {py:meth}`~superglm.SuperLSS.fit_reml`
fits the coefficients and estimates the smoothing parameters jointly, by
generalised Fellner-Schall updates with optional Newton refinement, and is the
normal path; {py:meth}`~superglm.SuperLSS.fit` holds the smoothing parameters
fixed at the `lambdas` you pass. {py:meth}`~superglm.SuperLSS.diagnose`
returns a {py:class}`~superglm.FitDiagnosticReport` that explains how the fit
ran and how smoothing stopped: phase timings, iteration and refit counts, and
the terminal state of every smoothing component.
{py:meth}`~superglm.SuperLSS.reml_diagnostics` returns the terminal smoothing
diagnostics as a plain dictionary, including the negative LAML `objective` used
to compare fits from different starting values.
{py:meth}`~superglm.SuperLSS.apply_shape_postfit` repairs the terms whose
fitted curves break a `Constraint.postfit` rule, as
{py:meth}`~superglm.SuperGLM.apply_shape_postfit` does.
{py:meth}`~superglm.SuperLSS.change_point` reads where the fit put the end of a
rule's stretch that it was left to find ({py:func}`superglm.change_point`), and
{py:attr}`~superglm.SuperLSS.change_points` lists them all; see [A stretch end
the fit finds](../../how-to/constrain-a-smooth.md#on-a-distributional-model).
{py:attr}`~superglm.SuperLSS.predictors` and
{py:attr}`~superglm.SuperLSS.family` echo the declaration as independent
copies. The [how-to on fitting a distributional
model](../../how-to/fit-a-distributional-model.md) covers the declaration
syntax.

Both `fit()` and `fit_reml()` accept `compare_free_levels` and an optional
{py:type}`progress_callback <superglm.features.free_levels.FitProgress>`.

```{py:type} superglm.distributional.free_levels.LSSFreeLevels
:no-index-entry:

Leave `compare_free_levels=False` for a single fit. Set it to `True` to fit
a second SuperLSS with every ordered term that no interaction uses treated
as a plain categorical. To free one term, pass its predictor and bound term
together, for example `compare_free_levels=(model.family.mu, age_band)` on
a Tweedie model.

`model.free_levels_model_` holds the second fit, or `None` if no term was
freed. The next fit replaces it. Each fit gives its own warnings, with the
second model's warnings shown first.
```

```{eval-rst}
.. autosummary::
   :toctree: ../generated
   :nosignatures:
   :template: autosummary/class-no-members-distributional.rst

   superglm.SuperLSS
```

```{eval-rst}
.. autosummary::
   :toctree: ../generated
   :nosignatures:

   ~superglm.SuperLSS.fit
   ~superglm.SuperLSS.fit_reml
   ~superglm.SuperLSS.free_levels_model_
   ~superglm.SuperLSS.diagnose
   ~superglm.SuperLSS.reml_diagnostics
   ~superglm.SuperLSS.apply_shape_postfit
   ~superglm.SuperLSS.change_point
   ~superglm.SuperLSS.change_points
   ~superglm.SuperLSS.predictors
   ~superglm.SuperLSS.family
   superglm.FitDiagnosticReport
```

## Splice

{py:class}`~superglm.Splice` models claim severity with large losses as one
distribution joined at a fixed **threshold** $u$: a **body** family (`GammaLS`,
`LogNormalLS` or `GeneralizedGammaLSS`) for claims up to $u$, and a generalised
Pareto distribution (`GeneralizedParetoLSS`) **tail** for the excesses $Y - u$
above $u$. Configure the splice in the constructor — or through
{py:meth}`~superglm.Splice.from_models` for full piece-level control — then
call {py:meth}`~superglm.Splice.fit_reml` (automatic smoothing selection by
restricted maximum likelihood, REML) or {py:meth}`~superglm.Splice.fit` (fixed
smoothing).

Two fitting methods are available through `method=`:

- `"split"` (default): fits an **upper-truncated** body on claims at or below
  $u$ (conditioning its density on $Y \le u$), a binomial GLM for the
  **exceedance probability** $q(x) = P(Y > u \mid x)$ directly from all rows,
  and the tail on excesses above $u$. Censored policy limits must be at or above
  $u$.
- `"layer"`: caps claims at $u$ (**right-censoring** claims above $u$ at $u$, so
  they contribute only the probability of exceeding $u$) to fit the body on all
  rows, fits the tail on excesses above $u$, and reads
  $q(x) = 1 - F_{\text{body}}(u \mid x)$ from the body's own cumulative
  distribution function (CDF) at $u$. Accepts censored policy limits below $u$
  as well as at or above $u$.

See [Large-loss model: body plus tail](../../how-to/fit-a-distributional-model.md#large-loss-model-body-plus-tail)
for guidance on choosing between the two methods and worked examples.

```{eval-rst}
.. autosummary::
   :toctree: ../generated
   :nosignatures:

   superglm.Splice
```

```{eval-rst}
.. autosummary::
   :nosignatures:

   ~superglm.Splice.from_models
   ~superglm.Splice.fit
   ~superglm.Splice.fit_reml
   ~superglm.Splice.summary
   ~superglm.Splice.predict
   ~superglm.Splice.predict_cdf
   ~superglm.Splice.predict_survival
   ~superglm.Splice.predict_quantile
   ~superglm.Splice.predict_layer
   ~superglm.Splice.predict_pdf
   ~superglm.Splice.predict_mean_excess
   ~superglm.Splice.distribution_curve
   ~superglm.Splice.plot_distribution
   ~superglm.Splice.scores
   ~superglm.Splice.residuals
   ~superglm.Splice.actual_expected
   ~superglm.Splice.compare
```

### Configuration and `from_models`

| Argument | Role |
| --- | --- |
| `body` *(positional-only)* | Body family instance: `GammaLS`, `LogNormalLS` or `GeneralizedGammaLSS`. A generalised gamma body takes its default mean parametrisation; `parametrisation="location"` is refused, because its mean may not exist. |
| `*predictors` | Optional positional parameter declarations built from the `body` or `tail` family instance (for example `body.scale(cat("Region"))` or `tail.scale(s("VehPower", k=5))`). Each declaration replaces that parameter's default terms and offset completely. Pass `tail=tail` whenever overriding a tail parameter; declarations from a third family instance or duplicates for one parameter are refused. |
| `threshold` | Required finite positive loss threshold $u$. |
| `terms` | Sequence of term inputs applied by default to each piece's main parameter: the body's first parameter (`mean`, or `location` in location-form `LogNormalLS`), the tail's `scale`, and (in the split method) the exceedance GLM. All other parameters are intercept-only unless overridden. |
| `method` | `"split"` (default) or `"layer"`. |
| `tail` | Optional `GeneralizedParetoLSS` instance (defaults to `GeneralizedParetoLSS()`). |
| `exceedance_terms` | Split method only. Term sequence for the binomial exceedance GLM (defaults to `terms`). Refused when `method="layer"`. |
| `exceedance_offset` | Split method only. Fixed known addition (offset) on the exceedance linear predictor's link scale, given as a column name in `X` or a row-aligned numeric array. Refused when `method="layer"`. |
| `offsets` | Optional mapping keyed `"body.<parameter>"`, `"tail.<parameter>"`, or (in the split method) `"exceedance"`. Attaches column or array offsets ergonomically alongside `BoundPredictor(..., offset=...)` and `exceedance_offset=`; duplicate declarations for the same predictor are refused. |
| `weight_semantics` | `"frequency"` (default, exact nonnegative integer replication counts), `"case"` (nonnegative real observation weights on unit row laws, $\sum w_i \log f_{\text{unit}}(y_i \mid x_i)$), or `"prior"` (unit weights only; non-unit prior weights are refused because neither `GeneralizedParetoLSS`, non-reproductive bodies, nor a fixed scalar threshold $u$ is closed under arithmetic averaging). |
| `discrete`, `n_bins`, `separation` | Shared engine settings forwarded to every piece (`discrete=False`, `n_bins=256`, `separation="warn"`). |

For piece-specific options not exposed on the main constructor — such as binning
continuous predictors (`discrete=True`) on only one piece or setting a fixed
`spline_penalty` on the exceedance GLM — use
{py:meth}`~superglm.Splice.from_models` (below, `s(...)` defines a smooth spline
and `cat(...)` a categorical factor). The exceedance model is named nowhere in
`lambdas=`, so `fit` keeps its `spline_penalty=0.5`:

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

`from_models` takes keyword-only `body`, `tail`, `threshold`, `method`
(default `"split"`), `exceedance`, `exceedance_offset`, and optional
`weight_semantics` (default `None`). The split method needs `exceedance=`, a
binomial `SuperGLM`, and the layer method refuses one. All passed pieces must
share one `weight_semantics`: when `weight_semantics` is omitted and all pieces
carry the default `"prior"`, the splice copies read weights as `"frequency"`
(matching `Splice`); when all pieces share `"frequency"` or `"case"`, that
contract is preserved. Pass `weight_semantics="prior"`, `"frequency"`, or
`"case"` explicitly to require and validate that exact contract on every piece.
`from_models` fits unfitted copies and never modifies the caller's objects; a
fitted model passed in is read as configuration and refitted.

### Fitting, fitted state, and saving

- {py:meth}`~superglm.Splice.fit_reml` (`X, y, sample_weight=None, *, censored=None, lambdas=None, reml_tol=None, max_reml_iter=None`)
  fits each piece with automatic REML smoothing selection and returns `self`.
- {py:meth}`~superglm.Splice.fit` (`X, y, sample_weight=None, *, censored=None, lambdas=None`)
  fits each piece at fixed smoothing parameters and returns `self`.

Both methods share the same data contract:

- **`sample_weight`:** interpreted under `splice.weight_semantics`:
  - `"frequency"` (default): exact non-negative integer replication counts;
    non-integer values are refused.
  - `"case"`: non-negative real observation weights entering the weighted
    log-likelihood $\sum w_i \log f_{\text{unit}}(y_i \mid x_i)$ on unit row
    laws (model-based SEs and REML treat weights as effective information mass;
    resampling checks draw one outcome per physical row).
  - `"prior"`: unit weights only (`w in {0, 1}`). Non-unit prior weights are
    refused; see
    [why non-reproductive families and `Splice` refuse non-unit `"prior"` weights](../../explanation/families-and-weights.md#why-non-reproductive-families-and-splice-refuse-non-unit-prior-weights).
  Zero-weight rows are always dropped before response and offset checks.
- **`censored`:** boolean flag per row (`True` where `y` records a
  right-censored policy limit, `False` for complete claims). Limits below
  `threshold` are accepted in the layer method and refused in the split method.
- **`lambdas`:** optional flat mapping of piece-qualified smoothing-parameter
  names (`"body.<name>"`, `"tail.<name>"`, `"exceedance.<term>"`, such as
  `"body.mean:DrivAge#wiggle"`). `fit` holds them fixed and needs every
  strength of the body and the tail named; `fit_reml` reads them as starting
  values and still chooses every strength. A name that its piece does not have
  is refused.

After fitting, `body_` holds the fitted body `SuperLSS`, `tail_` holds the
fitted tail `SuperLSS`, `exceedance_` holds the fitted binomial `SuperGLM` in
the split method (or `None` in the layer method), and `lambdas_` reports the
fitted smoothing parameters under the same piece-qualified keys accepted by
`lambdas=`. Warnings raised by any piece pass through unchanged.

Calling any prediction, summary, curve, or plot method before fitting raises an
error pointing to `fit` or `fit_reml`. If `body_`, `tail_`, or `exceedance_` is
refitted directly outside the splice, subsequent calls on the splice raise
`ValueError` naming that piece and asking you to refit the splice.

Save and restore a `Splice` with `joblib.dump` and `joblib.load` (or `pickle`
and `copy.deepcopy`). Both fitted and unfitted splices round-trip their method,
threshold, pieces, and refit guard; as with `SuperLSS`, the training data frame
is not stored, so `summary()` on a restored splice needs `X_train=`.

### Predictions, summaries, and row-law inspection

Every prediction, curve, and plot method takes `X` (or a single-row frame
`row`) first and accepts `offsets=` for array-backed offsets declared at
construction, keyed `"body.<param>"`, `"tail.<param>"`, or `"exceedance"`.
Column-name offsets resolve from `X` automatically; missing or unknown offset
keys raise an error listing the accepted keys.

- {py:meth}`~superglm.Splice.predict`: conditional mean severity $E[Y \mid x]$
  per row.
- {py:meth}`~superglm.Splice.predict_cdf`: cumulative probability
  $P(Y \le y \mid x)$ per row.
- {py:meth}`~superglm.Splice.predict_survival`: survival probability
  $P(Y > y \mid x)$ per row, evaluated directly in the tail so far-tail
  probabilities remain accurate without subtraction error.
- {py:meth}`~superglm.Splice.predict_quantile`: $p$-quantile per row for
  $0 < p < 1$.
- {py:meth}`~superglm.Splice.predict_layer`: expected **layer loss cost**
  $E[\min(\max(Y - \text{attachment}, 0), \text{limit}) \mid x]$ per row for
  any layer below, above, or straddling `threshold`, in either method.
- {py:meth}`~superglm.Splice.summary`: returns a `SpliceSummary` with a header
  (threshold, method, the observed share above `threshold` beside the fitted
  mean of $q$, and for each piece its fit method, convergence, rows, censored
  rows, claims and terms, "intercept only" for a piece fitted without any)
  followed by each piece's own summary.

Alongside those core methods, `Splice` provides four experimental per-row law
methods matching `SuperLSS`:

- {py:meth}`~superglm.Splice.predict_pdf`: spliced probability density at `y`
  (left-continuous at `threshold`, with a step where body and tail meet).
- {py:meth}`~superglm.Splice.predict_mean_excess`: expected excess
  $E[Y - v \mid Y > v]$ at `v`.
- {py:meth}`~superglm.Splice.distribution_curve`: single-row `"density"`,
  `"survival"`, or `"mean_excess"` curve payload. When the grid spans
  `threshold`, `threshold` appears twice (body left limit and tail right
  limit), with parameters keyed `body_<name>`, `tail_<name>`, and `exceedance`,
  and family label `Splice(<BodyFamily>, <TailFamily>, <method>)`.
- {py:meth}`~superglm.Splice.plot_distribution`: draws that single-row curve in
  Matplotlib or Plotly, colouring body and tail separately and marking the
  threshold.

These four row-law methods are experimental: their names, arguments, and return
layouts may change in a minor release without a deprecation period, while their
numbers are held to the same tests as the rest of `superglm`. The first call in
a session emits one {py:class}`~superglm.ExperimentalWarning`, silenced with
the standard warnings filter.

### Evaluation, residuals, and comparison

A fitted `Splice` also supports proper scoring, distributional residuals,
actual-over-expected checks by covariate, and paired model comparisons:

- {py:meth}`~superglm.Splice.scores`: per-row log score, CRPS, and optional
  threshold-weighted CRPS (`thresholds=(u,)`) above one or more amounts;
  censored rows are scored under `which=("log",)` only.
- {py:meth}`~superglm.Splice.residuals`: quantile residuals (`Phi^-1(F(y))`) or
  PIT values (`F(y)`), randomising censored rows uniformly above their limit.
- {py:meth}`~superglm.Splice.actual_expected`: actual over expected claim size
  per bin or level of a covariate, as a ratio of sums with standard errors from
  the spliced law's total variance.
- {py:meth}`~superglm.Splice.compare`: paired comparison against another fitted
  `Splice`, `SuperLSS`, or `SuperGLM` through {py:func}`~superglm.compare`
  (including `which="crps"` and `which="log"`).

Pass any fitted `Splice` to {py:func}`~superglm.crps_by_threshold` to inspect
where on the amount axis its CRPS comes from, or to
{py:func}`~superglm.mean_reliability` for mean calibration. See
[Read CRPS by threshold](../../how-to/read-crps-by-threshold.md).

## Choosing a tail threshold

Before fitting a body-plus-tail model, inspect candidate thresholds directly on
the claims with {py:func}`~superglm.mean_excess` and
{py:func}`~superglm.threshold_stability`, then draw their results
({py:class}`~superglm.MeanExcessResult` and
{py:class}`~superglm.ThresholdStabilityResult`) with
{py:func}`~superglm.plot_mean_excess` and
{py:func}`~superglm.plot_threshold_stability`. Both accept frequency counts;
`threshold_stability` also reads right-censored claims settled at a policy
limit and can refit a user-supplied `GeneralizedParetoLSS` tail with covariate
terms, or the tail of a {py:class}`~superglm.Splice`, whereas `mean_excess` reads complete claims only. See
[Choosing a tail threshold](../../how-to/fit-a-distributional-model.md#choosing-a-tail-threshold)
for how to read both plots, their band assumptions and their limits.

These threshold functions and result classes are experimental: their names,
arguments and return layouts may change in a minor release without a
deprecation period, while their numbers are held to the same tests as the rest
of `superglm`. The first call in a session emits one
{py:class}`~superglm.ExperimentalWarning`, silenced with the standard warnings
filter.

```{eval-rst}
.. autosummary::
   :toctree: ../generated
   :nosignatures:

   superglm.mean_excess
   superglm.MeanExcessResult
   superglm.plot_mean_excess
   superglm.threshold_stability
   superglm.ThresholdStabilityResult
   superglm.plot_threshold_stability
```

## Checking a splice's tail

Four checks read a fitted {py:class}`~superglm.Splice`'s tail and return payloads an editor or a
figure draws, each with `to_json()`. {py:func}`~superglm.splice_mean_excess` sets the data's mean
excess against the splice's own over the same rows, with a band for the whole curve, and
{py:func}`~superglm.shape_likelihood` gives the profile likelihood of a one-scale tail's shape
above a threshold: both help choose the threshold. {py:func}`~superglm.tail_qq` puts each value
above the threshold on its own row's tail scale against exponential quantiles, and
{py:func}`~superglm.chance_above` sets the observed share above the threshold against the predicted
chance by steps: both check the fit, on held-out rows with `parameter_uncertainty=True`. See
[Read the tail checks](../../how-to/read-tail-checks.md). They are experimental, as the threshold
functions above are.

```{eval-rst}
.. autosummary::
   :toctree: ../generated
   :nosignatures:

   superglm.splice_mean_excess
   superglm.SpliceMeanExcess
   superglm.shape_likelihood
   superglm.ShapeLikelihood
   superglm.tail_qq
   superglm.TailQQ
   superglm.chance_above
   superglm.ChanceAbove
```
