# Inspecting Results

The examples on this page assume the Poisson rate workflow (`y = claims / exposure`,
claims per year) with `weight_semantics="frequency"`, where `exposure` is a
replication weight (for claim counts fitted with `offset=np.log(exposure)`, pass
`claims` and `offset=np.log(exposure)` instead of `sample_weight` to `metrics`,
`plot_diagnostics` and `export_rating_tables`). The contract is declared per
model and the default is `"prior"`; see
[Families & Dispersion](../explanation/families-and-weights.md#weight-semantics) before carrying this
spelling into another fit.

## Summary table

Statsmodels-style summary with SEs, p-values, and smooth tests:

```python
print(model.summary())                          # exact original levels, expanded
print(model.summary(level_display="grouped"))  # one fitted row per group + legend
```

Categorical levels are expanded by default, including reference levels. If fitted levels have been
collapsed together, each exact original label remains visible and a separate `Level group` column
shows IDs such as `G1`. Grouped mode shows one row per fitted group and a membership legend instead.
These IDs restart within each feature, exist only for presentation, and never rename level labels.

Above a categorical factor's levels, `summary()` prints one joint test line such as
`[factor, 4 params, chi2(4.0)=31.2, p=<0.001]`, and does the same for a categorical
interaction's cells (`cells`) and numeric-by-level slopes (`slopes`). This is the Wald
chi-square test that all fitted levels equal the base, with one degree of freedom per
identified level (levels marked `SEP` are excluded), using clustered or robust covariance
when supplied. Beside an interaction, a factor's joint line tests its levels at the other
factor's base level, at `0` of a `Numeric`, or at a curve's average over the training rows,
while the interaction's line tests whether the effect differs across the other term. The line
prints `[factor, 4 params, active]` without a test (`inactive` if dropped) when a selection
penalty shrinks the factor, any tested level is undetermined, all levels are separated, or
the tested levels reach the number of clusters.

For distributional models, `SuperLSS.summary()` prints a per-parameter report in the same
style; see [Checking and Explaining a Distributional Fit](check-a-distributional-fit.md).

The same `level_display="expanded"` or `"grouped"` option is available from a metrics summary:

```python
m = model.metrics(df, y, sample_weight=exposure)
print(m.summary(level_display="grouped"))
```

On a term that opted in to blank values with `missing="level"`, `summary()` prints a `term[(missing)]` row with its standard error (in `SuperLSS.summary()`, a plain `Categorical` keeps `(missing)` among its levels and puts any note on the factor's row). `SuperGLM.summary()` flags low credibility only when blank rows are fewer than 20 and weigh less than 20 average rows; `SuperLSS.summary()` adds no such flag. On a linear `Numeric` slope, the printed row is measured against `0` and omits z, p-value and stars (in `SuperLSS`, statistic, rank and p-value), while the footer note gives the ratio against the column's average value with its interval. Footer notes also report when no row was blank with positive weight at fit time, when another term holds the level (naming differing row counts if any), when blank rows read the term's average (with observed against expected totals, refreshed after `apply_shape_postfit`, on the first parameter only in `SuperLSS`), a blank level sitting on its relativity cap, a blank interval wholly below every value the term gives its other rows (or zero events seen where many were expected), or an undetermined standard error with its remedy (see [Rate policies with a blank value](rate-blank-values.md)).

The summary does not check whether a curve has enough functions; call
`model.curve_check()` to see which curves miss a pattern their rows leave and
what to type — see [Check the size of a curve](check-the-size-of-a-curve.md).

## Diagnostic weight semantics

Quantile residuals and diagnostic simulations follow the same declared
contract as fitting:

- under `weight_semantics="frequency"`, the row's response distribution is
  unchanged by its weight; the weight represents repeated likelihood
  contribution rather than smaller row variance
- under `"prior"`, row $i$ has observation-specific dispersion
  $\phi / w_i$, which is used by both its CDF residual and simulation

For exact discrete Poisson quantile residuals, diagnose raw claim counts with
`log(exposure)` as an offset. A fractional rate response with exposure as a
frequency weight is useful for fitting, but the replication API cannot
reconstruct that row's count distribution from `sample_weight`.

The diagnostic Pearson denominator follows the same declaration:
`sum(sample_weight) - edf` under `"frequency"`, the positive-weight row count
minus `edf` under `"prior"`, and `sum(sample_weight * (1 - leverage))` on the
training rows under unequal `"case"` weights (with equal `"case"` weights,
saturated fits, or unseen evaluation rows using
`sum(sample_weight) * max(n_pos - edf, 1) / n_pos`).

```python
fig = model.plot_diagnostics(df, y, sample_weight=exposure)
```

## Per-term inference

The `TermInference` dataclass holds everything about a single term: grid values, relativities, confidence intervals, spline metadata.

```python
ti = model.term_inference("DrivAge")

ti.x                        # evaluation grid (spline/polynomial) or levels (categorical)
ti.relativity               # exp(f(x)) relativity curve
ti.ci_lower, ti.ci_upper    # pointwise CI bounds
ti.edf                      # effective degrees of freedom
ti.spline                   # SplineMetadata (interior_knots, boundary_knots, basis_dim, ...)
```

For a spline-backed `OrderedCategorical`, inference is a single whole-smooth Wood test. Its ordered
level rows report effect estimates, standard errors, and confidence intervals for interpretation;
they intentionally do not present separate level p-values or significance stars.

By default this is the canonical fitted term contribution under the model's
identifiability constraint. If you want a rebased reporting view where the
geometric mean of relativities is 1, pass `centering="mean"` explicitly:

```python
ti = model.term_inference("DrivAge", centering="mean")
```

On an opted-in term, `ti.missing` (and `SuperLSS.term_inference(parameter, term).missing`) returns a `superglm.MissingLevel` carrying `log_relativity`, `relativity`, `se_log_relativity`, `ci_lower`, `ci_upper`, `fitted`, `n_rows`, and `held_by`. `ti.missing` is `None` when the term did not opt in, or when a categorical grouping folds blanks into another group; `held_by` is `None` when no other term holds the level. On a linear `Numeric` slope, `log_relativity`, `relativity`, `ci_lower` and `ci_upper` are measured against a value of `0`, while `average`, `log_against_average` and `se_against_average` compare against the column's average on the log scale (the summary footer note prints that ratio with its interval). On numeric terms that opted in, `relativities()` appends the blank row last with `x` as `NaN` (see [Rate policies with a blank value](rate-blank-values.md)).

### Closed curves (`period=`)

A closed term prints its period on its summary detail line (for example `period 12`). Because a
closed curve has no unpenalised directions, its hypothesis test uses the random-effect smooth test
of Wood (2013, *Biometrika* 100(4), 1005–1010) with reference degrees of freedom equal to its EDF.
The main curve, each regional interaction row, `SuperLSS.term_test()`, and ordered closed terms all
use this test, and `drop1()` reports it too.

- A curve shrunk to nothing prints a p-value between about `0.4` and `1` (`0.37` to `0.99` across
  200 simulated null curves), and exactly `1.0` once the penalty leaves less than $10^{-6}$ of every
  direction.
- `drop1()` uses the `summary()` test for every smooth curve (closed or open), so its p-value
  cannot be read from a chi-square table on the `statistic` and `delta_df` columns beside it.
  When a drop removes several curves or blocks together, `drop1()` reports the smallest part
  p-value multiplied by the number of active parts (capped at `1`). Below about $3 \times 10^{-6}$,
  the closed-curve tail falls back to a moment-matched chi-square (printed as `<0.001`).
- Like other GAM smooth tests, the p-value takes the smoothing parameter as known rather than
  estimated on the same data, so small p-values occur slightly more often than the nominal level:
  across 300,000 simulated null years, 1.18% fell below `0.01` and 5.5% below `0.05` (0.98% below
  `0.01` when smoothing is fixed). Across 1,000 full fits, 5.8% fell below `0.05` and 1.7% below
  `0.01` (`SuperLSS`: 5.6% and 2.0%).

## Credibility reports

Random effects expose the fitted variance component and one row per level:

```python
brand = model.random_effects("VehBrand", exposure=train["Exposure"])
brand.tau_squared
brand.effective_df
brand.table[["level", "effect", "posterior_se", "credibility", "shrinkage"]]
```

Factor smooths expose the shared smoothing parameters, normalized
block-credibility summaries, and posterior curves:

```python
region_age = model.factor_smooth(
    "DrivAge:Region:fs",
    grid=80,
    levels=["R11", "R24"],
)
region_age.lambdas
region_age.table[["level", "effective_df", "credibility", "sufficient_support"]]
region_age.curves[["level", "DrivAge", "effect", "posterior_se", "lower", "upper"]]
```

For `basis="sz"` without `select=True`, `curves` adds `own_range` (`True` inside
each level's positive-weight range): `model.plot("DrivAge:Region:sz")` draws the
curve solid with its band there, and dashed without a band beyond, where the level
holds a constant ratio to the average curve. In count, claim-cost, and binary fits,
`table` adds `claims` (1s for binary), `own_curve`, `effect`, and `posterior_se`; a
small group without its own curve is a flat line at that log offset and standard error.

See [Credibility terms](../explanation/credibility-as-smoothing.md) for the definitions and interpretation.

When a `SuperGLM` is fitted with `cluster=`, `summary()` prints a line under
each curve giving its noise factor against independent rows and how many equal
clusters carry that curve (`noise factor ...x, ... equal clusters`; see
[Fit models when rows are grouped or related](fit-related-rows.md)).

For robust standard errors by row or by cluster, pass
`covariance=model.sandwich_covariance(...)` to `summary`, `relativities`,
`term_inference`, `simultaneous_bands`, `predict_link`, `mean_interval` or
`term_contributions`; the note under `summary()` reports how many levels of
each term lie in too few clusters for the clusters to judge. See
[Robust errors for groups and regions](../explanation/credibility-as-smoothing.md#robust-errors-for-groups-and-regions).

`SuperLSS` provides the same method across every parameter jointly: call
`robust = model.sandwich_covariance(cluster=clinic)` (or without `cluster=` for
row-level errors) and pass `covariance=robust` to `summary`, `term_inference`,
`term_test`, `predict_link`, `term_contributions`, `mean_interval`, `mean_curve`,
`posterior_draws`, `posterior_bounds`, `posterior_predictive`, `risk_curves` or
`plot`. Penalised terms keep standard errors and bands without robust p-values.
Clustered errors are unavailable when a `SuperLSS` includes a `RandomEffect` or
`FactorSmooth` (row-level robust errors remain available), and cluster-robust
errors read too small with fewer than about 40 clusters.

## Plotting

All plotting goes through `model.plot()`:

```python
# Single-term chart
model.plot("DrivAge", X=df, sample_weight=exposure)

# All terms in a grid
model.plot(X=df, sample_weight=exposure)

# Subset of terms
model.plot(["DrivAge", "VehAge"], X=df, sample_weight=exposure)

# Interactive Plotly main-effect explorer
model.plot(engine="plotly", X=df, sample_weight=exposure)

# Plotly subset explorer
model.plot(["DrivAge", "VehAge"], engine="plotly", X=df, sample_weight=exposure)

# Plotly interaction contour + exposure HDR view
model.plot(
    "DrivAge:VehAge",
    engine="plotly",
    interaction_view="contour_pair",
    X=df,
    sample_weight=exposure,
)

# Interaction
model.plot("DrivAge:Area")

# Varying slope along a curve: total slope, confidence band and exposure strip
model.plot("value:year", X=df, sample_weight=exposure)
```

`engine="matplotlib"` is the chart/export path. `engine="plotly"` is the multi-term main-effect explorer path and requires at least two main effects (or `terms=None`).

Options: `ci` (`"pointwise"`, `"simultaneous"`, `"both"`, `None`, `False`), `scale`, `show_knots`, `show_density`, `title`, `subtitle`, `engine`.

**Factors vs added amounts.** By default (`scale=None`), `plot()` draws each term on the scale on
which it acts under the model's link, and the axis label states which scale is shown:

| Link | Drawn | Axis label | No effect |
|---|---|---|---|
| log, floored log | multiplicative factor `exp(effect)` | `Relativity` | 1 |
| logit | odds ratio `exp(effect)` | `Relativity` | 1 |
| identity | amount added to the mean | `Added amount` | 0 |
| any other (e.g. probit, square root) | amount added to the linear predictor | `Added amount (probit link)` | 0 |

In a Gaussian model with an identity link where group B is 2.0 above the base group, `plot()` draws
B at 2.0 with the no-effect line at 0. Pass `scale=` to override the default on any link:
`scale="response"` always draws `exp(effect)`, and `scale="link"` always draws the additive effect
on the linear predictor:

```python
# Gaussian model fitted to log(y): show exp(effect) as multiplicative factors on y
model.plot("x", scale="response")

# Log-link model: show additive effects on the linear predictor instead of factors
model.plot("x", scale="link")
```

`relativities()` and `term_inference()` keep the same column and attribute names on every link. On
an additive link, read the link-scale effect rather than `relativity` (which is `exp` of it):
`log_relativity` for main effects and most interactions, `log_relativity_per_unit` in
`relativities()` and `log_relativities_per_unit` in `term_inference()` for a numeric-by-factor
slope, `log_total_relativity` (and `log_extra_relativity`) for a varying slope along a curve, and
`coef` or `pair_log_relativity` in `term_inference()` for numeric-by-numeric or factor-by-factor
interactions.

For terms that opt in to blank values, both `matplotlib` and `plotly` (in `SuperGLM` and `SuperLSS`) draw a numeric term's blank level past the upper end of the axis behind a dotted divider, and draw a factor's or ordered term's `(missing)` with its other levels. The vertical axis expands to include the marker and its interval while the curve keeps at least half the height (or expands freely beside a flat curve), clipping wider intervals and placing out-of-range values at the axis edge with their value in the legend. On a `Numeric` slope, `SuperGLM` reports the blank's whole factor in the legend (`against a value of 0`), while `SuperLSS` draws both the line and the blank marker against the column's median; where another term holds the level, the legend names it. Model-comparison plots include `(missing)` on factors and ordered terms and draw numeric curves over non-blank values alone (see [Rate policies with a blank value](rate-blank-values.md)).

## Plot data export

Use `model.plot_data()` when you need the underlying x/y/grid data to rebuild a
plot outside SuperGLM:

```python
# Main-effect data
payload = model.plot_data("DrivAge", X=df, sample_weight=exposure, show_knots=True)
curve_df = payload["terms"][0]["effect"]
density_df = payload["terms"][0]["density"]
knots_df = payload["terms"][0]["knots"]

# Continuous x continuous interaction grid
payload = model.plot_data("DrivAge:VehAge", X=df, sample_weight=exposure, n_points=220)
surface_df = payload["effect"]
hdr_df = payload["density"]  # includes density + hdr_mass columns
```

## Relativity DataFrames

For manual access or export:

```python
rels = model.relativities(with_se=True)  # canonical fitted-term view
# dict of {feature_name: DataFrame}
```

Use `centering="mean"` only when you explicitly want to rebase each term for
reporting or cross-feature comparison:

```python
rels = model.relativities(with_se=True, centering="mean")
```

## Rating table export

Use `export_rating_tables()` to create deployment-oriented Excel tables with
binned spline effects (here `y_train` is claims per year; for a count model
fitted with an offset, pass `claims_train` and `offset=np.log(exposure_train)`
instead of `sample_weight`):

```python
model.export_rating_tables(
    "rating_tables.xlsx",
    X_train,
    y_train,
    sample_weight=exposure_train,
    n_bins=150,
)
```

The exported table is **multiplicative**: a base relativity times one relativity per block
reproduces `model.predict` row by row. That only holds under a **log link**, because only then is
the mean a product of per-term factors — so the export is restricted to log-link models and raises
`ValueError` for anything else. Under an identity link the same arithmetic would return
`exp(linear predictor)` rather than the prediction, and under a logit link it would return the
odds. Poisson, Gamma, Tweedie and negative-binomial fits all take the log link by default and are
unaffected; a Gaussian fit left on its own default link is refused.

`Binomial` is refused outright, whatever its link. `model.predict` finishes by clamping a binomial
mean into `[1e-7, 1 - 1e-7]`, and a clamp is not a factor, so no multiplicative table can carry it.
Even on a log link the two agree only for `-16.118 <= eta <= -1e-7` — 20.1% of the permitted range —
and outside it the workbook returns a "probability" above one, or below the clamp, while the model
returns the clamped value. Predicting above one out of sample is the characteristic behaviour of
log-binomial regression, so this is refused by family rather than checked per frame: the exported
table is applied to risks the export never saw.

For the same reason the export refuses a fit that **saturates**. `model.predict` clips a log-link
predictor to `[-80, 80]`, and a clip is not a factor either; a frame that already reaches it would
produce a workbook that silently disagrees with the model it came from. Such a fit is
quasi-separated or mis-scaled — refit or rescale rather than export it. The same applies to every
**individual relativity**, on a main-effect block and on an interaction cell alike: a factor a
consumer cannot multiply by — `inf`, `nan`, `0.0`, negative, subnormal, or at or beyond the
`exp(±500)` range `superglm` clips confidence bounds to — is refused rather than exported. Two
blocks whose contributions cancel can leave the prediction healthy while neither factor is the
model's, so this is checked per block rather than on the product. A factor of exactly `0.0` is
refused for the same reason an infinite base is: it zeroes every premium it touches while every
relativity *ratio* on the sheet still reads correctly.

Bin boundaries and interaction axis values are printed at **round-trip precision** — the string in
the workbook converts back to exactly the number the model binned on, so applying the printed table
puts every risk in the same bin the model did.

### Exact continuous blocks with `continuous_kind="ppform"`

The default `n_bins=150` is a **budget** rather than a target for the initial intervals (plus at
most one extra interval for each end of
[an interaction on a stretch](specify-interactions.md#rating-tables)). Under non-`"exact"`
strategies, any rating band in which the reported main curve — or an interaction
level's total curve — varies by more than `band_max_error` (10% by default) and more than four
times an even share of its total variation is repeatedly halved. Data gaps and sparse tails can
therefore add rows beyond `n_bins`, while bands that stay within that threshold are untouched.

Under `bin_strategy="exposure_quantile"` (the default) and `"winsorized"`, a column of whole numbers
with at most `n_bins` distinct values gets a rating band for each value — `[30.0, 31.0)` and so on,
with the last band closed on the largest value, `[47.0, 47.0]` (except on a closed curve with
`period=`, where every band stays half-open `[lower, upper)` and, when a whole turn fits inside
`n_bins`, every whole number of the turn gets its own row, such as `[12.0, 13.0)` for December,
seen in the data or not, with the curve's own factor). Thus 30 distinct ages export as 30 rows, each reading the curve at that age.

Every other banded column is an approximation: a column with decimals is binned even when it has fewer
distinct values than the budget, and a whole-number column with more than `n_bins` values groups
several values into one band. On freMTPL2's log density (1,607 distinct values, 145 bands), the worst
value reads **6.4% out** (7 policies, in the least dense communes) and 0.3% of the book reads more than
1% out — concentrated in the wide intervals the quantile strategy opens in the sparse tails, where
exposure is thinnest and a single large risk absorbs all of it.

A key such as `[30.0, 31.0)` includes its lower bound and excludes its upper bound, which starts the
next band. For open curves, the last key in every banded block is closed at the largest value,
`[81.0, 90.0]`, because no band follows it. For a closed curve (`period=`), the first band follows
the last one turn on, so every key stays open at its upper end — `[12.0, 13.0)` for December and
`[23.82, 24.0)` for the last band of a time of day — in both main-effect and interaction tables. On
a closed column binned into intervals (decimals, or whole numbers whose turn exceeds `n_bins`), the
note above the block names any part of the turn without training rows (at least a tenth of a turn
wide) and points to `continuous_kind="ppform"`, whose rows cover the whole circle.

A band's relativity averages the curve over the rows in the band. A band that holds no rows, which
`bin_strategy="uniform"` or a split across a gap can leave, takes the curve's own relativity inside
the band (at a whole number when the column holds only whole numbers).

`continuous_kind="ppform"` declines that approximation and exports the fitted spline as the exact
piecewise cubic it already is — one row per knot interval, four coefficients:

```python
model.export_rating_tables(
    "rating_tables.xlsx",
    X_train,
    y_train,
    sample_weight=exposure_train,
    continuous_kind="ppform",
)
```

A consumer **reads both bounds back out of the interval key** — `"[18.0, 25.363636363636363)"` — and
evaluates `exp(a + b*u + c*u**2 + d*u**3)` with `u = (x - lower) / (upper - lower)`. The result
reproduces `model.predict` to machine precision — at most 4.9e-15 across the five curves of a
freMTPL2 model, against 1.4e-01 for the binned log-density block — in usually an order of
magnitude fewer rows (13 against 145 for log density). `u` is **normalised** onto `[0, 1]`; a raw
`x - lower` on a covariate ranging to 1e5 loses enough precision in a fixed-scale decimal column to
produce a 3.3× relativity error, which is worse than the binning it replaces.

That formula is for **bounded rows**. The leading and trailing rows are unbounded and are *read*
rather than evaluated: their factor is the `Relativity` beside them. `u` on an infinite width is
`inf/inf`, which is `nan`, and the zero higher coefficients do not absorb it — `0 * nan` is `nan` —
so a consumer applying the formula uniformly gets `nan` on exactly the rows at the extremes
of the book. The branch costs nothing, because a bound printed `-inf` has to be recognised before it
can be parsed at all, and what it selects is the plain lookup the first three columns already
provide. The workbook states this in a note beside every such block.

The bounds are not repeated as their own columns. The key already holds them *exactly*: it is
printed through `repr`, the shortest string that reads back as the same binary64, so parsing it
recovers both bounds bit for bit and each row's upper bound is identically the next row's lower
bound. A separate pair of float columns could only ever disagree with the key — and, being numbers,
could not carry the infinite bound of a tail row through a spreadsheet at all.

The block is **seven columns rather than three**, and a superset rather than a new shape. The
familiar `<feature>`, `Relativity` and `Weight` stay in front of it unchanged, with `a`, `b`, `c`,
`d` appended behind them, so a loader that cannot evaluate a polynomial still finds the block by the
same header signature, slices the same three columns, and scores it as the step function it scores
today, while an upgraded one reads the coefficients and is exact. `Relativity` is the curve's value
at the row's lower bound rather than the interval's average, so the two readings of one row agree at
its left edge. Because the blocks are laid out at their own widths, a seven-column block moves every
block to its right — read the header row rather than assuming the three-column stride.

If you store the coefficients, include them in any **content digest** you fingerprint a published
package with. Two models differing only in their coefficients otherwise fingerprint identically,
and the second is silently deduplicated into the first.

Extrapolation is carried in the table rather than described beside it, because a cubic continued
past its last knot is unbounded — 1581× the correct factor twenty-one years past the boundary of a
real age curve. Under the default `extrapolation="clip"` the block emits a constant leading and a
constant trailing row, so "match an interval and evaluate it" is correct outside the training range
too. Under `extrapolation="error"` there are no unbounded rows at all and a value outside the knot
range matches nothing, which is the answer the model itself gives — with one detail in the key:
every row reads `[lower, upper)` except the last, which reads `[lower, upper]`. That term declines
to predict *above* the boundary knot, not *at* it, and `model.predict` rates the boundary; since the
boundary is the observed maximum whenever knots are data-driven, a right-open final key would leave
a row of the training frame unrateable by a table claiming to be exact. **Read the closing
bracket.** `extrapolation="extend"` is
refused unless you pass `allow_unbounded_extrapolation=True`, because it exports a tariff with no
upper bound; exported with that acknowledgement its tails clip where the model extends, since an
unbounded interval has no width and the normalised `u` does not exist there.

On a closed curve (`period=`), there are no unbounded rows whatever `extrapolation=` says. Every
row is `[lower, upper)`, and the final row repeats the first piece one turn on — for example
`[12.0, 13.0)` after `[11.0, 12.0)` on months, so reading the table as steps gives December its own
factor. Bring any input value inside the table's range by whole turns of the period first; the
workbook writes this note above the block, and the browser editor's rating-table preview shows the
same note.

The tail rows read `[-inf, 18.0)` and `[99.0, inf)` in the key, and every numeric cell in the block
is a real number. A spreadsheet cell cannot hold an infinity, so keeping the bounds in the key —
which is text — is what lets those rows survive the workbook at all. Their coefficients are
`b = c = d = 0` and their `a` is the boundary value, so `Relativity` on a tail row is `exp(a)`
exactly: the row a consumer reads and the row it would like to evaluate carry the same number, and
only the reading of it is defined.

Two term kinds are not converted. Terms carrying a `Constraint.postfit` repair are refused by name,
because that path's repaired curve has never been verified to be piecewise polynomial on the term's
own knots; `Constraint.fit` constraints convert unchanged. And `Polynomial` terms stay binned, as
does the continuous-by-continuous interaction grid — the block is fixed at four coefficients while a
polynomial's degree is not. One workbook therefore carries both kinds of block at once, and the
discretization impact sweep still describes the ones that stayed binned.

The **offset multiplier** block is exact whatever the fit's cardinality. Up to
`offset_max_exact_levels` distinct multipliers it lists them; above that it is a single `per_unit`
row. Binning it is opt-in, and a binned block is a summary rather than a per-row lookup — its rows
are keyed on interval strings and each carries its bin's exposure-weighted average, and a bin with
no exposure, reachable with `bin_strategy="uniform"` on a skewed exposure, reports the midpoint of
its own interval at weight zero. Pass `offset_source=` to key the block on a raw column of the frame
instead of on the multiplier.

### The factor of a number is a power

A `Numeric` main effect exports a single `per_unit` row whose `Relativity` is
the factor for one unit, so a risk's multiplier is `Relativity ^ year` rather
than `year × Relativity`. The block's note in the workbook states that formula
(`factor = Relativity ^ year`).

A number paired with a spline, an ordered term or a factor exports one
`Relativity` per rating band or level for one step of the number, applied on
top of the number's own row. The block's note states the formula and the
average of the number where the pair's factor is 1 — the plain average over
positive-weight rows (weighted only under `weight_semantics="frequency"`), taken
over the training rows for a curve-by-number pair and over the rows passed to
the export for a number-by-factor pair:

```text
factor = Relativity ^ (year - 2021.000533333), on top of the 'year' row
```

To rebuild a prediction by hand for a risk with `(value, year)`, multiply:

```text
base × (year's own row) ^ year × value's own curve × extra ^ ((year - average year) / per)
```

and any other term or interaction by its own rule (never use
`total_relativity` from `relativities()` here, because it already includes
`year`'s own row). Read the average year from the rating table's note, from
`pair.centre`, or from `model.reconstruct_feature("value:year")["centre"]`.

- When the display step is not 1, the note includes the divisor, for example
  `factor = Relativity ^ ((sum_insured - 212000) / 100000), on top of the 'sum_insured' row`.
- Beside a numeric-by-factor pair such as `year:area`, the factor's own block
  in the rating table gives its relativities at that same export-row average
  (where `year:area` is 1), and its note says so (`Factors at year =
  2021.000533333, where year:area is 1.`). In Python, `relativities()["area"]`
  remains evaluated at `year = 0`.
- Per-unit and per-step factors are formatted to ten decimal places because
  raising a factor to a power magnifies rounding error.
- In a banded table, banding error grows with distance from the average year.
  Under `bin_strategy="exact"`, the error limit is checked at the minimum and
  maximum training values of the number, at both ends of `Numeric(boundary=)`,
  and at its average — not at intermediate years.

To fold the interaction into next year's one-way rating table in Python:

```python
payload = model.rating_table_payload(df, claims / exposure, sample_weight=exposure)
value = next(block for block in payload.main_effects if block.name == "value").table
pair = next(block for block in payload.interactions if block.name == "value:year")
in_2024 = value["Relativity"] * pair.table["Relativity"] ** ((2024 - pair.centre) / pair.per)
```

Raising a calendar-year factor to `2024` can produce a very large or very small
number (with the base relativity moving in the opposite direction, or even
overflowing float64). Counting years from a fixed origin near the data (such as
`year - 2020`, kept the same across models) gives the same predictions
and slopes with a readable base relativity. Never count from the year being
rated: shifting the origin between models breaks a relativity cap against last
year's model.

### Continuous offsets: `offset_kind="per_unit"`

An offset is not an estimated surface. Its coefficient is fixed at 1 by construction — no standard
error, no lambda, nothing fitted — so a continuous offset is not a curve to approximate but a column
to multiply by. What decides the exported shape is therefore not how many distinct values the source
takes, but that the consumer multiplies rather than looks up.

One rule covers both paths: `offset_max_exact_levels` governs both paths — the declared one reached
through `offset_source=`, and the undeclared one that has nothing but the fitted offset vector.
`offset_kind` chooses what each emits:

| value | behaviour |
|---|---|
| `"auto"` (default) | one row per level up to `offset_max_exact_levels`, a single `per_unit` row above it |
| `"discrete"` | levels only; a declared source refuses above the cap, an undeclared one falls through to `per_unit` |
| `"per_unit"` | always the relation |
| `"binned"` | the exposure summary below; undeclared offsets only, a declared source rejects it |

A per-unit *offset* block is one row applied by multiplying the named column by its `Relativity` (not as a power):

```
SumInsured | Relativity | Weight
per_unit   | 1.0        | 6000.0
```

`log(Exposure)` gives a scale of exactly `1.0`; `log(Term/12)` gives `1/12`.

**It has no bounds and no extrapolation rule.** Nothing in it is estimated, so nothing is known only
over a training range — the relation holds at a sum insured of 10m on a book that saw 442k for
exactly the reason it holds at 10k. The binned alternative could not: its top bin capped every risk
above the fitted range at that bin's average. Measured on a continuous sum-insured offset, 6,000
rows with 5,998 distinct values — binned, all 6,000 receive a factor that is not their own and the
worst is out by **1.022e+00**, more than double; per-unit, the worst row is out by **9.99e-16**.

The relation is derived on the log scale and verified on the multiplier scale against
`offset_mapping_rtol`, relative to the block's own scale, on every row. Relative and not also
absolute: a multiplier is scale-free, so an absolute tolerance acts as a relative one of
`atol/scale` and loosens without limit as the scale shrinks — on `log(SumInsured/1e6)` the `1e-12`
default would admit a 1e-6 departure. The discrete path is relative for the same reason: multipliers
of 1e-13 and 2e-13 in one level sit within the `1e-12` absolute default of their geometric mean, so
the level would publish as exact while mis-rating its rows by 41.4% and 29.3%. Both offset paths
are therefore relative only, and the `offset_mapping_atol` keyword has been **removed** rather than
left in place doing nothing — passing it is now a `TypeError`. A column the offset is not
proportional to is refused by name rather than approximated.

Low cardinality is left alone: `Term ∈ {12, 36}` still exports as the two-row lookup `12 → 1`,
`36 → 3`, because for a handful of levels a lookup already *is* the exact answer and asks nothing
of the consumer.

**An undeclared offset follows that same rule.** Exported with no `offset_source=`, an offset above
the cap is one `per_unit` row as well — keyed on the offset multiplier rather than on a column,
because the exporter is not told which column produced the offset and does not guess one from the
frame. Its `Relativity` is exactly `1.0`: the consumer computes `exp(offset)` and the block hands
that number back unchanged. That reads as though it says nothing, and it says exactly as much as the
binned block it replaces — which was *also* keyed on the multiplier, so a consumer had to compute the
same number before it could look anything up, and then received its bin's exposure-weighted average
instead of the value it had just computed. Nothing bins an offset now unless a caller asks for it by
name with `offset_kind="binned"`.

**This changes the exported block for any model with a continuous offset and no `offset_source=`.**
Where such a model used to ship a block of `n_bins` rows keyed on interval strings, it now ships one
row keyed `per_unit`, carried on the new `offset_per_unit` block kind. A consumer that stages the
binned form — matching a computed multiplier against an interval key — needs the per-unit kind before
it can load such a workbook; exporting with `offset_kind="binned"` reproduces the old shape in the
meantime. What it reproduces was never rateable: the factor it returns is the bin average of a number
the consumer had already computed exactly.

The workbook includes selected-bin rating tables, a discretization impact sweep, and a structured
Model Summary sheet. The sweep runs the `impact_bins` ladder — `20, 50, 100, 200, 250` by default —
**plus the `n_bins` the workbook was actually exported at**, marked by the sheet's `exported` column.
That row is the one that describes the table in hand. Take it rather than the smallest number on the
sheet: each row is an independently measured error at its own resolution, not a point on a curve
guaranteed to fall — a finer grid shrinks the worst-case bound, but successive nearest-node grids are
not nested, so a nearer node can carry a value further from a given row. Passing `impact_bins=()`
skips the sweep, leaving the worksheet present with its headers and no rows.

The sweep covers the binned and sampled model terms: main-effect spline and polynomial terms,
varying-slope interactions (`SplineNumeric`) across their spline rating bands, and surface
interactions (`TensorInteraction` and `PolynomialInteraction`), which are sampled onto a grid rather
than binned into intervals. Each surface interaction's row is keyed on the interaction's name and
its `actual_bins` counts the grid's *cells*: a continuous-by-continuous interaction is sampled at
`n_bins` points per axis (so 20 reports 400 where a main effect reports 20), whereas an ordered
factor (`OrderedCategorical`) crossed with a curve prints one row or column per level name rather
than sampling the factor axis, so `actual_bins` counts its distinct level scores times `n_bins`.
Crossing two ordered factors exports an exact cell table with no binning and is omitted from the
sweep. The metric columns are **joint** over everything discretised at that resolution — within one
`n_bins` group only `feature` and `actual_bins` vary.

An **offset multiplier** block asked for as `offset_kind="binned"` is swept too, under its own
`Offset Multiplier` row, and its approximation is part of the joint metrics; under the default the
offset is exported exactly and there is nothing to sweep.

The sheet's discretized prediction is the workbook's own unclipped product. If that product
overflows or underflows to zero on some row at the exported `n_bins`, the export stops with an
`OverflowError`, even when `impact_bins=()`; raise `n_bins` or leave those terms exact.

The `ModelOverview` and
`TermInference` Excel tables use typed cells for metrics, estimates, intervals, and p-values instead
of storing the formatted console summary as one text column. The editor exposes the same workbook
through **Export > Excel rating workbook** when explicit training or retained fit data is available
and the session's model meets the log-link requirement above.

Excel export remains expanded over the exact original categorical levels, regardless of the most
recent summary view. `export_rating_tables()` does not accept `level_display` and does not emit the
summary-only `Level group` column or `G1` metadata.

## Families

| Family | Variance function | Use case |
|--------|------------------|----------|
| `Poisson()` | V(μ) = μ | Claim frequency |
| `NegativeBinomial(theta=1.0)` | V(μ) = μ + μ²/θ | Overdispersed frequency |
| `Gamma()` | V(μ) = μ² | Claim severity |
| `Tweedie(p=1.5)` | V(μ) = μᵖ | Pure premium (frequency × severity) |
