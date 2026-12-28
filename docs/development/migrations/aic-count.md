# Migration: what AIC and BIC count

*Ships in the release after 0.45.0.*

Two lines recover the previous AIC and BIC:

```python
q = model.metrics(X, y, sample_weight=w, offset=o)
old_aic = -2 * q.log_likelihood + 2 * q.effective_df
old_bic = -2 * q.log_likelihood + np.log(n) * q.effective_df
```

Pass the same `sample_weight` and `offset` the model was fitted with, or leave out the ones it did
not have. Here `n` is the number of positive-weight rows, or `sum(sample_weight)` when the model
declares `weight_semantics="frequency"`. The two lines do not recover the old AICc, and on a
`fit_reml()` model with claim-free levels or interaction cells they read 2 per counted level above
the stored AIC and `log(n)` per level above the stored BIC (section 2 below).

## 1. AIC counts everything the fit estimated

### What changed

- AIC and AICc now use `metrics().aic_df` (`effective_df`, what choosing the smoothing cost, and 1
  for each estimated dispersion, Tweedie power or negative binomial size). BIC and EBIC count
  `effective_df` plus 1 per estimated family parameter, without the smoothing's part;
  `vuong_test(correction="aic")` and `vuong_test(correction="bic")` use the same counts. See
  [What AIC and BIC count](../../explanation/families-and-weights.md#what-aic-and-bic-count).

### What moves

| Fit | AIC | BIC, EBIC |
| --- | --- | --- |
| `fit()`: Poisson, binomial, negative binomial with given size | Unchanged | Unchanged |
| `fit()`: Gaussian, Gamma, Tweedie | `+2` | `+ log(n)` |
| `fit_reml()` (and `fit_ncv()`, Poisson log): Poisson, binomial, negative binomial with given size | `+ 2 ×` the smoothing's part (`0` to about `4` per smoothing parameter) | Unchanged |
| `fit_reml()` (and `fit_ncv()`, Gaussian identity): Gaussian, Gamma, Tweedie | `+2` for dispersion plus `2 ×` the smoothing's part (up to `4` per parameter with many rows; up to `6` with three rows per level and `8` with two for a random effect) | `+ log(n)` |
| Power from `estimate_p()`, size from `estimate_theta()` or `theta="auto"` | `+2` more | `+ log(n)` more |

- AICc uses `aic_df`, moves slightly more than AIC (`2.04` against `2.00` on 2,000 rows; more on
  small samples), and returns `inf` when `n <= aic_df + 1`.
- The final row applies only to the fit published by the estimating call. Your own `fit_reml()` at
  that fixed power or size does not count it (`9955.6` against `9957.6` from
  `estimate_p(fit_mode="reml")`).
- Coefficients, smoothing parameters, predictions, deviance and log-likelihood do not move.
  Standard errors, term tests and `drop1()` do not move either, except after `fit_reml()` with a
  claim-free level or cell (section 2; in Gaussian, Gamma and Tweedie fits, standard errors shift
  by about 0.075% for three such levels in 2,000 rows).
- After `fit()`, the shift is the table's exact amount and can be applied by hand; after
  `fit_reml()` and `fit_ncv()`, each model moves by its own amount. A stored old AIC already equals
  what the two lines above give, so apply them to the new model only — or recompute both in one
  release.

### Where you see it

- `summary()` prints the count beside the log-likelihood whenever `aic_df` prints differently from
  `Df (effective)`, such as `Log-Likelihood: -1911.6 (30.25 df)`.
- A line under the `summary()` table lists the parts of `aic_df`.
- Exported workbooks add a **Df (AIC)** row below EBIC (moving any rows for an estimated size or
  power down by one).

### What to do

- Remove any hand-added `+ 2` for an estimated dispersion, always. Remove a hand-added `+ 2` for a
  Tweedie power or negative binomial size only for the fit returned by `estimate_p()`,
  `estimate_theta()` or `theta="auto"`; keep it for your own refit at that number, which counts
  nothing for it.
- Update run trackers that compute AIC from logged metrics to use `aic_df` instead of
  `effective_df` (both `metrics_for_logging()` and `training_telemetry()["fit"]` include it).
- A Gaussian `fit()` reads 2 above statsmodels (which omits the scale) and agrees with R's `glm`.
  After `fit()`, Gamma matches glmmTMB and gamlss and Tweedie matches glmmTMB; most other programs
  read the likelihood at another dispersion and differ (freMTPL2 Gamma: 449,449 here, 449,885 in
  R's `glm`, 495,050 in statsmodels). Compare differences within one package, and read compared
  AICs from the same surface (`metrics()` or `summary()`, especially for binned fits).
- With weights or an offset, AICs do not compare between programs even in differences: prior
  weights represent averaged rows here versus replicated rows in mgcv, R's `glm` and glum, and
  mgcv's `bam(offset=...)` and glum's `aic()` omit the offset from their likelihoods.
- Whenever `to_python()` writes estimated sizes, powers, held smoothing parameters or offset terms
  as fixed inputs, running the script on the same rows reproduces the fit with a lower AIC and a
  `#` comment at the top states how many degrees of freedom that accounts for.
- **Files saved by earlier releases:** a model saved by 0.45.0 or earlier is counted the new way on
  load, from what it kept. Earlier-release editor edits and `refit_unpenalised()` lost part of
  that record: `summary()` warns for hand-moved points (smoothing omitted; an estimated size is
  also lost without a note) and **Refit offsets** (held df omitted — 9.6 on AIC and 34.9 on BIC in
  one book), while typed λ, merged levels and `refit_unpenalised()` cannot be detected (2 to 4 too
  low on AIC). Refit such models to recover the full count.
- **Files saved by this release and opened in 0.45.0:** `metrics()` reads the old count while a
  cached `summary()` prints the new one (`5454.5` against `5456.7`); saves after `estimate_p()` do
  not open in 0.45.0.

## 2. `fit_reml()` counts claim-free levels and cells

- `fit_reml()` now counts 1 per independent claim-free level or interaction cell in `effective_df`
  and the term's EDF, matching `fit()`. Most appear in interactions (freMTPL2 region by brand has
  13 claim-free cells; region alone has none), as well as 1 per separated
  numeric term, per-level numeric slope, or multi-term set. A curve that loses
  all its rows alongside a held flag adds what those rows could identify of it
  (0 if all sit at one covariate value, 1 if at two or more).
- AIC rises by 2 per counted direction and BIC by `log(n)`.
- The same release excludes those rows from `fit_reml()`'s smoothing search and
  coefficient solve (see [Separated cells](../../how-to/specify-interactions.md#separated-cells-exposure-without-response)),
  so other rows' coefficients, smoothing, predictions and standard errors move
  to those of the book without them. Pearson's `phi`, residual-df tests and
  Cook's distance count neither these rows nor the held degrees of freedom.
- Previously, `drop1()` subtracted 1 df per claim-free level from every other term's row in every
  family (on freMTPL2 region by brand, four splines and `VehGas` stood at `0.0001` df and a useless
  curve gave `p = 0.00004`; it reads `1.29` df and `p = 0.48` now). Review earlier `drop1()` tables
  from fits with claim-free levels or cells.
- Saved 0.45.0 or earlier models have their claim-free levels and cells counted on load across
  total EDF, per-term EDF and `drop1()`, matching a fresh fit. One case remains: a claim-free level
  identical to a level of another factor (such as a make with one model) is counted twice (`+2` AIC
  and `+log(n)` BIC); refit the model to clear it.
- The same +1 count now applies to a factor level paired with a curve-by-level interaction on a
  stretch of an `OrderedCategorical` (such as `above(...)` or `below(...)`) when every response
  for that level outside the stretch sits on a boundary (for example, all 0) while responses inside
  the stretch do not. Because the stretch curve absorbs any constant shift on the stretch without
  penalty, the level's main effect acts only on the boundary rows outside it: `effective_df` rises
  by 1 per independent such level (AIC by `+2`, BIC by `+ log(n)`) on unbinned `SuperGLM.fit_reml()`
  and on both unbinned and binned `SuperLSS.fit_reml()`, so the exact and binned routes now agree
  with each other and with a plain separated factor level's count.
- Under default `separation="warn"`, `SuperGLM.fit_reml()` holds those outside-stretch rows out of
  the smoothing search like other separated cells; both `SuperGLM` and `SuperLSS` now emit a
  `SeparationWarning`, withhold the affected level's standard error and curve test, and flag those
  rows with `NonEstimablePredictionWarning` at prediction time. A level bounded by a fit-time
  relativity cap adds nothing; under `SuperGLM` `separation="error"` or `"ignore"`, the REML hold
  is off and the exact and binned routes can still differ by 1.

## 3. `term_drop_diagnostics()` fills `delta_aic` and `delta_bic`

- Both columns now report AIC and BIC changes when each term is dropped (previously `NaN`);
  positive values favour keeping the term, with other terms' smoothing and any estimated size or
  power held fixed. On a term with `missing="level"`, the blank-row level counts as one parameter
  in AIC and BIC (just like a separate indicator column beside the term), while `missing="average"`
  adds none; dropping the term in `term_drop_diagnostics()` or `drop1()` removes its blank-row
  level too (see [Rate policies with a blank value](../../how-to/rate-blank-values.md)).
- Do not trust `delta_aic` on overdispersed claim amounts: on freMTPL2's 26,383 amounts (Gamma,
  capped at 100,000), a factor whose 40 levels were dealt out at random reads `delta_aic = +109`
  beside `p = 0.93` and `delta_bic = -210`. `summary()` warns while the drop table does not; read
  `p_value` or use `cross_validate()` there.
- Both columns return `NaN` with one warning whenever `y`, `sample_weight` or `offset` does not
  match the fit (including omitted weights or offset), while `drop1()` columns stay filled. Only
  `y`, `sample_weight` and `offset` are compared, so a wrong `X` is not noticed.
- Dropping the only smoothed term can differ from two separate `fit_reml()` calls by several
  points, sign included, because an unsmoothed fit switches dispersion rule (`n * log(n / (n - r)) - r`
  for Gaussian, `r` the smaller model's `effective_df`). The table uses the full fit's rule for both.

## 4. The editor

- Typing a λ, merging levels, hand-editing a curve and **Refit offsets** keep the opened fit's
  estimated costs on the same rows (previously **Refit offsets** dropped the edited curve's df from
  AIC, improving AIC by about twice that number). A refit on other rows pays only for what it
  estimates on them.
- Hovering or focusing **Total EDF** shows what AIC counts whenever it differs from Total EDF. Both
  summary tables in the **Final fit** report include a **Df (AIC)** row.
