# Check the size of a curve

A curve of `k` functions can bend only so often, and smoothing never adds a bend. When rows hold a pattern the curve has no room for — or when a `SuperLSS` smoothing search stops on a straight line — nothing in the fit says so. `model.curve_check()` reads the fitted rows and gives one row per curve: what to type and how much deviance it should save on as many new rows from the same population. It prices basis sizes and held-off values without refitting, and refits only to confirm a straight-line curve in `SuperLSS` (leaving the fitted model unchanged). It runs only on request; `summary()` neither runs nor mentions it.

**What this figure shows (`freMTPL2` recounted claims).** A Poisson `SuperGLM` on 678,007 policies (26,383 claims, 358,359 policy-years) with four 10-function curves, three factors (`VehBrand`, `Region`, `VehGas`) and log exposure as offset. Left: each Bonus-Malus value's claims over expected. Right: the curve before and after holding named values off it. Hover or click a note to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/curve-check/curve_check.png" width="1650" height="630" alt="Two panels on 678,007 freMTPL2 policies across Bonus-Malus 50 to 100: left shows claims over what a 10-function curve expects with 18 standing-apart values highlighted; right compares the original curve with the refitted curve and held-off values.">
      <svg class="sg-marked__overlay" viewBox="0 0 1650 630" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="problem" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>58 and 62 claim about twice what the curve expects</strong><span class="sg-marked__tag">problem</span></div><p>Left panel, claims over expected with two-standard-error bars. Values standing above the curve are 62 (2.44), 58 (1.87), 77 (2.47), 75 (1.99), 88 (2.91), 71 (1.69), 52 (1.52), 55 (1.43), 56 (1.56), 63 (1.45) and 53 (1.52), plus 125 (1.26) off the chart; every one follows a claim.</p></div></li>
      <li class="sg-marked__item" data-kind="problem" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>64, 68, 72 and 76 claim two thirds to three quarters of expected</strong><span class="sg-marked__tag">problem</span></div><p>Values standing below the curve are 68 (0.65), 64 (0.66), 72 (0.69), 76 (0.76), 57 (0.78), 60 (0.82) and 50 (0.97). All lie on the claim-free ladder; the 10-function curve passes between the two groups and fits neither.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>50 holds over half of the policies and pulls the curve towards itself</strong><span class="sg-marked__tag">note</span></div><p>Policies at 50 claim 0.97 of what the curve expects only because their weight bends the curve onto them; that gap is still 11 standard errors (well past the four-standard-error cutoff), so 50 is held off too.</p></div></li>
      <li class="sg-marked__item" data-kind="fine" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>95 and 100 lie on the curve</strong><span class="sg-marked__tag">fine</span></div><p>New drivers start at 100 and step to 95 after one claim-free year, where the curve matches actual claims.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1650,
  "height": 630,
  "rings": [
    {"id": 1, "kind": "problem", "cx": 258, "cy": 211, "rx": 47, "ry": 67, "r": 0, "bx": 258, "by": 120},
    {"id": 2, "kind": "problem", "cx": 391, "cy": 476, "rx": 94, "ry": 25, "r": 0, "bx": 391, "by": 427},
    {"id": 3, "kind": "note", "cx": 125, "cy": 427, "rx": 21, "ry": 14, "r": 0, "bx": 125, "by": 389},
    {"id": 4, "kind": "fine", "cx": 757, "cy": 419, "rx": 47, "ry": 21, "r": 0, "bx": 757, "by": 374}
  ]
}
  </script>
</div>
```

## Run it

```python
table = model.curve_check()
print(table.loc[0, "try"])
```

| term | k | try | saves | saves_se | values |
|---|---|---|---|---|---|
| BonusMalus | 10 | `specials=["62", "58", "77", "68", "64", "72", "75", "88", "71", "76", "52", "55", "56", "63", "57", "53", "60", "125", "50"]` | 1,728.5 | 89.4 | 62 (2.44), 58 (1.87), 77 (2.47), 68 (0.65), 64 (0.66), 72 (0.69), 75 (1.99), 88 (2.91), 71 (1.69), 76 (0.76), 52 (1.52), 55 (1.43), 56 (1.56), 63 (1.45), 57 (0.78), 53 (1.52), 60 (0.82), 125 (1.26), 50 (0.97) |
| DrivAge | 10 | | 14.0 | 7.4 | |
| LogDensity | 10 | | 0.0 | 0.1 | |
| VehAge | 10 | | -0.6 | 3.0 | |

The omitted `note` column reads `Spline(k=80, knot_strategy="quantile_tempered") instead would save 1,845 ± 92` for `BonusMalus` and is empty for the rest. Rows with something to type in `try` come first, followed by the rest, each group sorted by descending `saves`. Print `table.loc[0, "try"]` so the table does not truncate the top remedy. On `SuperLSS`, every parameter's curves appear with a `parameter` column, and `saves` is the fall in `-2 * log_likelihood` after the extra coefficients' own cost.

- `k`: current basis size.
- `try`: what to type when a change clears the reporting thresholds, which keep small noise silent. It is filled once `saves` exceeds two standard errors, ten dispersions and 0.01% of the model's residual deviance (ten and 0.01% of rows in `SuperLSS`).
- `saves`, `saves_se`: estimated deviance saved on as many new rows from the same book after paying for extra coefficients, and its standard error. `saves` is the figure of the change in `try`, or of the best change looked at where `try` is empty. Read it beside `table.attrs["explained"]`, the deviance the whole model saves over the intercept alone (`8,515.8` here).
- `values`: weighted claims over expected per held-off value (mean difference on an identity link; `above` or `below` in `SuperLSS`). Heavy values pull the curve towards themselves, keeping their ratio near 1 (`50` above).
- `note`: caveats, competing remedies, random-levels advice, or why a term was skipped.

Each row holds the other curves fixed. When correlated columns both flag a pattern, apply the first row, refit, and check again. In a `SuperLSS`, where refitting would move the other parameters too, a refit can save more or less than is said.

## Do what it says

### A larger curve: `Spline(k=20)`

Replace the term's `k` and keep its other arguments. After `fit_reml()`, smoothing is chosen again on refit, so extra functions cost time and hardly any accuracy. After `fit()`, where the smoothing is given, extra functions cost accuracy too: choose it again.

`try` picks the fewest functions that reach nine tenths of the best saving. When `knot_strategy="quantile_tempered"` appears, it moves knots to where the rows sit. When a column is binned into fewer bins than distinct values, `try` prints rounded `Spline(knots=[...])` instead; copy that list into your `Spline` so the refit places its knots where the check placed them. Other knots in `try` can also come from a missing-value code such as `99` or `999`, so inspect those rows before refitting. Interactions built on the curve inherit the new basis (omitted from `saves`), and the note names them.

In a sparse tail, a new curve can swing far without affecting `saves`. Past a factor of ten from the fitted curve, the note names the range and row count. Inspect the plot there after refitting, and clip the tail (`X["value"].clip(upper=...)`) if appropriate.

### Values held off the curve: `specials=["62", "58"]`

**Inspect those rows first.** Exposure in the wrong unit, a missing-value code (99, 999) or a recording shift looks identical to a real difference and belongs in a data fix. Savings apply to new rows from the same book, not to next year's.

For a numeric column, keep the `Spline` unchanged and add a factor beside it with one level per named value and `"other"` for the rest:

```python
label = X["BonusMalus"].map("{:.10g}".format)
apart = ["62", "58", "77", "68", "64", "72", "75", "88", "71", "76", "52", "55", "56", "63", "57", "53", "60", "125", "50"]
X["apart"] = label.where(label.isin(apart), "other")
features["apart"] = Categorical(base="other")
```

In a `SuperLSS`, add `sg.cat("apart", base="other")` to the predictor of the parameter the row names.

Refitting moves this model from 55.8 to 74.7 df. The other curves move a little (`DrivAge` by up to 15% at one age and 6% on average here), while the check still has nothing to say of them.

Give prediction data the same `apart` column. Unseen values map to `"other"` and score from the curve, which still enters interactions and `SuperGLM`'s `screen_interactions`. An `OrderedCategorical` takes `specials=[...]` directly, though interactions on it are then refused. Where one rule explains the values, a plain yes/no column is simpler. Held-off values do not follow a shape rule (the note says so). When a larger curve saves more, the note names it: apply `try`, refit, and check again.

Why these 19 values stand apart: on the ordinary French scale, the coefficient runs from 0.50 to 3.50 in steps cut to two decimals, and the column holds 100 times it ([Code des assurances, annexe à l'article A121-1](https://www.legifrance.gouv.fr/codes/id/LEGIARTI000036754143/2018-04-01/)). Each claim-free year cuts 5%, so a driver starting at 100 steps through 95, 90, 85, 80, 76, 72, 68, 64, 60, 57, 54, 51 and 50. A fault claim adds 25%: 62 comes from a claim at 50, followed by 58, 55 and 52 in claim-free years; 77 is one claim at 62, and 125 is one at 100. Every named value below the curve sits on the claim-free ladder, and every one above it can only be reached after a claim. The number therefore carries claim history as well as rank.

### A curve left straight in `SuperLSS`: `fit_reml(X, y, lambdas={...})`

A converged `SuperLSS` `fit_reml()` can still leave a curve straight (or flat, for a closed or first-order curve) even when a bent curve on the same basis has a lower REML criterion, because that simpler curve is its own local minimum. `model.curve_check()` is the way to look: for each eligible curve that stopped there, it prices the curve's own basis starting from the lowest REML minimum on its grid, confirms any saving above the thresholds with a refit (leaving `model`'s fitted estimates unchanged), and fills `try` only when that refit converges with a lower REML criterion (reporting the fall in `note`). (`SuperGLM` is not checked this way because its search already looks for a lower minimum itself.)

When `try` prints, for example, `fit_reml(X, y, lambdas={"scale:temperature#wiggle": 3.5})`, refit a fresh model with that `lambdas=` mapping and repeat all of your other `fit_reml()` arguments (such as `sample_weight=`, `truncation=`, `censored=` or `initial_lambda=`); any other `lambdas=` entries from the original fit are already in the printed dictionary.

Judge the refit on held-out rows with `model.compare(refit, X_test, y_test)`. When rows belong to groups (such as repeated sites, subjects or dates), pass `cluster=` to `curve_check(cluster=...)` before acting on it: without `cluster=`, a straight curve can be named only because it fits group noise.

This check skips fits with fixed smoothing (`fit()` or a fixed smoothing parameter on that curve), unconverged fits, models fitted with `cluster=` or an estimated `change_point()`, curves with a shape rule or more than one penalty (most `select=True` curves and multiple orders, `m=(1, 2)`), interactions, and calls that pass `k=`. Where values differ one by one, the note on places or customers below comes first; otherwise a confirmed refit takes precedence over larger sizes or held-off values (refit and check again).

### Nothing to type, and a note on places or customers

When every distinct value differs on its own (such as one density per town), a larger curve or named list memorises training towns and hurts on unseen ones. `try` mostly stays empty, and the note names `RandomEffect()` with an estimate of what a random level per value would save on as many new rows of the same values. Add `RandomEffect()` on a copy of the column as text, beside the curve; unseen values then score from the curve. The note can appear for a scale such as Bonus-Malus too, and that addition is right there as well. Pass `k=` to test a larger curve anyway.

## What it does not look at

- **Empty `try` does not prove a curve large enough.** Smaller patterns stay silent; held-out `compare()` is the proof.
- **Missing-value codes.** A code such as `0`, `99` or `999` for "not known" is usually not found, because the fitted curve has already bent to it. Look at a column's most frequent and most extreme values before fitting.
- **Step jumps and interactions.** Jumps (`.jump(at=...)`) are not searched — check the plot first. Run `screen_interactions` (`SuperGLM`) after settling main curves; sizes inside interactions are unchecked.
- **Selection penalties.** Active `selection_penalty` in `SuperGLM` is refused (`RuntimeError`) because it shrinks larger curves too; check `model.refit_unpenalised(...)`.
- **Shape rules and multi-order `SuperLSS` curves.** Under a shape rule, every size is tried under the rule, so a pattern the rule forbids is not reported. Multi-order `SuperLSS` curves (`m=(1, 2)`) are skipped when smoothing is estimated; refit with a larger `k`.
- **Unretained or edited fits.** Models with `retain_fit_state=False` (`retain_rows=False` in `SuperLSS`) or hand edits cannot be checked.
- **Effective degrees of freedom near `k` are no guide.** Across nine motor-book subsets, `curve_check()` spoke of `BonusMalus` at 58%–76% of `k` (telling a size or values in six, and random levels in three), while `DrivAge` needed nothing at 64%–85%.

## Rows that belong together: `cluster=`

By default each row is treated as independent. When policies share a customer or town, pass `cluster=` (one label per fitted row) so `saves` and `saves_se` reflect cluster noise; a curve fitting only towns then stays silent. On a `SuperGLM` fitted with `fit_ncv(groups=...)`, `curve_check()` reuses those groups automatically when `cluster=` is omitted. Curves using degrees of freedom for half the clusters or more get no figure, as too few clusters remain to measure noise.

## A size of your own: `k=`

Pass `k=` to evaluate one basis size on every curve regardless of thresholds:

```python
model.curve_check(k=40)[['term', 'k', 'try', 'saves', 'saves_se']]
```

```text
         term   k           try  saves  saves_se
0  BonusMalus  10  Spline(k=40)  292.7      35.0
1     DrivAge  10  Spline(k=40)    7.5       8.1
2  LogDensity  10  Spline(k=40)    0.0       0.1
3      VehAge  10  Spline(k=40)   -1.7       3.2
```

## How the figure is made

Each row gives its log-likelihood score and working information at the fit, summed by value or bin. Candidate bases are re-solved on those totals with the rest of the model fixed — profiling out the intercept and the categorical factor most tied to the column — and smoothing is re-selected as at fit time (or kept as given when fixed). With score vector $u$, information $A$, new coefficients $g$, empirical score-total covariance $M$ and penalised inverse $TT^\top$, the deviance saved on as many new rows is estimated by

$$2u^\top g - g^\top A g - 2\operatorname{tr}(T^\top M T),$$

differenced against the fitted curve, with standard error from Bellec and Zhang (2021), *Ann. Statist.* 49(4). Held-off values are chosen in rounds by studentised residuals (starting past four standard errors), stopping if neighbours lean the same way so smooth patterns get a larger `k`. The reported remedy is re-read across rows until `saves` and `saves_se` settle. For a curve left straight (or flat, for a closed or first-order curve) in a converged `SuperLSS` `fit_reml()` without fit-time `cluster=` or an estimated `change_point()`, the curve's own basis is also priced starting from the lowest REML minimum on the grid, and a single refit from that smoothing parameter confirms a lower converged criterion before `try` names it.

`saves` estimates the fall in `deviance + 2 * dispersion * effective_df` on refit. For counts and yes/no answers, and in every `SuperLSS`, that equals the fall in `-2 * log_likelihood + 2 * effective_df`; for amounts in a `SuperGLM` it is that figure times the dispersion (`result.phi`), so divide by `result.phi` before holding it against AIC. Even at dispersion 1, it is close to — not equal to — AIC: AIC also counts choosing smoothing (0 to 2 df per curve, up to 4 points), refits move other terms too, and AIC assumes model variance whereas `saves` uses empirical row scatter. Because the check searches across curves and sizes, a saving that has only just passed reads high on average (about 1.4× the true saving between two and three standard errors). On five held-out folds of this book, refitting training-named values saves 1,649 deviance on held-out policies (1,729 ± 89 estimated for a full-size new book), against 1,434 for a 115-function curve. The figure and the main `freMTPL2` numbers come from `docs/scripts/curve_check_figures.py`.
