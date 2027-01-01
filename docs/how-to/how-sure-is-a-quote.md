# How sure is a quote, and what is driving it?

When you look at a quote for one risk, two questions usually follow: how sure are we of this prediction, and what is pushing it up or down? Three methods answer both, with the same names on `SuperGLM`, `SuperLSS`, `SuperGLMRegressor`, and `SuperGLMClassifier`: {py:meth}`~superglm.SuperGLM.mean_interval`, {py:meth}`~superglm.SuperGLM.term_contributions`, and {py:meth}`~superglm.SuperGLM.predict_link`.

Before reading any interval, keep two boundaries in mind:

- The interval is for the **average of many such risks** under the fitted model — how far the prediction would move if you refitted the same terms on another sample from the same book. It is never the range of a single claim (for one claim, use {py:meth}`~superglm.SuperLSS.predict_quantile` or {py:meth}`~superglm.SuperLSS.posterior_predictive`).
- The interval does not tell you whether the model is right for that segment. Check actual claims against predictions first, as in the next section.

The examples below run on the French motor dataset `freMTPL2` (678,007 policies). `book` holds one row per policy, indexed by policy number, alongside `n_claims` and `log_exposure`; `claims` holds one row per claim (joined to the policy table) with `ClaimAmount`.

## Check claims against predictions first

Start by checking how well the model matches held-out claims across the rating factors that matter. A narrow interval on a biased curve only tells you the bias is precisely estimated.

```python
import numpy as np
import pandas as pd

from superglm import Categorical, GammaLS, Numeric, RandomEffect, Spline, SuperGLM, SuperLSS, cat, s

terms = {
    "DrivAge": Spline(),
    "VehAge": Spline(),
    "BonusMalus": Spline(),
    "VehPower": Numeric(),
    "VehBrand": Categorical(),
    "Region": RandomEffect(),
}


def by_bonus_malus(terms, held_out):
    """Compare held-out claims with predictions at every bonus-malus level with at least 100 claims."""
    model = SuperGLM(family="poisson", features=terms, discrete=True)
    model.fit_reml(book[~held_out], n_claims[~held_out], offset=log_exposure[~held_out])
    predicted = model.predict(book[held_out], offset=log_exposure[held_out])
    seen = pd.DataFrame({"claims": n_claims[held_out], "predicted": predicted})
    seen = seen.groupby(book.loc[held_out, "BonusMalus"].to_numpy()).sum()
    seen = seen[seen["claims"] >= 100]
    return seen.assign(ratio=seen["claims"] / seen["predicted"]).round(2)


held_out = np.random.default_rng(1).random(len(book)) < 0.2
by_bonus_malus(terms, held_out)
```

```text
     claims  predicted  ratio
50   2247.0    2364.40   0.95
54    100.0     106.56   0.94
58    108.0      64.13   1.68
62    240.0     100.09   2.40
68    120.0     183.19   0.66
72    137.0     178.98   0.77
76    138.0     159.01   0.87
80    147.0     143.30   1.03
85    153.0     134.14   1.14
90    145.0     169.89   0.85
95    188.0     211.71   0.89
100   255.0     252.44   1.01
```

A smooth curve of `BonusMalus` alone misses the discrete steps in the French bonus-malus scale: on the held-out fifth of the book, there are 240 claims at 62 against 100 predicted, and 120 at 68 against 183. The 95% mean interval is about ±7% at both points and gives no hint of that miss.

Adding a `RandomEffect` per discrete bonus-malus value alongside the curve fixes the step pattern. Across the values above 50 with at least 100 held-out claims, the actual-to-predicted ratios sit between 0.96 and 1.09, each within the model's interval (±9% to ±13%) and the count's own sampling noise:

```python
book["BonusMalusValue"] = book["BonusMalus"].astype(int).astype(str)
terms["BonusMalusValue"] = RandomEffect()
by_bonus_malus(terms, held_out)
```

```text
     claims  predicted  ratio
50   2247.0    2318.85   0.97
54    100.0      92.25   1.08
58    108.0     112.63   0.96
62    240.0     220.67   1.09
68    120.0     117.01   1.03
72    137.0     130.44   1.05
76    138.0     135.10   1.02
80    147.0     143.44   1.02
85    153.0     146.18   1.05
90    145.0     144.75   1.00
95    188.0     189.84   0.99
100   255.0     262.42   0.97
```

```python
frequency = SuperGLM(family="poisson", features=terms, discrete=True)
frequency.fit_reml(book, n_claims, offset=log_exposure)
```

Checking one factor at a time still cannot spot a missing interaction. Even in this second model, five-fold cross-validation shows that drivers aged 20 to 22 at bonus-malus 100 (3,458 policies) have 316 claims against 248 predicted (1.27 times).

## The interval for a prediction

Build a one-row `typical` risk from the training book — the median of every numeric column and the commonest level of every factor — and construct two example quotes to inspect with `mean_interval`:

```python
typical = pd.DataFrame(
    {c: [book[c].median() if book[c].dtype.kind in "if" else book[c].mode()[0]] for c in terms}
)
quotes = pd.concat([typical, typical]).assign(
    DrivAge=[21.0, 72.0],
    VehAge=[typical["VehAge"][0], 14.0],
    BonusMalus=[95.0, 50.0],
    BonusMalusValue=["95", "50"],
    Region=[typical["Region"][0], "R74"],
)
quotes.index = ["Q17", "Q18"]
frequency.mean_interval(quotes).round(4)
```

```text
       mean  mean_lower  mean_upper
Q17  0.1264      0.1161      0.1376
Q18  0.0367      0.0321      0.0420
```

A few details matter when reading `mean_interval`:

- Without `offset=`, `SuperGLM` predicts at unit exposure (one policy year here); pass `offset=` just as you do to `predict`.
- `mean` equals `predict` bit for bit, and `level` defaults to `0.95`. By comparison, `SuperLSS.posterior_bounds(X, "mean")` defaults to `0.90`, reports the posterior draws' average in `mean`, and puts `predict`'s number in `estimate`.
- Under the default `extrapolation="clip"`, a smooth curve is held flat outside the training range, so its standard error stays at the boundary's error and does not widen further out; with `extrapolation="extend"`, the curve continues and its standard error grows.
- Interval endpoints of separate risks do not add up to the interval of their total: they would add up only if the two predictions' errors moved fully together, and the less two predictions share, the further the sum of their ends sits from the end of the total.
- The interval leaves out shrinkage bias and model-selection uncertainty from `selection_penalty=`. In simulations, a nominal 95% interval held the true mean in 53% of cases after `selection_penalty="auto"` with `fit()`, rising to 89% after `refit_unpenalised()`, 93% with `select=True` under `fit_reml()`, and 94% without selection. Call `refit_unpenalised()` first, or select smooths with `select=True` and `fit_reml()`.
- `SuperGLM` intervals also treat the smoothing parameters as fixed. On `SuperLSS`, pass `covariance="corrected"` to include smoothing-parameter uncertainty; because that covariance is recomputed from the training rows on every call, pass all rows you want to score in one DataFrame.

## What is driving the prediction?

`term_contributions` splits the linear predictor into one column per term relative to a `reference=` row. On a log link, `np.exp` turns each column into a multiplicative factor whose product equals the ratio of the prediction to the reference risk:

```python
parts, errors = frequency.term_contributions(quotes, reference=typical, se_fit=True)
factors = np.exp(parts)
low, high = np.exp(parts - 1.96 * errors), np.exp(parts + 1.96 * errors)
pd.DataFrame(
    {"factor": factors.loc["Q17"], "low": low.loc["Q17"], "high": high.loc["Q17"]}
).round(2)
```

```text
                 factor   low  high
DrivAge            1.01  0.95  1.07
VehAge             1.00  1.00  1.00
BonusMalus         3.20  2.41  4.27
VehPower           1.00  1.00  1.00
VehBrand           1.00  1.00  1.00
Region             1.00  1.00  1.00
BonusMalusValue    0.94  0.70  1.26
```

Keep three rules in mind when explaining a quote from `term_contributions`:

- **`reference=` is required.** Pass `reference=typical` (or another risk) to compare against a concrete benchmark. Passing `reference=None` returns the rating-table contributions measured from each term's own zero (base level, centred smooth mean, or numeric zero) plus an `"Intercept"` column. When a factor has a per-level numeric slope beside it, the factor's column evaluates each level at the numeric input's training average (clamped to a held level's range, matching `relativities()` and `summary()`), and the interaction's column holds the remainder. Without a shared reference, which term looks biggest depends on those arbitrary bases.
- **Read coupled columns together as one product.** Here `BonusMalus` (3.20) and `BonusMalusValue` (0.94) represent one rating factor split across two columns (together 3.00). Each alone looks far more uncertain (2.41 to 4.27) than their product. The same holds for an interaction alongside its parent factors — and for a chain of interactions such as `A:B` and `A:C`: changing `A`'s base level shifts `B`, `C`, `A:B`, and `A:C` (and changing `B`'s or `C`'s shifts `A` and its interaction), while the product of all five stays unchanged.
- **Term standard errors do not add up to the quote's error.** Read the row's own error with `predict_link(quotes, reference=typical, se_fit=True)` for the whole difference.

To inspect one feature on its own without worrying about base levels, vary just that column against `typical`:

```python
ages = pd.concat([typical] * 3, ignore_index=True).assign(DrivAge=[21.0, 45.0, 72.0])
change, error = frequency.predict_link(ages, reference=typical, se_fit=True)
ages[["DrivAge"]].assign(
    factor=np.exp(change),
    low=np.exp(change - 1.96 * error),
    high=np.exp(change + 1.96 * error),
).round(2)
```

```text
   DrivAge  factor   low  high
0     21.0    1.01  0.95  1.07
1     45.0    1.03  1.02  1.03
2     72.0    0.89  0.84  0.94
```

## Compare this year with last year

Pass a frame of the same length as `reference=` to compare each row with its own prior-year record under the same model:

```python
renewal = book.iloc[:1000]
last_year = book.assign(DrivAge=book["DrivAge"] - 1.0).sort_values("DrivAge")

last_year = last_year.loc[renewal.index]
change, error = frequency.predict_link(renewal, reference=last_year, se_fit=True)
moved, moved_error = frequency.term_contributions(renewal, reference=last_year, se_fit=True)
```

- **Align by index first.** Rows are paired by position, so `superglm` raises a `ValueError` if `reference.index` does not match `X.index` in order. Reindex with `last_year.loc[renewal.index]` (resetting both indexes is right only when both frames already hold the same risks in the same order).
- **`reference=` compares two rows under one fitted model.** A difference of "+8%" shows what changed in the risk itself, not how this year's model differs from last year's model.
- An unchanged risk gives a change of `0` with standard error `0`.
- When exposures differ between the two sides, pass `offset=` and `reference_offset=` (`offsets=` and `reference_offsets=` on `SuperLSS`); `term_contributions` then adds an `"Offset"` column for the difference.
- For [a trend that varies along a curve](specify-interactions.md#a-yearly-trend-that-varies-along-a-curve), passing two rows differing only by one step of the numeric column to `predict_link(..., reference=..., se_fit=True)` returns the link-scale slope at that value with its standard error (one column per parameter on `SuperLSS`).

## A level the book never had

For a `RandomEffect` or `FactorSmooth(basis="fs")`, an unseen level — such as a new region `"R99"` — predicts at the **middle** level and widens its interval to include the estimated spread between levels (`random_effects("Region").tau_squared` on `SuperGLM`):

```python
frequency.mean_interval(quotes.assign(Region="R99")).round(4)
```

```text
       mean  mean_lower  mean_upper
Q17  0.1385      0.1109      0.1731
Q18  0.0330      0.0265      0.0410
```

- One warning per call names the term, the unseen level, and how many rows are affected. By contrast, an unseen level of `FactorSmooth(basis="sz")` has no between-level prior and leaves the interval blank (see [When an interval is blank](#when-an-interval-is-blank)).
- For a `RandomEffect`, in a difference between two quotes in the *same* unseen region, the unknown region effect cancels and adds no variance; for `FactorSmooth(basis="fs")`, the unknown curve cancels only at the same covariate value (two different ages in one unseen region still carry extra curve variance). Across two *different* unseen regions, both spreads enter.
- **`predict` and `mean` give the middle new level, not the average new level.** On a log link, the average across new levels sits higher than the middle level: in simulated books with a log-scale spread of 0.6, `predict` was 0.76 to 0.88 of the true average new level.
- **To rate a book of unseen levels**, score the training rows with every row set to an unseen level and the same exposure offset (`frequency.predict(book.assign(Region="R99"), offset=log_exposure)`), take observed claims over predicted claims, and scale `predict` by that ratio. On this book the ratio is 1.02; across the simulated books it landed within 0.97 to 1.01 of the true average.
- **On `SuperLSS`, posterior draws** (`posterior_bounds`, `posterior_predictive`, `portfolio`) draw a random effect per unseen level from the fitted spread, shared across all rows of that level. On a log link, `posterior_bounds`'s mean sits around `exp(tau^2 / 2)` times `predict` — where `tau^2` is the estimated link-scale variance between levels (`1` divided by the term's smoothing parameter, such as `smoothing_parameters_["mean:Region#wiggle"]`) — and higher when few claims leave other coefficients uncertain too (1.88 against 1.65 with four groups of 45 claims). For single log-linked mean families (`PoissonLS`, `GammaLS`, `TweedieLSS`, `NegativeBinomialLS`, mean-parametrised `LogNormalLS` and log-linked `GaussianLS`), `posterior_predictive` and `portfolio` remove the other coefficients' log-normal lift, so their unseen-level mean sits at `exp(tau^2 / 2)` times `predict` alone. The `posterior_bounds` figures sit closer to the average new level than `predict` on simulated claim amounts (0.87 to 1.00) and on counts with more than about one claim per level (1.04 to 1.05), though not on sparse counts averaging under one claim per level (where the draws' mean is 1.19 times the true average against 0.87 for `predict`).
- **The spread itself is estimated.** With 5, 10, and 30 well-measured levels in training, a 95% interval covers a new level in 88%, 92%, and 94% of cases (and less when training levels are thin).
- **If the fit found no spread between levels** (effective degrees of freedom near zero), the warning states that standard errors and intervals are too narrow. When you fixed the smoothing parameter yourself, the unseen-level warning still fires, without that clause.

## Combining frequency and severity

When frequency and severity are fitted separately on log links, their link-scale standard errors add in squares for risks that share no unseen random-effect level across both models. Here `amount` limits each claim to 100,000, so the product below is the expected loss cost limited to 100,000 per claim:

```python
amount = claims["ClaimAmount"].clip(upper=100_000).to_numpy()
severity = SuperGLM(
    family="gamma", features={"DrivAge": Spline(), "VehBrand": Categorical()}
).fit_reml(claims, amount)

f, f_error = frequency.predict_link(quotes, se_fit=True)
m, m_error = severity.predict_link(quotes, se_fit=True)
half = 1.96 * np.hypot(f_error, m_error)
loss_cost = pd.DataFrame(
    {"mean": np.exp(f + m), "low": np.exp(f + m - half), "high": np.exp(f + m + half)},
    index=quotes.index,
)
loss_cost.round(2)
```

```text
       mean     low    high
Q17  332.69  278.40  397.56
Q18   87.88   71.02  108.74
```

With a `SuperLSS` severity model, `predict_link` returns one column per distribution parameter, so take the `"mean"` column:

```python
severity_law = SuperLSS(GammaLS(), mean=[s("DrivAge"), cat("VehBrand")]).fit_reml(claims, amount)

link, error = severity_law.predict_link(quotes, se_fit=True)
m, m_error = link["mean"].to_numpy(), error["mean"].to_numpy()
half = 1.96 * np.hypot(f_error, m_error)
loss_cost_law = pd.DataFrame(
    {"mean": np.exp(f + m), "low": np.exp(f + m - half), "high": np.exp(f + m + half)},
    index=quotes.index,
)
loss_cost_law.round(2)
```

```text
       mean     low    high
Q17  332.69  300.05  368.88
Q18   87.88   75.76  101.94
```

Notice the same predicted means (332.69 and 87.88) but noticeably narrower intervals from `SuperLSS` (300.05 to 368.88 against 278.40 to 397.56). `SuperLSS` standard errors assume the fitted distribution matches the data's variance. Here claim amounts — even limited to 100,000 — vary more than a `GammaLS` with a single constant CV allows, so single-parameter `mean_interval`, `predict_link(..., se_fit=True)`, `term_contributions(..., se_fit=True)`, and single-parameter `posterior_bounds` warn — and `summary()` adds a note — that standard errors and intervals are **about 2.7 times too narrow over the book as a whole** (least affected for sparse or unseen levels), and p-values are too small (a 10-level factor whose labels were dealt at random appeared significant at 5% in 12 of 12 `GammaLS` fits). That factor is one figure for the whole book, not an upper bound or a multiplier to apply row by row: a single level can need more or less — for instance, on a two-region book where the notice reported 1.6, one region's errors were 2.5 times too narrow while the other's were 0.55 times (too wide). `SuperGLM` absorbs that extra variance into its estimated dispersion.

When you see that warning, work through these steps in order:

1. **For the mean**, fit the same terms with `SuperGLM(family="gamma")` (with one CV for all rows, you get the same mean prediction with a dispersion-scaled interval), or a `SuperGLM` Tweedie where some responses are 0. Across 75 simulated books of 10,000 costs with zeros and heavy amounts, a nominal 95% interval held the true mean in 87% to 93% of cases with a `SuperGLM` Tweedie against 60% to 80% with `TweedieLSS`.
2. **Check extreme claims** and consider capping the largest amounts before fitting the mean.
3. **Only for modelling large claims** — never as the first fix for the mean — consider a heavier-tailed distribution, and only after checking claims over predicted by group. On this book, claims for drivers under 25 were 27% to 38% above heavier-tailed laws' predictions (against 0.2% above `GammaLS`), while intervals stayed narrow.

Two further notes when combining models:

- If you combine posterior draws from two separate models draw by draw, pass **different `seed` values** to each model so their draws stay independent.
- To draw what moves a prediction one input at a time, with each pair's extra step separated out and unaffected by base levels, see [Explain one prediction](explain-one-prediction.md).
- A `Splice` does not expose `mean_interval`, `term_contributions`, or `predict_link`; call them on `splice.body_` and `splice.tail_` for each piece separately.

## When an interval is blank

A blank (`NaN`) standard error or interval endpoint is not a software error and does not mean zero. It means the training rows leave that figure open. The fitted prediction (`mean`, and the contributions themselves) stays as the fitted model's value, and one consolidated warning per call names every cause, term, up to five levels or pairs per term, and row count.

An error or interval is left blank when a row depends on:

- a categorical level or interaction pair with no training rows (unless `unseen=` routes it to a group), or whose training responses are all 0 (or all 1 for binary data);
- a declared special level of an `OrderedCategorical` with no training rows;
- a numeric covariate that is non-zero only on training rows whose responses are all 0 (or all 1 for binary data);
- aliased terms the training rows cannot separate (for example, a town paired with the wrong county);
- a level-specific curve evaluated on a covariate stretch where that level had no training rows;
- a level of `FactorSmooth(basis="sz")` that was never seen (predicted at the common curve), or — in a `SuperGLM` severity fit (normal, gamma) — a level with training rows at too few values to identify its curve. A sparse level that keeps the common curve plus its own level offset (count, claim-cost, and binary fits, or a `SuperLSS` severity fit) does have an interval combining the common curve's uncertainty and its level's;
- an unseen level of a `RandomEffect` or `FactorSmooth(basis="fs")` whose smoothing parameter is fixed at `0`.

If curves were changed by hand in the editor or adjusted by a post-fit shape repair, one warning names the changed terms: whole-row predictions and unaffected terms keep standard errors, while a term contribution or row difference that depends only on the changed terms is blank. Passing `reference=` with the same undetermined level cancels that open part out — for instance, comparing two ages for a town paired with the wrong county still has a finite error, even though the town's own prediction does not.

When writing an underwriting or referral rule on interval width, negate the pass condition so blanks are referred rather than waved through:

```python
interval = frequency.mean_interval(quotes)
refer = ~(interval["mean_upper"] / interval["mean"] <= 1.25)
refer
```

```text
Q17    False
Q18    False
dtype: bool
```

Written as `~(ratio <= 1.25)`, any `NaN` evaluates to `True` and triggers a referral; writing `ratio > 1.25` evaluates `NaN > 1.25` as `False` and lets undetermined risks slip straight through.
