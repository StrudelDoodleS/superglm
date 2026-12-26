# Families, fitting routes, distributions and tails

Open when choosing a model family or fitting method, or when the task needs spread, quantiles, multiple classes, extra zeros or large-claim tails rather than a mean alone. In the snippets below, `df`, `y`, `exposure` and `test`, `y_test`, `exposure_test` are training and held-out policy counts; `claims`, `amount` and `claims_test`, `amount_test` are training and held-out individual claim amounts. Take columns, thresholds and `k` from the task, not the examples.

## Which model for which question

| Question | Model | Watch out for |
|---|---|---|
| Claim counts | `family="poisson"` with `offset=np.log(exposure)` | overdispersion: try `sg.NegativeBinomial("auto")` |
| Binary outcome | `family="binomial"` | relativities are odds ratios, not probability ratios |
| Three or more unordered classes (cover, channel, claim type) | `sg.SuperLSS` with `sg.MultinomialLSS(classes)`, or `sg.SuperGLMClassifier` | pass `classes` to `MultinomialLSS`; relativities multiply odds against the reference, not probabilities |
| Average claim amount | `family="gamma"`, one row per claim (or `sg.SuperLSS` with `sg.LogNormalLS()` for log-normal amounts) | if rows store averages, pass claim count as `sample_weight`; `gamma` is a poor guide to large tails |
| Pure premium (cost per policy, many zeros) | separate count and amount models, or `sg.families.tweedie(p=1.5)` | two models show whether a shift comes from frequency or severity |
| Counts or amounts with extra zeros, or separate "whether" and "how much" drivers | `sg.SuperLSS` with `sg.ZIP()`, `sg.ZINB()`, `sg.ZIT()` (or with `tied=True`) or `sg.Hurdle(base)` (e.g. `sg.PoissonLS()`, `sg.GammaLS()`) | check observed against predicted zeros first (low exposure alone makes many zeros); prior weights are refused |
| Spread, percentiles or exceedance probabilities | `sg.SuperLSS` with a distributional family such as `sg.LogNormalLS()` or `sg.GammaLS()` | pass each modelled parameter as a keyword (`mean=[...]`, `scale=[...]`); omitted parameters stay constant |
| Heavy tail following its own law | `sg.Splice(body, threshold=...)` | you choose the threshold; the fit does not |

If a report quotes two outputs for the same row (such as a mean and a quantile or tail), take both from one model or state clearly which question each model answers.

## Which fitting route

| Situation | Call | Not for |
|---|---|---|
| Let the data choose curve smoothness (default) | `fit_reml` | |
| Smoothing is fixed, or no smooth terms | `fit` | `re()`, `FactorSmooth` (refused) |
| Choose smoothing by held-out groups | `fit_ncv(X, y, offset=, groups=)` | anything outside Poisson/log or Gaussian/identity; `re()`; `discrete=True` |
| Large table with a `SlowFitWarning` | `SuperGLM(..., discrete=True)` (256 covariate bins) | |

When rows repeat per customer, prefer `sg.re("Customer")` with `fit_reml`; fall back to `fit_ncv(groups=...)` where a customer random effect is not suitable.

```python
import numpy as np
import superglm as sg

age, gas = sg.s("DrivAge", k=10), sg.cat("VehGas")
counts = sg.SuperGLM(family="poisson", terms=[age, gas]).fit_reml(df, y, offset=np.log(exposure))
rates = sg.SuperGLM(family="poisson", terms=[age, gas]).fit_reml(
    df, y / exposure, sample_weight=exposure
)
twice = sg.SuperGLM(family="poisson", terms=[age, gas]).fit_reml(
    df, y, sample_weight=exposure, offset=np.log(exposure)
)
binned = sg.SuperGLM(family="poisson", terms=[age, gas], discrete=True).fit_reml(
    df, y, offset=np.log(exposure)
)
grouped = sg.SuperGLM(family="poisson", terms=[age, gas]).fit_ncv(
    df, y, offset=np.log(exposure), groups=df["Customer"]
)
[
    round(float(np.abs(m.predict(test) / counts.predict(test) - 1).max()), 4)
    for m in (rates, twice, binned, grouped)
]
```

```python
more_spread = sg.SuperGLM(family=sg.NegativeBinomial("auto"), terms=[age, gas]).fit_reml(
    df, y, offset=np.log(exposure)
)
a, b = (
    counts.metrics(df, y, offset=np.log(exposure)),
    more_spread.metrics(df, y, offset=np.log(exposure)),
)
(
    round(a.pearson_chi2 / (a.n_obs - a.effective_df), 2),
    round(a.aic - b.aic, 1),
    round(more_spread.theta_, 2),
)
```

- The passed-in `sg.NegativeBinomial("auto")` object (and `model.family`) keeps `"auto"`; read the fitted overdispersion from `model.theta_` (or `model.distribution_.theta`). `aic` and `aicc` use `aic_df`, counting smoothing selection and estimated dispersion, size or power automatically (do not add `+ 2` by hand).

## Distributional models (`SuperLSS`)

```python
age = sg.s("DrivAge", k=8)
one_spread = sg.SuperLSS(sg.LogNormalLS(), mean=[age]).fit_reml(claims, amount)
by_fuel = sg.SuperLSS(sg.LogNormalLS(), mean=[age], scale=[sg.cat("VehGas")]).fit_reml(
    claims, amount
)
score = by_fuel.compare(one_spread, claims_test, amount_test, which="log").overall
above = 1 - by_fuel.predict_cdf(claims_test, np.full(len(claims_test), 10_000.0))
print(
    by_fuel.result_.converged,
    round(-score["mean_diff"] / score["se"], 1),
    round(above.mean(), 4),
    round((amount_test > 10_000).mean(), 4),
)
by_fuel.predict_quantile(claims_test.head(2), 0.99).round(0)
```

- Pass one keyword per modelled parameter, each mapped to a list of terms; any parameter left out is estimated as one constant for the whole book. Terms are `sg.s()`, `sg.cat()`, `sg.re()`, a bare column name for a straight line, and `sg.offset(col)`. Use a family helper (`F = sg.GaussianLS(); sg.SuperLSS(F, location=F.location(sg.s("DrivAge"), link="log"))`) only when setting `link=` or `intercept=False`.
- `lss.predict(X)` returns the mean (`sg.LogNormalLS()` defaults to `parametrisation="mean"`, so no manual log-transform back-conversion is needed). Other predictions: `lss.predict_parameters(X)`, `lss.predict_quantile(X, p)`, `lss.predict_cdf(X, y)`, `lss.predict_mean_excess(X, threshold)`, and `lss.scores(X, y)` with `log` and `crps` columns (lower is better for both).
- Convergence lives under `lss.result_` (`lss.result_.converged`, `lss.result_.coefficient_converged`, `lss.result_.smoothing_converged`) and in `lss.diagnose()`. `lss.summary()` prints an 80-column report by parameter (each term's test plus factor and ordered levels, interaction cells, slopes and knots; random effects, curves by level and surfaces show their test line only) while returning a `DataFrame` underneath (`lss.summary().copy()` shows its columns, including `note`).
- A saved and reloaded `SuperLSS` carries no training rows: pass `X_train=` to `lss.term_inference(..., X_train=claims)`, `lss.summary(X_train=claims)`, `lss.plot(..., X_train=claims)` and `lss.term_test(..., X_train=claims)`. Check each parameter's curve sizes without refitting via `lss.curve_check()`.
- Families: `GammaLS`, `LogNormalLS` and `GeneralizedGammaLSS` (adding a third parameter, `shape`) for positive amounts; `PoissonLS` (mainly used via `ZIP` or `Hurdle`) and `NegativeBinomialLS` for counts (supports `predict_cdf`, `predict_quantile`, `calibration`, `actual_expected(..., above=)`, `posterior_bounds` and `portfolio`; CRPS refuses non-integer outcomes); `TweedieLSS` for pure premium; `ZIP`, `ZINB`, `ZIT` and `Hurdle` for extra zeros, and `MultinomialLSS` for three or more unordered classes (below).
- Declare offsets on each parameter rather than in `fit_reml`. Naming a column reuses it automatically at prediction. Each parameter opts in to `missing=` separately (every term on a blank column must opt in; later parameters need at least ten non-boundary blank rows). For counts in `NegativeBinomialLS`, put log exposure on both `mean` and `theta`; set that column to `0.0` at prediction for annual rates:

```python
timed, timed_test = (
    df.assign(LogExposure=np.log(exposure)),
    test.assign(LogExposure=np.log(exposure_test)),
)
spread = sg.SuperLSS(
    sg.NegativeBinomialLS(),
    mean=[sg.s("DrivAge", k=8), sg.offset("LogExposure")],
    theta=[sg.cat("VehGas"), sg.offset("LogExposure")],
).fit_reml(timed, y)
(
    round(y_test.sum() / spread.predict(timed_test).sum(), 2),
    spread.predict(timed_test.head(2).assign(LogExposure=0.0)).round(3),
)
```

- Compare candidate distributions on held-out rows with `sg.score_ladder({"gamma": G, "log-normal": L}, X, y)`, not AIC.
- On heavy-tailed or overdispersed data (variance past 1.5× the law), `SuperLSS` warns in `predict_link(se_fit=True)`, `term_contributions(se_fit=True)`, single-parameter `mean_interval` and `posterior_bounds`, and notes it in `lss.summary()`. Unsettled risks (unobserved pairs, all-0/all-1 levels, aliased rows, unseen or thin `sz` curves) return blank errors and interval ends with one warning; unseen `re()` or `FactorSmooth(basis="fs")` levels include between-level spread in `SuperLSS` uncertainty and draws.

## Three or more classes (`MultinomialLSS`)

Use `sg.MultinomialLSS(classes, reference=)` in `sg.SuperLSS` when each row falls into one of three or more unordered named classes (cover, channel, claim type) and probabilities across classes must sum to 1 (two classes stay `family="binomial"`). Always pass `classes` explicitly; declare shared terms with `M.all_odds(*terms)`, or pass separate terms and log-odds offsets per class using one keyword per class in `sg.SuperLSS`, such as `Plus=[...]` and `Top=[...]` (`M.class_parameters` lists the parameter names). It accepts 1D labels or a count table with one column per class; for scikit-learn pipelines or `cross_val_score`, use `sg.SuperGLMClassifier` (identical terms per class, automatic largest-weight reference, stratified integer `cv`; binary-only options such as `penalty`, `offset` and `threshold` are refused on three or more classes).

```python
covers = ("Basic", "Plus", "Top")
cover, cover_test = (
    np.where(d["VehAge"] < 3, "Top", np.where(d["VehAge"] < 10, "Plus", "Basic"))
    for d in (df, test)
)
M = sg.MultinomialLSS(covers, reference="Basic")
multi = sg.SuperLSS(M, *M.all_odds(sg.s("DrivAge", k=8), sg.cat("VehGas"))).fit_reml(df, cover)
probs = multi.predict(test)
curve = multi.mean_curve({"VehGas": "Regular"}, "DrivAge")["Top"]
scores = multi.scores(test, cover_test, which=("log", "brier")).mean()
cal = multi.calibration(test, cover_test)["Top"]
(
    multi.result_.converged,
    round(float(probs.sum(axis=1).min()), 6),
    round(float(scores["log"]), 4),
    round(float(scores["brier"]), 4),
    cal.outside,
    curve.iloc[[0, -1]].round(3),
)
```

- **Probabilities and odds:** `lss.predict(X)` returns class probabilities in `classes` order summing to 1; `lss.predict_parameters(X)` returns odds against the reference and `lss.predict_link(X, se_fit=True)` returns log odds and their standard errors. Factors multiply the odds, not the probabilities — read probability effects from `lss.mean_curve(reference, "DrivAge")` (available for every `SuperLSS` family; returns `(class, figure)` columns with 95% intervals inside `(0, 1)`) or `lss.mean_interval(X)`. `lss.rating_table_payload(X)` exports per-class odds tables with the conversion rule in `notes`, not probability tables.
- **Reference class:** without curves or random effects, changing `reference=` leaves probabilities unchanged. With smoothing, each class's log odds against the reference are smoothed, so the reference moves fitted probabilities (typically by a fraction of a standard error, though more near a step or with a thin reference). Pick a common reference present in every factor level (a level lacking the reference leaves every other class's odds unidentifiable and slows smoothing).
- **Checks and blank errors:** evaluate on held-out rows with `lss.scores(X, y, which=("log", "brier"))` (Brier runs from 0 to 2; default CRPS is refused), `lss.calibration(X, y)` (one `mean_reliability` diagram per class), `lss.compare(other, X, y)` on log score (top-level `sg.compare` needs `which="log"`), and `lss.posterior_predictive(X, n)` for simulated labels. Scalar-only tools (quantiles, CDF, CRPS, residuals, actual/expected, risk curves and the browser editor) are refused. A blank (`np.nan`) standard error or interval means that class never occurred — or was the only class present — in that training level, crossed cell or numeric range; other classes present together there keep their intervals, and draws hold absent classes at their fitted odds.
- **When separate models are enough:** use separate `family="binomial"` yes/no models when classes are not mutually exclusive (e.g. optional add-ons) or only one class against the rest is needed; when modelling claim types with policy exposure for every policy, separate Poisson frequency models per type already give the split (each type's rate divided by the sum of rates) while staying consistent with total frequency.

## Extra zeros (`ZIP`, `ZINB`, `ZIT` and `Hurdle`)

First check whether there are too many zeros at all by comparing the observed zero share against the plain law's predicted zero share (`plain.predict_zero(X)["zero"].mean()`, or `sg.zero_inflation_index` / `above=0`): low exposure alone produces many zeros and needs no zero-inflated or hurdle model. Use `sg.ZIP()`, `sg.ZINB()` or `sg.ZIT()` (zero-inflated `PoissonLS`, `NegativeBinomialLS` and `TweedieLSS`) when some rows can never have a claim while others follow that count or pure-premium law with zeros of its own. Use `sg.Hurdle(base)` (`PoissonLS()`, `NegativeBinomialLS()`, `GammaLS()`, `LogNormalLS()`, `GeneralizedGammaLSS()`, `LogLogisticLSS()`; `Hurdle(TweedieLSS())` is refused) when "whether there is a claim" and "how many or how much" have different drivers.

```python
rng = np.random.default_rng(7)
timed = df.assign(LogExposure=np.log(exposure))
timed_test = test.assign(LogExposure=np.log(exposure_test))


def draw_counts(frame, exp):
    rate = 0.6 * np.exp(0.4 * (frame["VehGas"] == "Diesel") + 0.3 * np.cos(frame["DrivAge"] / 12))
    return np.where(rng.random(len(frame)) < 0.35, 0, rng.poisson(exp * rate / 0.65))


z_y, z_test = draw_counts(df, exposure), draw_counts(test, exposure_test)
z_cost = np.array([rng.gamma(2.0, 500.0, int(k)).sum() for k in z_y])
z_terms = [sg.s("DrivAge", k=8), sg.cat("VehGas")]
z_mean = [*z_terms, sg.offset("LogExposure")]
to_zero = {"offset": "LogExposure", "link": "cloglog"}

plain = sg.SuperLSS(sg.PoissonLS(), mean=z_mean, discrete=True).fit_reml(timed, z_y)
obs_zero, pred_zero = (z_test == 0).mean(), plain.predict_zero(timed_test)["zero"].mean()

inflated = sg.SuperLSS(sg.ZIP(), mean=z_mean, discrete=True).fit_reml(timed, z_y)

tied = sg.SuperLSS(sg.ZIP(tied=True), mean=z_mean, discrete=True).fit_reml(timed, z_y)

H = sg.Hurdle(sg.PoissonLS())
hurdle = sg.SuperLSS(H, mean=z_mean, zero=H.zero(*z_terms, **to_zero), discrete=True).fit_reml(
    timed, z_y
)

G = sg.Hurdle(sg.GammaLS())
money = sg.SuperLSS(G, mean=z_mean, zero=G.zero(*z_terms, **to_zero), discrete=True).fit_reml(
    timed, z_cost
)

gap = inflated.compare(plain, timed_test, z_test, which="log").overall
(
    round(float(obs_zero), 3),
    round(float(pred_zero), 3),
    round(-gap["mean_diff"] / gap["se"], 1),
    inflated.predict_zero(timed_test).mean().round(3).to_dict(),
    tied.predict_parameters(timed_test)[["zero_level", "zero_slope"]].iloc[0].round(2).to_dict(),
    hurdle.result_.converged,
    money.result_.converged,
)
```

- **One predictor (`tied=True`):** pass `tied=True` to `ZIP()`, `ZINB()` or `ZIT()` to drop the separate `extra_zero` predictor and tie the extra-zero log-odds to the mean: `logit(p) = zero_level - zero_slope * log(mean)`, with one scalar level and slope for the whole book (pass `zero_level=[...]` or `zero_slope=[...]` to add terms). Use it when claims are sparse, only one rating table is filed, or better risks are also more often never-claimers (slope above 0 means fewer extra zeros at higher means; twice the mean multiplies the odds of an extra zero by `2**-slope`); leave `tied=False` (the default) when extra zeros have their own drivers. The `mean` in the tie includes the offset (half the cover gives half the mean, and a higher extra-zero chance where the slope is above 0). Compare with the plain base family and with the untied zero-inflated family on held-out rows: without extra zeros it often finishes with a small chance at one end of the mean and no notice.
- **Exposure and zero link:** pass whole counts or whole costs with log exposure as an offset on both `mean` (`sg.offset("LogExposure")`) and `H.zero(..., link="cloglog", offset="LogExposure")` (prior weights are refused; use `weight_semantics="case"` or `"frequency"` for row weights). Logit is the default (positive means more zeros); on `link="cloglog"`, log exposure scales expected claim count properly and positive means fewer zeros (for costs under `parametrisation="base"`, `mean` is the cost given a claim, so put the offset on `zero` alone).
- **What `mean` stands for:** by default `mean` is E[Y] over all rows (`parametrisation="mean"`) for `ZIP`, `ZINB`, `ZIT` and for `Hurdle` on amounts with a mean parameter, so relativities and rating tables read as usual. **Exception:** a hurdle on counts (`Hurdle(PoissonLS())`, `Hurdle(NegativeBinomialLS())`) defaults to `parametrisation="base"` — the count law's own mean before cutting zeros — because every positive count is at least 1, so E[Y] must stay above P(Y > 0) and rare-claim books hit that limit under `"mean"`. `lss.predict(X)` returns E[Y] in both forms; `"base"` matches two separate models (binomial on zero plus the base law above zero) and other packages.
- **Zero probabilities, comparison and boundary notices:** `lss.predict_zero(X)` returns `"zero"` (P(Y = 0)) for any family with mass at zero, plus `"extra"` and `"own"` (summing to `"zero"`) for `ZIP`, `ZINB` and `ZIT`. Judge on held-out rows with `lss.compare(plain, X, y, which="log")`. If the data show no extra zeros (overall or in some rows), the extra-zero share goes to 0, the fit still converges with a notice in `lss.result_.warnings` counting affected rows, and predictions and mean intervals match the base law there (zero-part standard errors mean nothing where every row vanished — fit the base law directly, or simplify `extra_zero`). With `tied=True`, a separate notice warns if `zero_slope` stops at its limit of 32 (step jump; predictions stay usable, slope has no standard error — compare with the base law and the untied family).

## Large claims (`Splice`)

```python
import warnings

warnings.filterwarnings("ignore", category=sg.ExperimentalWarning)
look = sg.threshold_stability(None, amount, thresholds=[5_000, 10_000, 20_000]).table
print(look.round(2).to_string(index=False))
joined = sg.Splice(sg.LogNormalLS(), threshold=10_000, terms=[sg.s("DrivAge", k=8)]).fit_reml(
    claims, amount
)
(
    joined.predict_layer(claims_test.head(2), 50_000, 50_000).round(1),
    joined.predict_quantile(claims_test.head(2), 0.995).round(0),
)
```

- Pick the lowest threshold above which the tail shape stays level within its confidence band, then verify whether moving one step higher changes the quantity you need.
- `predict_survival(X, v)` returns the probability of exceeding `v`; `predict_layer(X, 50_000, 50_000)` returns the expected cost in the layer from 50,000 to 100,000.
- With fewer than a few dozen claims above the threshold, tail estimates are fragile: always report the exceedance count.

## Further reading

- [Choose a fitting path](https://strudeldoodles.github.io/superglm/how-to/choose-a-fitting-path.html)
- [Families and weights](https://strudeldoodles.github.io/superglm/explanation/families-and-weights.html)
- [Fit a distributional model](https://strudeldoodles.github.io/superglm/how-to/fit-a-distributional-model.html)
- [Model three or more classes](https://strudeldoodles.github.io/superglm/how-to/model-more-than-two-classes.html)
- [Fit a model with extra zeros](https://strudeldoodles.github.io/superglm/how-to/fit-a-model-with-extra-zeros.html)
