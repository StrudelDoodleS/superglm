# Fit a model with extra zeros

You have fitted a frequency model and see far more zero-claim policies than it predicts, or you are modelling total claim cost per policy where roughly 95% of policies have zero cost. Start by comparing the observed share of zeros `(y == 0).mean()` against what your current model expects, `model.predict_zero(X)["zero"].mean()`, and checking by rating band with [Check claim-free policies](check-claim-free-policies.md).

When a gap remains after giving the ordinary model good terms and overdispersion, two `SuperLSS` wrapper families add a predictor for the zeros: `sg.ZeroInflated(base)` and `sg.Hurdle(base)`. NEON: a third, `sg.TiedZeroInflated(base)`, has no predictor for the zeros: the chance of an extra zero is a function of the mean.

## Two readings of extra zeros, and when to choose which

- **Zero inflation (`ZeroInflated(base)`)**: some policies can never claim (an extra-zero group with probability `extra_zero`), while the rest follow `base` (`PoissonLS`, `NegativeBinomialLS` or `TweedieLSS`), which still produces zeros of its own. A zero therefore has two sources: structural never-claimers and ordinary good luck.
- **Hurdle (`Hurdle(base)`)**: one single probability `zero` decides whether a policy has zero outcome or a positive one; positive outcomes follow `base` (`GammaLS`, `LogNormalLS`, `GeneralizedGammaLSS`, `LogLogisticLSS`, or a zero-truncated `PoissonLS` / `NegativeBinomialLS`). Every zero comes from one place.

| Situation | Family to fit |
| --- | --- |
| Some policies can never claim; the rest follow a count law with its own zeros | `ZeroInflated(PoissonLS())`, `ZeroInflated(NegativeBinomialLS())` |
| The same for total claim cost per policy | `ZeroInflated(TweedieLSS())` |
| NEON: better risks claim less often and are also more often never-claimers; few claims, or one rating table to file | `TiedZeroInflated(PoissonLS())`, `TiedZeroInflated(NegativeBinomialLS())`, `TiedZeroInflated(TweedieLSS())` |
| Whether a claim happens and how much (or how many) follow different drivers | `Hurdle(GammaLS())` (or `LogNormalLS`, `GeneralizedGammaLSS`, `LogLogisticLSS`), `Hurdle(PoissonLS())`, `Hurdle(NegativeBinomialLS())` |
| Frequency and severity are owned, reviewed and updated separately | `SuperGLM("binomial")` on any claim plus a positive-severity `SuperLSS` (identical to `Hurdle(..., parametrisation="base")`) |
| Zeros only miss in a few bands, or counts are simply overdispersed | Plain `PoissonLS`, `NegativeBinomialLS` or `TweedieLSS` first: see [Check claim-free policies](check-claim-free-policies.md) |

When a plain Poisson, negative binomial or Tweedie already matches the observed zero share and held-out log score, keep the plain family. Extra-zero models fit more predictors and only help when the data genuinely separate the zero mechanism from the base law.

## Spot extra zeros and fit a zero-inflated count model

In this simulated book of 4,000 policies with varying cover lengths, 45% of policies in the west region and 25% elsewhere can never claim, while the rest follow a Poisson count law. First fit a plain `PoissonLS` and compare observed zeros against predicted zeros, then fit `ZeroInflated(PoissonLS())` and compare the two models with `compare()`:

```python
import numpy as np
import pandas as pd

import superglm as sg

rng = np.random.default_rng(7)
n = 4_000
cover = rng.uniform(0.3, 1.0, n)
people = pd.DataFrame(
    {
        "age": rng.uniform(18, 80, n),
        "region": rng.choice(["north", "south", "west"], n),
        "log_cover": np.log(cover),
    }
)
effect = people["region"].map({"north": 0.0, "south": 0.35, "west": -0.2})
rate = 1.2 * np.exp(0.3 * np.cos(people["age"] / 12) + effect)
never = rng.random(n) < np.where(people["region"] == "west", 0.45, 0.25)
visits = np.where(never, 0, rng.poisson(cover * rate / 0.68))

terms = (sg.s("age"), sg.cat("region"))
plain_law = sg.PoissonLS()
plain = sg.SuperLSS(
    plain_law, plain_law.mean(*terms, offset="log_cover"), discrete=True
).fit_reml(people, visits)

print(
    f"Observed zeros: {(visits == 0).mean():.3f}, "
    f"Poisson predicted: {plain.predict_zero(people)['zero'].mean():.3f}"
)

family = sg.ZeroInflated(sg.PoissonLS())
model = sg.SuperLSS(
    family,
    family.mean(*terms, offset="log_cover"),
    family.extra_zero(sg.cat("region")),
    discrete=True,
).fit_reml(people, visits)
extra = model

print(f"Observed mean: {visits.mean():.4f}, predicted: {model.predict(people).mean():.4f}")
print(model.predict_zero(people).mean().round(3).to_dict())
diff = model.compare(plain, people, visits).overall
print(
    f"Log-score gain over Poisson: {-diff['mean_diff'] * diff['n']:.1f} "
    f"(SE {diff['se'] * diff['n']:.1f})"
)
```

```text
Observed zeros: 0.540, Poisson predicted: 0.458
Observed mean: 0.8675, predicted: 0.8668
{'zero': 0.539, 'extra': 0.323, 'own': 0.216}
Log-score gain over Poisson: 190.9 (SE 19.9)
```

`predict_zero()` works on any family with a point mass at zero (`PoissonLS`, `NegativeBinomialLS`, `TweedieLSS`, `ZeroInflated`, `TiedZeroInflated` and `Hurdle`) and returns a table with column `zero` for $P(Y = 0)$. For `ZeroInflated` and `TiedZeroInflated` it adds two columns that sum to `zero`: `extra` (the structural extra-zero probability, equal to `extra_zero` in `predict_parameters()`) and `own` (the base law's own zeros among the remaining rows). Here `0.323 + 0.216 = 0.539`, matching the observed 54.0% zeros, and the log-score gain over plain Poisson is nearly ten standard errors. Notice that `extra_zero` takes no exposure offset: a policy that can never claim stays zero regardless of cover length, while `mean` takes `offset="log_cover"`.

## What `mean` stands for, and why count hurdles differ

By default (`parametrisation="mean"`), the `mean` predictor of `ZeroInflated`, of `TiedZeroInflated` and of `Hurdle` on continuous amounts models overall $E[Y]$ across **every** row, zeros included (the marginalised form of Long et al. 2014 and Smith et al. 2014). Relativities, rating tables and actual-versus-expected tables therefore mean the same thing as for any other family.

Most other packages model the base law's own mean instead — for `ZeroInflated`, expected claims given that the policy is not an extra zero; for `Hurdle` on amounts, expected cost given a claim. Request that form with `parametrisation="base"`: `predict()` still returns overall $E[Y]$, derived from both parts, while raw coefficients match packages such as `statsmodels` and `mgcv`. With the same single factor in both parts the two parametrisations are the same model with identical predictions; with curves or different terms they are two distinct models and `compare()` tells you which fits better.

```python
usual = sg.ZeroInflated(sg.PoissonLS(), parametrisation="base")
same_form_as_elsewhere = sg.SuperLSS(
    usual,
    usual.mean(*terms, offset="log_cover"),
    usual.extra_zero(sg.cat("region")),
    discrete=True,
).fit_reml(people, visits)

print(
    f"Overall-mean prediction: {model.predict(people).mean():.4f}, "
    f"base-form prediction: {same_form_as_elsewhere.predict(people).mean():.4f}"
)
```

```text
Overall-mean prediction: 0.8668, base-form prediction: 0.8668
```

**Why a hurdle on counts defaults to `parametrisation="base"`.** Every positive count is at least 1, so overall $E[Y]$ must strictly exceed $P(Y > 0)$ on every row. Where most positive counts are 1 (typical insurance claim counts), $E[Y]$ sits right against $P(Y > 0)$, and modelling both with separate linear predictors hits that boundary and fails to converge. `Hurdle(PoissonLS())` and `Hurdle(NegativeBinomialLS())` therefore default to `parametrisation="base"` (the untruncated count law's mean), which has no such boundary and decouples cleanly into a binary model and a zero-truncated count model. Pass `parametrisation="mean"` on a count hurdle only when positive counts are mostly well above 1; rows predicted beyond the bound return `NaN` with a warning. Bases without a `mean` parameter (`LogLogisticLSS()`, or any base with `parametrisation="location"`) only support `parametrisation="base"`.

## NEON: one predictor: the chance of an extra zero follows the mean

NEON: `sg.TiedZeroInflated(base)`: the law of `ZeroInflated(base)`, same three bases, no predictor for the extra zeros. For each row, log-odds of an extra zero = `zero_level - zero_slope * log(mean)`. Level and slope: one number each for the book, estimated with the curves; no line needed for them.

NEON: when it is the better choice:

- NEON: few claims: a second set of terms has little to learn from.
- NEON: one rating table to file: the mean's. The chance of an extra zero falls out of it.
- NEON: better risks claim less often and are also more often never-claimers: one ranking of the risks (slope above 0).

NEON: when two predictors (`ZeroInflated`) are: something moves the extra zeros and not the mean, or the mean and not the extra zeros. `compare()` on held-out rows decides. The count book from above, refitted:

```python
tied_law = sg.TiedZeroInflated(sg.PoissonLS())
tied = sg.SuperLSS(
    tied_law, tied_law.mean(*terms, offset="log_cover"), discrete=True
).fit_reml(people, visits)

level, slope = tied.predict_parameters(people)[["zero_level", "zero_slope"]].iloc[0]
print(f"Level {level:.2f}, slope {slope:.2f}")
print(f"Observed mean: {visits.mean():.4f}, predicted: {tied.predict(people).mean():.4f}")
print(tied.predict_zero(people).mean().round(3).to_dict())
for name, other in (("Poisson", plain), ("two predictors", extra)):
    diff = tied.compare(other, people, visits).overall
    print(
        f"Log-score gain over {name}: {-diff['mean_diff'] * diff['n']:.1f} "
        f"(SE {diff['se'] * diff['n']:.1f})"
    )
```

```text
Level -0.84, slope 0.51
Observed mean: 0.8675, predicted: 0.8679
{'zero': 0.54, 'extra': 0.334, 'own': 0.206}
Log-score gain over Poisson: 182.9 (SE 19.4)
Log-score gain over two predictors: -8.0 (SE 4.8)
```

NEON: how to read the two numbers (`summary()` prints them with standard errors: 0.06 and 0.14 here):

- NEON: level: log-odds of an extra zero in a row whose mean is 1. Here -0.84: a chance of 1 / (1 + exp(0.84)) = 0.30.
- NEON: slope: fall in the log-odds when log(mean) rises by 1. Here 0.51: twice the mean multiplies the odds of an extra zero by 2^-0.51 = 0.70. Above 0: higher mean, fewer extra zeros. Below 0: more.
- NEON: so here a mean of 0.25, 0.5, 1 and 2 has a chance of 0.47, 0.38, 0.30 and 0.23.

NEON: why two predictors win here: in this book the never-claimers follow the region alone (west 0.45, the others 0.25), not the mean. South has the highest mean and as many never-claimers as north; one slope cannot say that (tied: north 0.33, south 0.29, west 0.38).

NEON: the mean in the tie is the row's own, its offset included: half the cover, half the mean, so with a slope above 0 a higher chance of an extra zero (first policy of the book: 0.25 with a full year, 0.32 with half a year). To let the book decide whether cover matters, give the level a term for it: `sg.bind_predictor(tied_law, "zero_level", sg.term("log_cover", sg.Numeric()))` beside the mean; where its coefficient equals the slope, cover does not matter.

NEON: `sg.TiedZeroInflated(base, parametrisation="base")`: predictor and tie are both the base law's own mean, not the overall one; the form of Lambert (1992, doi:10.2307/1269547), Liu and Chan (2010, doi:10.18637/jss.v035.i11) and So (2024, arXiv:2307.07771). Level and slope are other numbers there (-0.73 and 0.37 here). `predict()` is overall $E[Y]$ in both.

## Total cost per policy with mostly zeros

For a cost-per-policy book where about 94% of policies have zero cost, `Hurdle(GammaLS())` pairs the probability of no claim with a Gamma severity distribution for positive claims. Put `offset="log_cover"` on both parts: on `zero(..., link="cloglog")`, $-\log P(Y = 0)$ is the Poisson claim rate, which scales proportionally with cover; and on `mean` (overall expected cost for the row's cover), expected cost scales with cover too. Under `parametrisation="base"`, `mean` is the expected cost of a policy *given a claim*, which does not grow with cover, so the offset then belongs on `zero` alone.

```python
policies = people.copy()
claims = rng.poisson(cover * 0.08 * np.exp(effect))
cost = np.array([rng.gamma(2.0, 600.0, k).sum() for k in claims])

law = sg.Hurdle(sg.GammaLS())
model = sg.SuperLSS(
    law,
    law.mean(*terms, offset="log_cover"),
    law.scale(),
    law.zero(*terms, offset="log_cover", link="cloglog"),
    discrete=True,
).fit_reml(policies, cost)

print(
    f"Observed zeros: {(cost == 0).mean():.3f}, "
    f"predicted: {model.predict_zero(policies)['zero'].mean():.3f}"
)
print(f"Observed mean cost: {cost.mean():.1f}, predicted: {model.predict(policies).mean():.1f}")
```

```text
Observed zeros: 0.939, predicted: 0.939
Observed mean cost: 78.2, predicted: 77.8
```

## A hurdle on counts, and reading the zero link

Fitting `Hurdle(PoissonLS())` to the count book uses `parametrisation="base"` by default and takes `offset="log_cover"` in both parts: on `zero(..., link="cloglog")` so the claim-free probability scales with cover, and on `mean` so longer covers also allow more multi-claim policies.

```python
hurdle_law = sg.Hurdle(sg.PoissonLS())
model = sg.SuperLSS(
    hurdle_law,
    hurdle_law.mean(*terms, offset="log_cover"),
    hurdle_law.zero(*terms, offset="log_cover", link="cloglog"),
    discrete=True,
).fit_reml(people, visits)

print(f"Observed mean: {visits.mean():.4f}, predicted: {model.predict(people).mean():.4f}")
print(
    f"Observed zeros: {(visits == 0).mean():.3f}, "
    f"predicted: {model.predict_zero(people)['zero'].mean():.3f}"
)
vs_zi = model.compare(extra, people, visits).overall
print(
    f"Log-score difference (hurdle - ZI): {vs_zi['mean_diff'] * vs_zi['n']:.1f} "
    f"(SE {vs_zi['se'] * vs_zi['n']:.1f})"
)
```

```text
Observed mean: 0.8675, predicted: 0.8711
Observed zeros: 0.540, predicted: 0.543
Log-score difference (hurdle - ZI): 4.2 (SE 5.0)
```

Check the direction of the link on the zero predictor before reading its coefficients:

- **Default `logit` link**: an effect multiplies the odds of a zero (or of an extra zero). A **positive** effect means **more** zeros. Do not put log cover as an offset on a logit of $P(Y = 0)$: it moves in the wrong direction — an 8% annual claim probability becomes 15% over half a year instead of 4.1%.
- **`link="cloglog"` on `family.zero(...)`** (`sg.ZeroCloglogLink`, $\eta = \log(-\log P(Y = 0))$): $-\log P(Y = 0)$ is the expected claim count under a Poisson process, so log cover enters additively as `offset=` and an effect multiplies that rate. A **positive** effect means **fewer** zeros.

If a factor level has no positive outcomes at all, the usual separation warning names it (for the zero predictor and for the base predictors left without information), and `predict()` is near zero there.

## When the data need no extra zeros

If you fit `ZeroInflated` to data that do not actually have extra zeros, the extra-zero probability is driven to zero, the fit still converges, predictions and mean intervals match the base law, and one notice in `model.result_.warnings` tells you so:

```python
plain_counts = rng.poisson(cover * rate)
zi_check = sg.ZeroInflated(sg.PoissonLS())
no_extra = sg.SuperLSS(
    zi_check,
    zi_check.mean(*terms, offset="log_cover"),
    zi_check.extra_zero(),
    discrete=True,
).fit_reml(people, plain_counts)

print("Converged:", no_extra.result_.converged)
print(f"Max predicted extra_zero: {no_extra.predict_zero(people)['extra'].max():.0e}")
print(no_extra.result_.warnings[0])
```

```text
Converged: True
Max predicted extra_zero: 1e-08
SuperLSS ZeroInflated fit: the data show no extra zeros in any row: PoissonLS() already produces at least as many zeros, so extra_zero went to zero and predictions match PoissonLS() alone. Standard errors for extra_zero are unreliable there. Fit PoissonLS() directly, or remove terms from extra_zero.
```

Nothing is broken when you see that notice — fit the base family directly (or remove terms from `extra_zero`). The same notice appears when only certain levels have no extra zeros, or in a hurdle when a level has no zero outcomes at all, counting the affected rows.

NEON: `TiedZeroInflated` on such a book: the same notice where the chance goes to zero in every row. More often the fit ends with a small chance at the lowest or the highest means, wide standard errors for level and slope, and no notice: `compare()` it with the base family before you use it. In the default form predictions stay close to the base family's: over 80 made books the typical row differs by 0.1% to 0.5% (5% in the worst book), a single row by up to 20%, and the base family's own typical error is 3% to 7%. In the `"base"` form the rows with the lowest means can be predicted near zero.

In simulation-based intervals and predictive draws (`posterior_predictive`, `posterior_bounds`, and `mean_interval` in the base form), a zero-part probability sitting right at 0 or 1 with no reliable standard error is held fixed at its fitted value, so the interval reflects uncertainty in the remaining parameters instead of swinging across the whole probability range (`posterior_predictive` emits a warning counting those rows). Anywhere inside the range, the zero probability is always drawn — even when its standard error is wide — so its uncertainty stays in the interval. In a base-form count hurdle, a level whose positive counts are all 1 has its base `mean` held at its fitted value in the same way, with a warning, so its interval comes from the probability of a zero alone.

## Weights and exposure

Use `weight_semantics="case"` or `"frequency"` when rows carry observation weights or integer replication counts. Non-unit prior weights (`weight_semantics="prior"`) are refused because an average of zero-inflated or hurdle outcomes does not follow a distribution of the same family. Instead of fitting claims per year weighted by exposure, pass whole counts or whole costs and supply log cover as an `offset=` on the appropriate predictors.
