# Fit a model with extra zeros

Use these families when a count or non-negative response has far more zeros than a standard Poisson, negative binomial or Tweedie model predicts — for example clinic visits, species counts, rainfall totals or zero-claim policies. Start by comparing the observed share of zeros `(y == 0).mean()` against what your current model expects — `model.predict_zero(X)["zero"].mean()` on `SuperLSS`, or `np.exp(-model.predict(X, offset=offset)).mean()` for a Poisson `SuperGLM` (with its offset, if any) — and checking by subgroup as in [Check claim-free policies](check-claim-free-policies.md).

When a gap remains after giving the ordinary model good terms and overdispersion, two kinds of `SuperLSS` family handle extra zeros. `sg.ZIP()`, `sg.ZINB()` and `sg.ZIT()` are the zero-inflated versions of `PoissonLS`, `NegativeBinomialLS` and `TweedieLSS` — each adds an `extra_zero` predictor by default, or lets the extra-zero chance follow the mean when you pass `tied=True`. `sg.Hurdle(base)` is the only one that wraps a base family you pass in, pairing a `zero` predictor with a law for positive outcomes.

## Two readings of extra zeros, and when to choose which

- **Zero inflation (`ZIP()`, `ZINB()`, `ZIT()`)**: some policies can never claim (an extra-zero group with probability `extra_zero`), while the rest follow `PoissonLS`, `NegativeBinomialLS` or `TweedieLSS`, which still produces zeros of its own. A zero therefore has two sources: structural never-claimers and ordinary good luck.
- **Hurdle (`Hurdle(base)`)**: one single probability `zero` decides whether a policy has zero outcome or a positive one; positive outcomes follow `base` (`GammaLS`, `GammaMixtureLSS`, `LogNormalLS`, `GeneralizedGammaLSS`, `GB2LSS`, `LogLogisticLSS`, or a zero-truncated `PoissonLS` / `NegativeBinomialLS`). Every zero comes from one place.

| Situation | Family to fit |
| --- | --- |
| Some policies can never claim; the rest follow a count law with its own zeros | `ZIP()`, `ZINB()` |
| The same for total claim cost per policy | `ZIT()` |
| Better risks claim less often and are also more often never-claimers, or you have few claims or only one rating table to file | `ZIP(tied=True)`, `ZINB(tied=True)`, `ZIT(tied=True)` |
| Whether a claim happens and how much (or how many) follow different drivers | `Hurdle(GammaLS())` (or `GammaMixtureLSS`, `LogNormalLS`, `GeneralizedGammaLSS`, `GB2LSS`, `LogLogisticLSS`), `Hurdle(PoissonLS())`, `Hurdle(NegativeBinomialLS())` |
| Frequency and severity are owned, reviewed and updated separately | `SuperGLM("binomial")` on any claim plus a positive-severity `SuperLSS` (identical to `Hurdle(..., parametrisation="base")`) |
| Zeros only miss in a few bands, or counts are simply overdispersed | Plain `PoissonLS`, `NegativeBinomialLS` or `TweedieLSS` first: see [Check claim-free policies](check-claim-free-policies.md) |

When a plain Poisson, negative binomial or Tweedie already matches the observed zero share and held-out log score, keep the plain family. Extra-zero models fit more predictors and only help when the data genuinely separate the zero mechanism from the base law.

## Spot extra zeros and fit a zero-inflated count model

In this simulated book of 4,000 policies with varying cover lengths, 45% of policies in the west region and 25% elsewhere can never claim, while the rest follow a Poisson count law. First fit a plain `PoissonLS` and compare observed zeros against predicted zeros, then fit `ZIP()` and compare the two models with `compare()`:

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
plain = sg.SuperLSS(sg.PoissonLS(), mean=[*terms, sg.offset("log_cover")], discrete=True).fit_reml(
    people, visits
)

print(
    f"Observed zeros: {(visits == 0).mean():.3f}, "
    f"Poisson predicted: {plain.predict_zero(people)['zero'].mean():.3f}"
)

model = sg.SuperLSS(
    sg.ZIP(), mean=[*terms, sg.offset("log_cover")], extra_zero=[sg.cat("region")], discrete=True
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

`predict_zero()` works on any family with a point mass at zero (`PoissonLS`, `NegativeBinomialLS`, `TweedieLSS`, `ZIP`, `ZINB`, `ZIT` and `Hurdle`) and returns a table with column `zero` for $P(Y = 0)$. For `ZIP`, `ZINB` and `ZIT` it adds two columns that sum to `zero`: `extra` (the structural extra-zero probability — equal to `extra_zero` in `predict_parameters()`, or derived from the mean, level and slope with `tied=True`) and `own` (the base law's own zeros among the remaining rows). Here `0.323 + 0.216 = 0.539`, matching the observed 54.0% zeros, and the log-score gain over plain Poisson is nearly ten standard errors. Notice that `extra_zero` takes no exposure offset: a policy that can never claim stays zero regardless of cover length, while `mean` includes `sg.offset("log_cover")` in its term list.

## What `mean` stands for, and why count hurdles differ

By default (`parametrisation="mean"`), the `mean` predictor of `ZIP`, `ZINB` and `ZIT` and of `Hurdle` on continuous amounts models overall $E[Y]$ across **every** row, zeros included (the marginalised form of Long et al. 2014 and Smith et al. 2014). Relativities, rating tables and actual-versus-expected tables therefore mean the same thing as for any other family.

Most other packages model the base law's own mean instead — for `ZIP`, expected claims given that the policy is not an extra zero; for `Hurdle` on amounts, expected cost given a claim. Request that form with `parametrisation="base"`: `predict()` still returns overall $E[Y]$, derived from both parts, while raw coefficients match packages such as `statsmodels` and `mgcv`. With the same single factor in both parts the two parametrisations are the same model with identical predictions; with curves or different terms they are two distinct models and `compare()` tells you which fits better.

```python
same_form_as_elsewhere = sg.SuperLSS(
    sg.ZIP(parametrisation="base"),
    mean=[*terms, sg.offset("log_cover")],
    extra_zero=[sg.cat("region")],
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

## One predictor or two: tying extra zeros to the mean

`sg.ZIP(tied=True)` fits the same zero-inflated law as `ZIP()` — likewise `ZINB` and `ZIT` — without a separate predictor for the extra zeros. Instead, each row's log-odds of an extra zero follow directly from its mean: `logit(p) = zero_level - zero_slope * log(mean)`. Both `zero_level` and `zero_slope` are single numbers shared across the whole book and estimated alongside the curves and factors, so you only need to declare the base terms (for instance `mean=[...]`).

Choose `tied=True` when:

- **Claims are sparse**, leaving too little data to estimate a second set of rating terms reliably.
- **You file one rating table**, for the mean alone, and want the extra-zero share to follow from it.
- **One risk ranking drives both parts**: lower-risk policies both claim less often and are more often never-claimers (a positive slope).

Choose two predictors (the default) when something moves the never-claimers independently of the mean, or moves the mean without changing the extra-zero share. Compare both on held-out rows with `compare()` to decide.

Refitting the count book above with a single predictor and comparing all three models on 4,000 fresh rows drawn from the same process:

```python
tied = sg.SuperLSS(
    sg.ZIP(tied=True), mean=[*terms, sg.offset("log_cover")], discrete=True
).fit_reml(people, visits)

level, slope = tied.predict_parameters(people)[["zero_level", "zero_slope"]].iloc[0]
print(f"Level {level:.2f}, slope {slope:.2f}")
print(f"Observed mean: {visits.mean():.4f}, predicted: {tied.predict(people).mean():.4f}")
print(tied.predict_zero(people).mean().round(3).to_dict())

held_rng = np.random.default_rng(8)
held_cover = held_rng.uniform(0.3, 1.0, n)
held_people = pd.DataFrame(
    {
        "age": held_rng.uniform(18, 80, n),
        "region": held_rng.choice(["north", "south", "west"], n),
        "log_cover": np.log(held_cover),
    }
)
held_effect = held_people["region"].map({"north": 0.0, "south": 0.35, "west": -0.2})
held_rate = 1.2 * np.exp(0.3 * np.cos(held_people["age"] / 12) + held_effect)
held_never = held_rng.random(n) < np.where(held_people["region"] == "west", 0.45, 0.25)
held_visits = np.where(held_never, 0, held_rng.poisson(held_cover * held_rate / 0.68))

for name, other in (("Poisson", plain), ("two predictors", extra)):
    diff = tied.compare(other, held_people, held_visits).overall
    print(
        f"Held-out log-score gain over {name}: {-diff['mean_diff'] * diff['n']:.1f} "
        f"(SE {diff['se'] * diff['n']:.1f})"
    )
```

```text
Level -0.84, slope 0.51
Observed mean: 0.8675, predicted: 0.8679
{'zero': 0.54, 'extra': 0.334, 'own': 0.206}
Held-out log-score gain over Poisson: 126.6 (SE 19.8)
Held-out log-score gain over two predictors: -10.1 (SE 4.7)
```

`summary()` prints both numbers with their standard errors (`0.06` and `0.14` here):

- **Level (`zero_level`)** is the log-odds of an extra zero in a row whose mean is `1`. Here `-0.84` gives a `1 / (1 + exp(0.84)) = 0.30` chance of an extra zero at mean `1`.
- **Slope (`zero_slope`)** is the fall in those log-odds when `log(mean)` rises by `1`. Here `0.51` means twice the mean multiplies the odds of an extra zero by $2^{-0.51} = 0.70$. A slope above `0` gives higher-mean rows fewer extra zeros; a slope below `0` gives them more.

Across means of `0.25`, `0.5`, `1` and `2`, the fitted extra-zero chance here moves from `0.47` to `0.38`, `0.30` and `0.23`.

On the held-out rows, two predictors are the right model (`ZIP()` beats the tied fit by `10.1` log-score points, SE `4.7`). The never-claimers were generated by region alone (`0.45` in the west, `0.25` in the north and south), whereas `south` has the highest mean; one slope on the mean cannot keep `south` equal to `north`, so the tied fit predicts extra-zero shares of `0.33`, `0.29` and `0.38` instead of `0.25`, `0.27` and `0.45`.

**Offsets and exposure.** The mean in the tie is the row's own expected outcome, with its offset included. Half a year of cover therefore halves the mean and, where the slope is above `0`, raises the predicted chance of an extra zero (for the first policy in this book, from `0.25` over a full year to `0.32` over half a year). To let the data decide whether cover length affects extra zeros, add `log_cover` to `zero_level` alongside the mean — `zero_level=["log_cover"]`; when its coefficient equals `zero_slope`, cover drops out of the extra-zero chance.

**Base-mean parametrisation.** Pass `sg.ZIP(tied=True, parametrisation="base")` to model and tie the base law's own mean rather than overall $E[Y]$, matching Liu and Chan (2010, doi:10.18637/jss.v035.i11) and, with level fixed at zero, Lambert (1992, doi:10.2307/1269547) and So (2024, arXiv:2307.07771) (we did not find the default overall-mean tie in the literature we searched). Level and slope take different values in the two forms (`-0.73` and `0.37` on this book), while `predict()` returns overall $E[Y]$ in both.

## Total cost per policy with mostly zeros

For a cost-per-policy book where about 94% of policies have zero cost, `Hurdle(GammaLS())` pairs the probability of no claim with a Gamma severity distribution for positive claims. Put the `"log_cover"` offset on both parts: `sg.offset("log_cover")` in `mean` (overall expected cost for the row's cover scales with cover), and `offset="log_cover"` on `family.zero(..., link="cloglog")` (where $-\log P(Y = 0)$ is the Poisson claim rate, which scales proportionally with cover). Under `parametrisation="base"`, `mean` is the expected cost of a policy *given a claim*, which does not grow with cover, so the offset then belongs on `zero` alone.

```python
policies = people.copy()
claims = rng.poisson(cover * 0.08 * np.exp(effect))
cost = np.array([rng.gamma(2.0, 600.0, k).sum() for k in claims])

family = sg.Hurdle(sg.GammaLS())
model = sg.SuperLSS(
    family,
    mean=[*terms, sg.offset("log_cover")],
    zero=family.zero(*terms, offset="log_cover", link="cloglog"),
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

Fitting `Hurdle(PoissonLS())` to the count book uses `parametrisation="base"` by default and puts the `"log_cover"` offset on both parts: `offset="log_cover"` on `hurdle_family.zero(..., link="cloglog")` so the claim-free probability scales with cover, and `sg.offset("log_cover")` in `mean` so longer covers also allow more multi-claim policies.

```python
hurdle_family = sg.Hurdle(sg.PoissonLS())
model = sg.SuperLSS(
    hurdle_family,
    mean=[*terms, sg.offset("log_cover")],
    zero=hurdle_family.zero(*terms, offset="log_cover", link="cloglog"),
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

If you fit `ZIP()` to data that do not actually have extra zeros, the extra-zero probability is driven to zero, the fit still converges, predictions and mean intervals match the base law, and one notice in `model.result_.warnings` tells you so:

```python
plain_counts = rng.poisson(cover * rate)
no_extra = sg.SuperLSS(sg.ZIP(), mean=[*terms, sg.offset("log_cover")], discrete=True).fit_reml(
    people, plain_counts
)

print("Converged:", no_extra.result_.converged)
print(f"Max predicted extra_zero: {no_extra.predict_zero(people)['extra'].max():.0e}")
print(no_extra.result_.warnings[0])
```

```text
Converged: True
Max predicted extra_zero: 1e-08
SuperLSS ZIP fit: the data show no extra zeros in any row: PoissonLS() already produces at least as many zeros, so extra_zero went to zero and predictions match PoissonLS() alone. Standard errors for extra_zero are unreliable there. Fit PoissonLS() directly, or remove terms from extra_zero.
```

Nothing is broken when you see that notice — fit the base family directly (or remove terms from `extra_zero`). The same notice appears when only certain levels have no extra zeros, or in a hurdle when a level has no zero outcomes at all, counting the affected rows.

With `tied=True`, the same notice appears when the extra-zero chance vanishes across every row (or across most rows while a few at one end of the mean keep a positive chance). A separate notice warns when `zero_slope` stops at its limit of 32 (the data ask for an extra-zero chance that jumps sharply at one mean): predictions remain usable, the slope has no standard error, and you should compare with the plain base family and with the untied zero-inflated family (such as `ZIP()`). More often, a book without extra zeros finishes with no notice at all, leaving a small extra-zero chance at the lowest or highest means and wide standard errors for `zero_level` and `zero_slope`. Always run `compare()` against the plain base family before keeping a tied fit. On such books, default-form predictions still stay close to the base family — across 80 simulated books the typical row differs by 0.1% to 0.5% (4.8% in the worst book) and a single row by up to 20%, against the base family's own typical error of 3% to 7% — whereas under `parametrisation="base"` the rows with the lowest means can be predicted near zero. On a small book, `parametrisation="base"` can also have two good answers and stop at the first one reached; also fit the default form (or start from more data) and compare log-likelihoods or held-out scores.

In simulation-based intervals and predictive draws (`posterior_predictive`, `posterior_bounds`, and `mean_interval` in the base form), a zero-part probability sitting right at 0 or 1 with no reliable standard error is held fixed at its fitted value, so the interval reflects uncertainty in the remaining parameters instead of swinging across the whole probability range (`posterior_predictive` emits a warning counting those rows). Anywhere inside the range, the zero probability is always drawn — even when its standard error is wide — so its uncertainty stays in the interval.
In a base-parametrised count hurdle, the fit
[names any level whose positive counts are all 1](fit-a-distributional-model.md#separated-cells);
in draws, either that level's effect has zero variance in `fit_reml()` or the base `mean` is held
fixed at its fitted value with a warning, so predicted positive counts remain 1 and the interval
reflects uncertainty in the zero probability.

## Weights and exposure

Use `weight_semantics="case"` or `"frequency"` when rows carry observation weights or integer replication counts. Non-unit prior weights (`weight_semantics="prior"`) are refused because an average of zero-inflated or hurdle outcomes does not follow a distribution of the same family. Instead of fitting claims per year weighted by exposure, pass whole counts or whole costs and supply log cover as an offset (`sg.offset("log_cover")`, or `offset="log_cover"` on a family helper) on the appropriate predictors.
