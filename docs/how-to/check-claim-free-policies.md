# Check claim-free policies

Most policies have no claim, and most of that is expected: one claim in 25 years leaves a policy claim free in 96 years out of 100. Come here to check whether there are more claim-free policies than your model expects, see which bands miss, and decide what to change.

We check the whole book first, then each column for policies with any claim and with two or more, then ordinary chance. To fit a zero-inflated or hurdle model directly (`ZeroInflated`, `TiedZeroInflated` and `Hurdle`), see [Fit a model with extra zeros](fit-a-model-with-extra-zeros.md); this page is about diagnosing where claim-free counts miss.

The first example is the public French motor book `freMTPL2` (claims recounted from its severity file), split 80/20 into `train` and `test`: `claims` is the claim count, `Exposure` policy years, `LogExposure` its log, and `BonusMalus` the French bonus-malus score (50 is best; above 100 is a surcharge). Every table and score of the two public books is on held-out rows (only interaction screening runs on `train`): on training rows, the fit has already pulled its claim-free count towards what was seen, making printed standard errors two to five times too large so a real excess can hide. Below we fit raw counts with log-exposure offsets; for claims per year with `sample_weight=exposure`, pass `sample_weight` everywhere — see [Claims per year with exposure as the weight](#claims-per-year-with-exposure-as-the-weight).

## 1. Check the whole book first

First check whether the whole book has more claim-free policies — or fewer multi-claim ones — than expected. Fit a negative binomial `SuperLSS` to counts with `LogExposure` as the offset on both mean and size (`theta`; smaller means wider spread), so part-year policies follow part-year count laws; dropping the size offset costs held-out score.

```python
import numpy as np
import pandas as pd

import superglm as sg

family = sg.NegativeBinomialLS()


def fit(mean, size, rows, count, **bounds):
    model = sg.SuperLSS(
        family,
        family.mean(*mean, offset="LogExposure"),
        family.theta(*size, offset="LogExposure"),
        discrete=True,
    )
    return model.fit_reml(rows, count, **bounds)


factors = ["Area", "VehBrand", "VehGas", "Region"]
rating = [sg.s("DrivAge"), sg.s("VehAge"), sg.s("BonusMalus"), sg.s("VehPower", k=8)]
rating += [sg.s("LogDensity"), *map(sg.cat, factors)]
first = fit(rating, [], train, train["claims"])

tails = first.calibration(test, test["claims"], thresholds=(0, 1, 2)).tails
whole = ["threshold", "realised", "expected", "se"]
tails.loc[tails["group"] == "all", whole].round(1)
```

```text
    threshold  realised  expected    se
0         0.0    4940.0    4977.1  68.1
11        1.0     255.0     295.4  17.0
22        2.0      14.0      25.9   5.1
```

Each row counts policies with more than 0, 1 or 2 claims: seen (`realised`), expected (the sum of fitted chances), and `se` assuming independent rows and a fixed fit. Policies with a claim match the book; two or more sit just over two standard errors low.

## 2. Check every column above 0 and above 1

A model can match the whole book and still miss inside bands. Pass `above=0` to `actual_expected` for policies with a claim and `above=1` for two or more. Equal counts are not above: `above=0` counts positive claims, and a ratio below 1 means more claim-free policies than expected.

Read both beside the ordinary claim-total table (no `above=`). A band wrong in total claims has a wrong mean; one wrong only under `above=` has a wrong spread or a mean too high for some rows and too low for others. Ask both: where claims are rare (a few per hundred), neither `above=0` nor `above=1` spots never-claimers because the fitted mean absorbs them; at one or two claims a policy both do (`above=1` more sharply); where claims are frequent (the health book below), only `above=0` does.

```python
columns = ["BonusMalus", "DrivAge", "VehAge", "VehPower", "LogDensity", *factors, "Exposure"]


def bands(model, rows, count, above, columns=columns, weight=None):
    tables = []
    for column in columns:
        t = model.actual_expected(rows, count, column, sample_weight=weight, above=above)
        band = t.levels or [f"{a:.4g} to {b:.4g}" for a, b in zip(t.edges[:-1], t.edges[1:])]
        table = {"column": column, "band": band, "policies": t.n, "seen": t.actual}
        table |= {"expected": t.expected, "ratio": t.ratio, "z": (t.ratio - 1) / t.ratio_se}
        tables.append(pd.DataFrame(table))
    return pd.concat(tables, ignore_index=True)


any_claim = bands(first, test, test["claims"], above=0)
any_claim[any_claim["z"].abs() > 3].round(2)
```

```text
         column              band  policies    seen  expected  ratio      z
3    BonusMalus          60 to 64      5841   373.0    270.37   1.38   6.50
4    BonusMalus          64 to 72      9333   373.0    446.63   0.84  -3.64
38       VehAge           9 to 10      6274   330.0    281.23   1.17   3.03
113    Exposure  0.002732 to 0.04      6263    52.0      9.45   5.50  13.86
114    Exposure      0.04 to 0.07      5227    53.0     20.37   2.60   7.25
115    Exposure      0.07 to 0.08      2613    36.0     15.27   2.36   5.33
116    Exposure      0.08 to 0.12     12440   138.0     90.14   1.53   5.07
117    Exposure      0.12 to 0.17      6704   119.0     75.15   1.58   5.10
118    Exposure      0.17 to 0.23      6629   172.0    105.37   1.63   6.57
119    Exposure      0.23 to 0.28      6475   186.0    132.10   1.41   4.77
128    Exposure         0.99 to 1     34226  1760.0   2121.42   0.83  -8.19
```

```python
two_claims = bands(first, test, test["claims"], above=1)
two_claims[two_claims["z"].abs() > 3].round(2)
```

```text
         column              band  policies  seen  expected  ratio     z
1    BonusMalus          53 to 57      5895  19.0      9.05   2.10  3.31
8    BonusMalus         95 to 230      8962  52.0     83.01   0.63 -3.48
58   LogDensity    4.796 to 5.094      6787  22.0     11.58   1.90  3.08
78     VehBrand                B1     32420  49.0     77.43   0.63 -3.26
81     VehBrand               B12     33220  71.0     36.66   1.94  5.70
95       Region               R24     32050  37.0     64.79   0.57 -3.48
112      Region               R94       913   6.0      1.08   5.54  4.74
113    Exposure  0.002732 to 0.04      6263   2.0      0.30   6.73  3.13
128    Exposure         0.99 to 1     34226  86.0    132.15   0.65 -4.06
```

The two amounts flag different bands: `above=0` flags 11 of 129 beyond three standard errors — 8 in `Exposure` (high on short covers, low on full years), `BonusMalus` 60 to 64 and 64 to 72, and `VehAge` 9 to 10 — while `above=1` flags 9, bringing out brands (notably `B12`) and regions.

`z` is standard errors from 1, treating the fit as fixed and rows as independent. In sparse bands `z` overstates the gap — 2 seen against 0.30 expected is ordinary luck across 129 bands — so read the counts. Draw claims from the model to see what chance looks like:

```python
rng = np.random.default_rng(1)
luck = []
for _ in range(5):
    drawn = first.predict_quantile(test, rng.random(len(test)))
    z = bands(first, test, drawn, above=0)["z"].abs()
    luck.append({"bands": len(z), "beyond 2": (z > 2).sum(), "beyond 3": (z > 3).sum()})
pd.DataFrame(luck)
```

```text
   bands  beyond 2  beyond 3
0    129         6         0
1    129         8         1
2    129         6         0
3    129         7         0
4    129         6         0
```

Across 129 bands, up to about ten beyond two standard errors and up to two or three beyond three happen by chance (for `above=1` too, mostly on the high side). Plot one column to inspect it; the bars show policy counts, not exposure:

```python
from superglm.plotting import plot_actual_expected

figure = plot_actual_expected(first.actual_expected(test, test["claims"], "BonusMalus", above=0))
```

## 3. Give the curves more room, and check three numbers after every step

A smooth with too few basis functions misses local shape, so widen the continuous splines first. After each step, check three held-out numbers: score gain with its standard error, seen-over-expected claims, and the three largest expected counts. Keep a step when the score gains over about two standard errors and the other two checks do not worsen; losing steps are ordinary. Never read the score alone: when `theta` is small, an extreme mean barely hurts log-likelihood, letting one policy blow up unnoticed.

```python
def readings(model, before, rows, count, clusters=None):
    score = model.compare(before, rows, count, clusters=clusters).overall
    expected = model.predict(rows)
    return pd.Series(
        {
            "score gained": round(-score["mean_diff"] * score["n"], 1),
            "its standard error": round(score["se"] * score["n"], 1),
            "seen over expected": round(count.sum() / expected.sum(), 3),
            "largest expected counts": np.sort(expected)[-3:].round(1).tolist(),
        }
    )


larger = [sg.s("DrivAge", k=20), sg.s("VehAge", k=20), sg.s("BonusMalus", k=30)]
larger += [sg.s("VehPower", k=8), sg.s("LogDensity", k=20), *map(sg.cat, factors)]
curves = fit(larger, [], train, train["claims"])
readings(curves, first, test, test["claims"])
```

```text
score gained                          20.0
its standard error                     6.2
seen over expected                   0.983
largest expected counts    [1.0, 1.3, 3.0]
dtype: object
```

This step stays: 20.0 exceeds three times 6.2, seen over expected holds, and the largest count (3.0, up from 2) stays modest — step 5 returns to that policy.

## 4. Let the size vary across policies

A constant size assumes equal spread around the mean for every policy. Put covariates on `theta` — smaller splines than on the mean, and `re()` on factors so sparse levels shrink towards the average:

```python
small = [sg.s(c, k=8) for c in ("DrivAge", "VehAge", "BonusMalus", "VehPower", "LogDensity")]
small += map(sg.re, factors)
spread = fit(larger, small, train, train["claims"])
readings(spread, curves, test, test["claims"])
```

```text
score gained                          48.9
its standard error                    11.5
seen over expected                   0.981
largest expected counts    [1.0, 1.3, 2.6]
dtype: object
```

This step stays too: 48.9 exceeds four times 11.5, seen over expected holds, and the largest expected count drops to 2.6.

## 5. Screen for interactions and watch the ends of sparse columns

Missing interactions leave pockets single-column curves miss. `SuperLSS` has no interaction screen, so fit a Poisson `SuperGLM` with the same mean terms and offset, call `screen_interactions`, and add the top candidates to the mean:

```python
poisson = sg.SuperGLM("poisson", terms=larger, discrete=True)
poisson.fit_reml(train, train["claims"], offset=train["LogExposure"])
found = poisson.screen_interactions(train, train["claims"], offset=train["LogExposure"]).head(3)
found[["feature_a", "feature_b", "kind", "z"]].round(1)
```

```text
    feature_a   feature_b        kind     z
0     DrivAge  BonusMalus          ti  39.5
1      VehAge  BonusMalus          ti  28.5
2  BonusMalus    VehBrand  spline_cat  20.4
```

```python
term = {t.column: t for t in larger}
pairs = [
    sg.ti(a, b, n_knots=(6, 6)) if kind == "ti" else sg.interaction(term[a], term[b])
    for a, b, kind in zip(found["feature_a"], found["feature_b"], found["kind"])
]
paired = fit([*larger, *pairs], small, train, train["claims"])
readings(paired, spread, test, test["claims"])
```

```text
score gained                           56.5
its standard error                     13.9
seen over expected                    0.981
largest expected counts    [1.3, 1.4, 11.5]
dtype: object
```

The score improves, yet this step must not be kept: one policy's expected claim count jumps to 11.5. Inspect that row:

```python
odd = test.assign(before=spread.predict(test), expected=paired.predict(test))
odd = odd.nlargest(1, "expected")
print(odd[["before", "expected", "claims", "Exposure", "DrivAge", "BonusMalus"]].round(2))
print((train["BonusMalus"] > 150).sum(), "of", len(train), "policies in train are above 150")
```

```text
       before  expected  claims  Exposure  DrivAge  BonusMalus
13309    2.62     11.53     0.0      0.25     82.0       230.0
177 of 542405 policies in train are above 150
```

That policy had three months of cover, no claim, an 82-year-old driver and `BonusMalus` 230 — where only 177 training policies sit above 150, leaving three interacting curves unanchored. `SeparationWarning` flags brands with claim-free `BonusMalus` stretches too. No count law mends an extrapolated tail. Clip `BonusMalus` at 150 on both training and prediction rows and refit the last two steps:

```python
train_150, test_150 = (
    rows.assign(BonusMalus=rows["BonusMalus"].clip(upper=150)) for rows in (train, test)
)
spread_150 = fit(larger, small, train_150, train["claims"])
paired_150 = fit([*larger, *pairs], small, train_150, train["claims"])
readings(paired_150, spread_150, test_150, test["claims"])
```

```text
score gained                          64.3
its standard error                    10.8
seen over expected                   0.983
largest expected counts    [1.3, 1.3, 1.4]
dtype: object
```

All three checks of this step now pass — no policy exceeds 1.4 expected claims — so the interactions stay. Counting bands beyond two and three standard errors compares all four steps:

```python
def beyond(model, rows):
    out = {}
    for name, above in (("claims", None), ("above 0", 0), ("above 1", 1)):
        z = bands(model, rows, rows["claims"], above)["z"].abs()
        out |= {f"{name}, beyond {far}": (z > far).sum() for far in (2, 3)}
    return out


steps = {"first": (first, test), "larger curves": (curves, test)}
steps |= {"terms on the size": (spread, test), "pairs, to 150": (paired_150, test_150)}
pd.DataFrame({name: beyond(*step) for name, step in steps.items()})
```

```text
                   first  larger curves  terms on the size  pairs, to 150
claims, beyond 2      25             25                 26             25
claims, beyond 3      10              8                  8              8
above 0, beyond 2     29             26                 25             24
above 0, beyond 3     11             10                 10             10
above 1, beyond 2     25             24                 21             21
above 1, beyond 3      9              9                  4              3
```

Terms on `theta` mend part of the spread by band: `above=1` drops from 9 bands beyond three standard errors to 4, while bands beyond two stay at 21 (still well above the half-dozen expected by chance); the interactions gain most in score while moving these counts by at most one band. Those steps mend the bands flagged earlier: `BonusMalus` 64 to 72 comes within three standard errors with larger curves, `VehBrand` B12 with terms on the size, and `BonusMalus` 60 to 64 after the interactions. Asked of the whole book again, however, the final model expects 309 policies with two or more claims where 255 were seen — just over three standard errors high, against 295 before terms on the size (any-claim policies stay right). Use it for claim counts and claim-free policies, not for counting multi-claim policies.

## Why short covers still miss

Eight of the 10 `above=0` bands still beyond three standard errors are `Exposure`, as in the first model. Claims do not grow in proportion to cover, and neither these steps nor another count law fixes that because every one keeps the fixed `LogExposure` offset holding expected claims proportional to cover. Realised cover is no rating column ahead of time either, since it is known only afterwards. `offset_check` measures the gap (see [Read the offset check](read-the-offset-check.md)); `sg.offset_smooth()` bends the offset for historical analysis but under-predicts full years, so keep the plain offset for annual predictions.

```python
print(paired_150.offset_check(test_150, test["claims"], parameter="mean").headline)
```

```text
5 of 9 bands outside; free slope 0.65 ± 0.02 (fixed at 1)
```

The motor book finishes here: policies with a claim match the whole book, 8 of 10 remaining `above=0` bands are `Exposure`, and the other two sit barely past three standard errors. Two ordinary models are for books that still miss without `Exposure` being the cause.

## 6. When a single model still misses: two ordinary models

When single-model steps are exhausted and bands still miss without `Exposure` being the cause, split into two ordinary models: whether any event occurs, and how many occur given at least one. Turn to a frequent-event book: the public Spanish health portfolio from [Choose smoothing by held-out prediction](choose-smoothing-by-holdout.md), split 80/20 by whole `policy` into `people` and `held_out` (one policy spans several people and years). `services` averages about 18 a year, with roughly one insured year in five using none. Fit one negative binomial model with mean and size covariates:

```python
labels = ["gender", "product", "policy_type", "reimbursement", "channel", "habitat", "climate"]
use = [sg.s("age", k=20), sg.s("seniority", k=12), *map(sg.cat, labels)]
use += [sg.interaction(use[0], use[2])]
use_size = [sg.s("age", k=8), sg.s("seniority", k=8), *map(sg.re, labels)]
plain = fit(use, [], people, people["services"])
one = fit(use, use_size, people, people["services"])
print(readings(one, plain, held_out, held_out["services"], clusters="policy"))

tails = one.calibration(held_out, held_out["services"], thresholds=(0, 1, 2)).tails
tails.loc[tails["group"] == "all", whole].round(1)
```

```text
score gained                           1022.4
its standard error                       75.5
seen over expected                      0.988
largest expected counts    [65.0, 65.1, 65.2]
dtype: object
    threshold  realised  expected    se
0         0.0   32324.0   32834.7  74.9
11        1.0   29627.0   29571.1  84.8
22        2.0   27483.0   27207.4  89.6
```

Total services match closely (0.988), yet the model expects too many years with any service (32324 seen against 32834.7 expected), across many bands including the largest policy types:

```python
every = ["age", "seniority", *labels]
users = bands(one, held_out, held_out["services"], above=0, columns=every)
print((users["z"].abs() > 3).sum(), "of", len(users), "bands beyond three standard errors")
users[users["column"] == "policy_type"].round(3)
```

```text
26 of 67 bands beyond three standard errors
         column band  policies     seen   expected  ratio      z
42  policy_type   C1      4379   3416.0   3354.283  1.018  2.409
43  policy_type   C2       796    647.0    658.132  0.983 -1.081
44  policy_type   C3      9498   7892.0   8157.150  0.967 -8.224
45  policy_type   C4       140    105.0    113.869  0.922 -1.983
46  policy_type    I     20190  15482.0  15754.067  0.983 -5.072
47  policy_type   SE      6092   4782.0   4797.247  0.997 -0.504
```

Because `z` treats rows as independent, it overstates gaps when one policy spans several years. Sum each policy's misses first for the clustered error:

```python
miss = (held_out["services"] > 0) - (1 - one.predict_cdf(held_out, 0))
for who, key in {"row": held_out.index, "policy": held_out["policy"]}.items():
    error = np.sqrt((miss.groupby(key).sum() ** 2).sum())
    print(f"by {who}: {-miss.sum() / error:.1f} standard errors too few")
```

```text
by row: 6.5 standard errors too few
by policy: 3.3 standard errors too few
```

The gap itself is unchanged while its z-score halves from 6.5 to 3.3 standard errors — still real (14 of 67 bands, not 26, sit beyond three once grouped by policy). Pass `clusters="policy"` to `compare`, as above.

Now fit two ordinary models. `any_use` is a binomial `SuperGLM` with complementary log-log link and `LogExposure` offset, so full-year non-use chance equals half-year non-use squared. `given` is a negative binomial `SuperLSS` fitted to positive-service years with `truncation=(0, None)` and terms on mean and size. Because `given.predict` returns the untruncated parent mean, divide by `1 - given.predict_cdf(held_out, 0)` for expected services given at least one:

```python
from superglm.links import CloglogLink

used = people["services"] > 0
any_use = sg.SuperGLM("binomial", link=CloglogLink(), terms=use, discrete=True)
any_use.fit_reml(people, used.astype(float), offset=people["LogExposure"])
given = fit(use, use_size, people[used], people["services"][used], truncation=(0, None))

chance = any_use.predict(held_out, offset=held_out["LogExposure"])
some = 1 - given.predict_cdf(held_out, 0)
services = chance * given.predict(held_out) / some
two_or_more = chance * (1 - given.predict_cdf(held_out, 1)) / some
```

Run the same held-out checks on the two models, summing both log scores with `truncation=(0, None)` on `given.scores`:

```python
seen = held_out["services"].to_numpy()
user = seen > 0
score = np.where(user, np.log(chance), np.log1p(-chance))
second = given.scores(held_out[user], seen[user], which=("log",), truncation=(0, None))["log"]
score[user] -= second.to_numpy()
gained = pd.Series(score) + one.scores(held_out, seen, which=("log",))["log"].to_numpy()
by_policy = (gained - gained.mean()).groupby(held_out["policy"]).sum()
pd.Series(
    {
        "score gained": round(gained.sum(), 1),
        "its standard error": round(by_policy.std() * np.sqrt(len(by_policy)), 1),
        "largest expected counts": np.sort(services)[-3:].round(1).tolist(),
        "seen over expected": round(seen.sum() / services.sum(), 3),
        "the same, years with any": round(user.sum() / chance.sum(), 3),
        "the same, years with two or more": round((seen > 1).sum() / two_or_more.sum(), 3),
        "the same, had we not divided": round(
            seen.sum() / np.sum(chance * given.predict(held_out)), 3
        ),
    }
)
```

```text
score gained                                     386.2
its standard error                                37.8
largest expected counts             [64.8, 64.9, 65.0]
seen over expected                               0.988
the same, years with any                         1.004
the same, years with two or more                 1.007
the same, had we not divided                     1.097
dtype: object
```

The two models gain 386.2 in log score (clustered SE 37.8), keep total services at 0.988 and mend years with any service (1.004; two or more was already right and stays near 1 at 1.007). Skipping the division leaves expected services a tenth low (1.097).

Check `any_use` across every column with `actual_expected_table`, whose simultaneous limits flag a right model in about 5% of tables. Include `Exposure`: the cloglog offset assumes full-year non-use is half-year non-use squared, which breaks if some people never use services:

```python
tables = {}
for column in [*every, "Exposure"]:
    tables[column] = sg.actual_expected_table(
        any_use,
        held_out,
        user.astype(float),
        held_out[column],
        offset=held_out["LogExposure"],
        n_bins=20,
    )
outside = pd.Series({column: t.outside for column, t in tables.items()})
print(outside.sum(), "of", sum(len(t.n) for t in tables.values()), "bands outside their limits")
print(outside[outside > 0].to_dict())
t = tables["Exposure"]
counts = {"from": t.lo, "to": t.hi, "years": t.n, "seen": t.actual, "expected": t.expected}
pd.DataFrame(counts | {"ratio": t.ratio, "lower": t.lower, "upper": t.upper}).round(3)
```

```text
7 of 69 bands outside their limits
{'age': 1, 'seniority': 2, 'policy_type': 1, 'habitat': 1, 'climate': 1, 'Exposure': 1}
    from     to  years     seen   expected  ratio  lower  upper
0  0.003  0.997   1897    897.0    701.539  1.279  1.222  1.335
1  1.000  1.000  39198  31427.0  31488.138  0.998  0.993  1.003
```

These limits still assume independent rows (by policy, 1 of 67 covariate bands sits beyond three standard errors, against 14 for the single model). Two flagged bands are the first two years of `seniority` — a first-year indicator absorbs most of that step, leaving year two outside — and part-year `Exposure` misses too (1.279, against 0.998 for full years). Adding `sg.s("LogExposure")` in `any_use` halves that part-year gap, though it stays outside its limits; unlike on the motor book, bending the offset here does not pull full-year predictions down because 95% of years are full ones. Use the two models for chances and keep the single model for full-year totals: on simulated books where a quarter never use services, the two models without that curve ran about 2% high (under half a per cent with it, though the single model stays closer policy by policy).

Because `actual_expected` and `calibration` treat every row as untruncated, check `given` directly from its conditional distribution function `(F(k) - F(0)) / (1 - F(0))`:

```python
users = held_out[user]
none = given.predict_cdf(users, 0)
pd.DataFrame(
    {
        "services up to": k,
        "seen": np.mean(seen[user] <= k),
        "expected": np.mean((given.predict_cdf(users, k) - none) / (1 - none)),
    }
    for k in (1, 2, 5, 10, 20, 50)
).round(4)
```

```text
   services up to    seen  expected
0               1  0.0834    0.0870
1               2  0.1498    0.1518
2               5  0.3055    0.2927
3              10  0.4657    0.4489
4              20  0.6286    0.6385
5              50  0.8777    0.8732
```

Seen and expected shares stay within two percentage points — widest at ten services (0.4657 against 0.4489), a small gap in size, though several standard errors wide on 32324 rows so not chance.

### Claim costs from two models

This section is for modelling total claim cost rather than claim counts. Combine the binary `SuperGLM` with a positive-cost severity model (`GammaLS`, `LogNormalLS` or `GeneralizedGammaLSS`); no truncation or division is needed, and the two parts' estimation errors are independent (`SuperGLM.predict_link(se_fit=True)` gives the first part's link-scale error; see [How sure is a quote](how-sure-is-a-quote.md)). Here `book` has sixty thousand simulated policies with quarter-, half- or full-year exposure and costs drawn from a known rule:

```python
paid = book["cost"] > 0
has_claim = sg.SuperGLM("binomial", link=CloglogLink(), terms=[sg.s("age"), sg.cat("area")])
has_claim.fit_reml(book, paid.astype(float), offset=np.log(book["exposure"]))
gamma = sg.GammaLS()
amount = sg.SuperLSS(gamma, gamma.mean(sg.s("age"), sg.cat("area")), gamma.scale())
amount.fit_reml(book[paid], book["cost"][paid])


def expected_cost(rows):
    return has_claim.predict(rows, offset=np.log(rows["exposure"])) * amount.predict(rows)


def cost_quantile(rows, level):
    chance = has_claim.predict(rows, offset=np.log(rows["exposure"]))
    inside = np.clip((level - 1 + chance) / chance, 1e-12, 1 - 1e-12)
    return np.where(level <= 1 - chance, 0.0, amount.predict_quantile(rows, inside))


held = np.mean(book["cost"] <= cost_quantile(book, 0.98))
print(f"cost seen over expected: {book['cost'].sum() / expected_cost(book).sum():.4f}")
print(f"policies at or below their 98% point: {held:.4f}")
```

```text
cost seen over expected: 1.0004
policies at or below their 98% point: 0.9796
```

## The same check for other models

### A `SuperGLM` count model

`actual_expected_table` accepts `above=` too and supplies simultaneous limits across all bands: Clopper and Pearson's binomial limits where the variance of the expected count is below 30, and normal limits where it is 30 or more. Here a Poisson `SuperGLM`, having no spread parameter, expects too few policies with two or more claims in `BonusMalus` 50 and 53 to 60:

```python
t = sg.actual_expected_table(
    poisson, test, test["claims"], test["BonusMalus"], offset=test["LogExposure"], above=1
)
counts = {"from": t.lo, "to": t.hi, "seen": t.actual, "expected": t.expected}
pd.DataFrame(counts | {"ratio": t.ratio, "lower": t.lower, "upper": t.upper}).round(2)
```

```text
   from     to  seen  expected  ratio  lower  upper
0  50.0   50.0  83.0     51.42   1.61   1.25   1.98
1  51.0   52.0   5.0      2.44   2.05   0.42   5.91
2  53.0   60.0  43.0     22.00   1.95   1.26   2.88
3  61.0   71.0  32.0     24.96   1.28   0.76   2.01
4  72.0   85.0  36.0     27.62   1.30   0.80   1.99
5  86.0  230.0  56.0     63.69   0.88   0.56   1.20
```

### Claims per year with exposure as the weight

When a count model fits claims per year (`claims / exposure`) with `sample_weight=exposure`, thresholds are per year too: `above=0` still counts any claim, while `above=1` counts more than one claim *per year* (including one claim in half a year). For two or more actual claims regardless of exposure, pass `above=1.5 / exposure` — midway between one and two so rate rounding never shifts a cut. `calibration` and `posterior_bounds` are per year too:

```python
rate = sg.SuperLSS(family, family.mean(*rating), family.theta(), discrete=True)
exposure = train["Exposure"]
rate.fit_reml(train, train["claims"] / exposure, sample_weight=exposure)

exposure = test["Exposure"]
asked = {"0": 0, "1": 1, "1.5 / exposure": 1.5 / exposure}
for name, above in asked.items():
    t = rate.actual_expected(
        test, test["claims"] / exposure, "VehGas", sample_weight=exposure, above=above
    )
    print(f"above={name}: {t.actual.sum():,.0f} seen, {t.expected.sum():,.1f} expected")
```

```text
above=0: 4,940 seen, 4,977.1 expected
above=1: 3,286 seen, 3,012.8 expected
above=1.5 / exposure: 255 seen, 295.4 expected
```

### Large claims on a severity model

This section is for counting large claims on a severity model rather than claim counts on policies. Pass a single large-claim limit to `above=`, or one per row such as `above=claims["excess"]`:

```python
t = amount.actual_expected(book[paid], book["cost"][paid], "area", above=4.0)
pd.DataFrame({"area": t.levels, "seen": t.actual, "expected": t.expected.round(1)})
```

```text
  area   seen  expected
0    A   82.0      94.5
1    B  150.0     150.1
2    C  131.0     135.8
3    D  341.0     351.2
```

## Before you conclude

- **Check how claims are counted.** If the book still has more policies with two claims (and fewer with three or more) than any model expects, check whether one incident across two covers counts twice; model incidents or one cover at a time.
- **Keep a fresh holdout.** Every step above used the same held-out rows; reserve another slice for final reporting.
- **Rare claims rarely separate the laws.** On the public books we tried with a few claims per hundred policies, held-out data could not tell a never-claim share from a negative binomial, and nothing a user reads depended on it.
- **Predicting future cover.** Before claims occur, `(1 - model.predict_cdf(new, 1)).sum()` expects policies with two or more claims — check that sum against held-out policies first, as in section 1. For claims per year, pass future log exposure as offsets on both parameters: `model.predict_cdf(new, 1, offsets={"mean": log_e, "theta": log_e})`.
- **Check extreme risks.** A new risk past the training data will not appear in a historical table; check its expected count beside the largest historical ones before keeping interactions.

## Data, licence and changes

Both public datasets are downloaded on demand rather than stored in the repository. To run every code block on this page from top to bottom:

```bash
uv run python scripts/fetch_fremtpl.py --dest data/
uv run python scripts/fetch_spanish_books.py --dest data/
uv run python docs/scripts/claim_free_policies.py
```

The French motor dataset is `freMTPL2freq` with claims recounted from `freMTPL2sev` (OpenML 41214 and 41215, CC0). The Spanish health portfolio is Lledó, J., Espinosa Adamez, P. and Perez Gimenez, V. (2025), *Dataset of health insurance portfolio*, version 4, Mendeley Data ([doi:10.17632/386vmj2tbk.4](https://doi.org/10.17632/386vmj2tbk.4)), licensed under [CC BY 4.0](http://creativecommons.org/licenses/by/4.0). Preprocessing removes rows with no exposure and dental-only rows, clips age at 90 and clips seniority with the insurer at 40.
