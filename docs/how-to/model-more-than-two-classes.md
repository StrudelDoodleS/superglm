# Model three or more classes

Suppose you want to know which cover a customer will buy — **Third party**,
**Fire and theft**, or **Comprehensive** — or which sales channel brings a
policy in, or which type of claim occurs. The response is one of three or more
named classes with no natural order. `MultinomialLSS` predicts a probability
for every class, summing to 1 on every row. For a two-class outcome, keep
`SuperGLM(family="binomial")`. Ordered classes (such as low, medium, high) can
still be fitted with `MultinomialLSS`, though the model treats them as
unordered.

## Start with the probabilities by age

The synthetic book below simulates 6,000 customers choosing between three motor
covers based on `age` and `channel`, fits a REML-smoothed multinomial model,
and sweeps the fitted probabilities by age for a `broker` customer:

```python
import numpy as np
import pandas as pd

import superglm as sg

rng = np.random.default_rng(11)
n = 6000
X = pd.DataFrame({
    "age": rng.uniform(18, 80, n),
    "channel": rng.choice(["broker", "direct", "web"], n),
})
fire = -0.3 - 0.02 * (X.age - 45)
full = 0.4 + 0.9 * np.sin((X.age - 20) / 20) - 0.6 * (X.channel == "web")
odds = np.exp(np.column_stack([0 * fire, fire, full]))
shares = odds / odds.sum(axis=1, keepdims=True)
covers = ("Third party", "Fire and theft", "Comprehensive")
y = np.array(covers)[(rng.uniform(size=(n, 1)) > shares.cumsum(axis=1)).sum(axis=1)]

family = sg.MultinomialLSS(covers, reference="Third party")
model = sg.SuperLSS(family, *family.all_odds(sg.s("age"), sg.cat("channel")))
model.fit_reml(X, y)
probabilities = model.predict(X)

curve = model.mean_curve({"channel": "broker"}, "age")
at_ages = curve.iloc[[0, 25, 50, 75, 99]]
print(at_ages.xs("mean", axis=1, level=1).round(3))
print()
print(at_ages["Comprehensive"].round(3))
```

```text
           Third party  Fire and theft  Comprehensive
age                                                  
18.011805        0.289           0.353          0.358
33.661562        0.244           0.211          0.546
49.311319        0.206           0.126          0.668
64.961077        0.252           0.109          0.640
79.984843        0.307           0.095          0.598

            mean  mean_se  mean_lower  mean_upper
age                                              
18.011805  0.358    0.027       0.307       0.412
33.661562  0.546    0.016       0.514       0.577
49.311319  0.668    0.015       0.638       0.696
64.961077  0.640    0.015       0.609       0.669
79.984843  0.598    0.028       0.543       0.651
```

`probabilities` is a DataFrame with one column per cover in the declared order
of `covers`, and every row adds to 1. `mean_curve({"channel": "broker"}, "age")`
sweeps `mean_interval()` across 100 ages while holding `channel` at `"broker"`,
returning `mean`, `mean_se`, `mean_lower` and `mean_upper` (95% by default,
whose endpoints always lie in $(0, 1)$) for each cover. At age 18, all three
covers sit near a third each; by age 49, Comprehensive peaks at `0.668` (95%
interval `0.638` to `0.696`) before easing to `0.598` at age 80 as Third party
rises back to `0.307`. Call `model.mean_interval(X)` for the same intervals on
the rows of a table.

**Read probability effects on `mean_curve()`, not off the odds.** A cover's
probability can fall with age even while its own odds against the reference
rise, if another cover's odds rise faster.

## Read the odds against the reference

One class is the **reference class** (`"Third party"` above, or the first entry
of `covers` if `reference=` is left out). Every other class gets its own
additive predictor for the **log odds against the reference**:

$$\log\!\left(\frac{p_{\text{class}}}{p_{\text{reference}}}\right) = \text{intercept} + \text{curves} + \text{factors}.$$

Like a frequency model's log rate, each non-reference class has multiplicative
relativities — but they multiply the **odds against the reference**, not the
probability. The snippet below compares a 40-year-old `web` customer against a
40-year-old `broker` customer:

```python
model.summary()
log_odds, error = model.predict_link(X, se_fit=True)

one = {"age": 40.0, "channel": "broker"}
pair = pd.DataFrame([one, {"age": 40.0, "channel": "web"}])
factors = np.exp(model.term_contributions(pair, reference=one))
print(factors.xs("channel", axis=1, level=1).iloc[[1]].round(3).to_string(index=False))
print()
print(model.predict_parameters(pair).round(3).to_string(index=False))
print()
print(model.predict(pair).round(3).to_string(index=False))
```

```text
 Fire_and_theft  Comprehensive
          1.116          0.601

 Fire_and_theft  Comprehensive
          0.751          2.787
          0.838          1.676

 Third party  Fire and theft  Comprehensive
       0.220           0.166          0.614
       0.285           0.239          0.477
```

Each class's fitted odds turn back into probabilities by dividing by
$1 + \sum_j o_j$:

$$p_{\text{class}} = \frac{o_{\text{class}}}{1 + \sum_j o_j}, \qquad p_{\text{reference}} = \frac{1}{1 + \sum_j o_j}.$$

Walking through the 40-year-old comparison above shows why an odds factor is
not a probability factor:

- For a `broker` customer, the fitted odds against Third party are `0.751`
  (Fire and theft) and `2.787` (Comprehensive). Dividing by
  $1 + 0.751 + 2.787 = 4.538$ gives Comprehensive probability
  $2.787 / 4.538 = 0.614$.
- Switching to `web` multiplies Comprehensive's odds against Third party by
  `0.601` (from `2.787` to `1.676`, a 40% cut in odds) and Fire and theft's by
  `1.116` (from `0.751` to `0.838`). Dividing by $1 + 0.838 + 1.676 = 3.514$
  moves Comprehensive's probability from `0.614` to `0.477` — a 22% fall rather
  than 40%, because the denominator shrinks at the same time.

`model.rating_table_payload(X)` exports one set of odds tables per
non-reference class together with this conversion rule in `payload.notes` (they
are odds tables, not probability tables).

## Two ways to fit

### Full control with `SuperLSS` and `MultinomialLSS`

`*family.all_odds(*terms)` gives every non-reference class the same terms, each
with its own curve and smoothing parameter. To give each class different terms,
or to add a log-odds offset, pass each non-reference class as its own keyword
in `SuperLSS` using the Python names in `family.class_parameters` (spaces become
underscores, so `"Fire and theft"` is `Fire_and_theft`). Any class left out is
estimated as a constant log-odds intercept. To declare a class whose name
matches a `SuperLSS` option (such as `discrete`), pass `family.odds(name, ...)`
positionally instead:

```python
by_class = sg.SuperLSS(
    family,
    Fire_and_theft=["age"],
    Comprehensive=[sg.s("age"), sg.cat("channel")],
)
by_class.fit_reml(X, y)
```

The response can also be a table of non-negative counts, with one row per
segment and one column per class (matched by name). When the segments retain
every covariate value read by the terms, fitting on aggregated counts produces
the same model as fitting on individual labels:

```python
X["decade"] = X.age.round(-1)
cells = pd.crosstab([X.channel, X.decade], y).reset_index()
from_counts = sg.SuperLSS(family, *family.all_odds("decade", sg.cat("channel")))
from_counts.fit(cells[["channel", "decade"]], cells[list(covers)])
print(
    pd.concat(
        [
            cells[["channel", "decade"]].head(3),
            from_counts.predict(cells[["channel", "decade"]]).head(3).round(3),
        ],
        axis=1,
    ).to_string(index=False)
)
```

```text
channel  decade  Third party  Fire and theft  Comprehensive
 broker    20.0        0.234           0.286          0.480
 broker    30.0        0.243           0.234          0.523
 broker    40.0        0.249           0.189          0.562
```

Sample weights multiply each row's log-likelihood contribution; integer weights
under `weight_semantics="frequency"` match repeated rows.

### scikit-learn workflows with `SuperGLMClassifier`

For pipelines, `clone()`, or `cross_val_score()`, pass three or more labels
directly to `SuperGLMClassifier`:

```python
classifier = sg.SuperGLMClassifier(
    spline_features=["age"], categorical_features=["channel"], smoothing="reml"
)
classifier.fit(X[["age", "channel"]], y)
print(classifier.classes_)
print(classifier.predict(X[["age", "channel"]])[:5])
print(np.round(classifier.predict_proba(X[["age", "channel"]])[:3], 3))
```

```text
['Comprehensive' 'Fire and theft' 'Third party']
['Fire and theft' 'Comprehensive' 'Comprehensive' 'Comprehensive'
 'Comprehensive']
[[0.321 0.359 0.319]
 [0.534 0.202 0.264]
 [0.538 0.178 0.283]]
```

It fits the same `MultinomialLSS` model with identical terms per non-reference
class, sorts `classes_`, chooses the training class with the largest total
weight (the most common class without `sample_weight`) as reference, and
returns `(n, K)` log odds from `decision_function()` (0 in the reference
column). Integer `cv` in `cross_val_score()` draws folds stratified by class.
Binary-only options (`penalty`, `selection_penalty`, `offset`, `threshold`,
per-term dict `spline_penalty`, and `diagnostics()`) raise an error naming the
option when `y` has three or more classes.

## Check the fit

Hold out part of the book and evaluate proper scores and per-class reliability:

```python
held = rng.uniform(size=n) < 0.3
trained = sg.SuperLSS(family, *family.all_odds(sg.s("age"), sg.cat("channel")))
trained.fit_reml(X[~held], y[~held])

scores = trained.scores(X[held], y[held], which=("log", "brier")).mean()
same_for_all = pd.Series(y[~held]).value_counts(normalize=True)
baseline = -np.log(same_for_all[y[held]]).mean()

check = trained.calibration(X[held], y[held])["Comprehensive"]
table = pd.DataFrame({
    "customers": check.rows, "expected": check.expected, "bought": check.actual,
})
print(scores.round(4).to_string())
print("baseline log:", round(float(baseline), 4))
print()
print(table.round(1).to_string(index=False))
print("groups outside 95% band:", check.outside)
```

```text
log      0.9542
brier    0.5696
baseline log: 1.0009

 customers  expected  bought
       8.0       2.1     0.0
       8.0       2.2     1.0
      35.0      10.3     7.0
      16.0       5.1     4.0
      16.0       5.4     5.0
      47.0      17.4    16.0
     299.0     132.7   115.0
     224.0     112.8   104.0
      23.0      11.9    11.0
     125.0      66.4    60.0
      45.0      24.3    22.0
     210.0     121.2   116.0
      22.0      13.6    14.0
     277.0     174.7   177.0
     441.0     290.9   308.0
      18.0      12.2    14.0
       6.0       4.1     6.0
groups outside 95% band: 0
```

- **Log score** ($-\log p_{\text{actual}}$): lower is better. Compare against
  `baseline`, which gives every held-out customer the training book's overall
  shares.
- **Brier score** ($\sum_c (p_c - \mathbf{1}_{y=c})^2$): 0 is perfect and 2 is
  worst. On a row of counts, it scores the mean across that row's individual
  observations.
- **Per-class calibration**: `calibration(X, y)` returns one
  [reliability diagram](read-reliability-diagram.md) per cover, grouping rows
  by predicted probability to compare expected and observed counts.
  `check.outside` counts groups falling outside the 95% consistency band.

You can also compare two class models on log score with
`trained.compare(other, X[held], y[held])` (top-level `sg.compare()` defaults
to scalar mean scores and refuses class models unless `which="log"` is passed)
and simulate class labels per row with
`trained.posterior_predictive(X[held], 500)` (passing blocks of labels to
`reduce=`). Scalar-only tools — quantiles, CDFs, CRPS, residuals,
actual/expected tables, risk curves and the browser editor — are refused with a
message naming the class-model methods above.

## Choosing the reference class

Without smoothing (no splines and no random effects), changing `reference=`
leaves every predicted probability unchanged.

With curves or random effects, the reference class moves the fitted
probabilities because smoothing pulls each class's log odds against the
reference towards a straight line — changing the reference smooths different
curves (`mgcv`'s `multinom` behaves the same way). Measured on 40,000 rows of
two public Spanish books with every class taken as reference in turn:

- **Motor cover (5 classes; three curves, four factors; typical SE 0.005):**
  half of probabilities moved by less than 0.3 of their standard error; 1 in
  1,000 moved by more than 0.010 to 0.031; the largest shift was 0.047 to 0.088
  (the largest with a 725-row reference).
- **Health product (4 classes; two curves, two factors):** half of
  probabilities moved by less than 0.22 of their standard error; 1 in 1,000 by
  more than 0.030 to 0.035; the largest shift was 0.037 to 0.044 — occurring at
  26 years of seniority, where one product drops from 6.4% of customers to 0%,
  a step no smooth curve can follow.

Choose the class customers naturally compare others against, provided it is
large and appears in every level of every factor. When a level lacks the
reference class and the other present classes' terms can rise together there
(as when every odds carries that factor), those odds have no finite estimate
(emitting `SeparationWarning`) and the smoothing search runs longer; when
another present class's odds tie the level down, the estimate and intervals
stay finite with no warning. `SuperGLMClassifier` picks the class with the
largest total weight (the most common class without `sample_weight`)
automatically; `MultinomialLSS` uses `reference=` or the first entry of
`classes`.

Where a class never occurred in a factor level, crossed cell or numeric range
during training (or was the only class present there), its standard error and
interval are left blank (`NaN`) unless another class's odds tie it down. Any
other classes that occurred together there keep their intervals, and
`posterior_predictive()` holds absent classes at their fitted odds.

## When separate models per class are the better answer

If you are modelling claim types and have exposure for every policy, separate
Poisson frequency models for each claim type already determine the mix: given a
claim, the probability of type $k$ is its predicted rate divided by the sum of
all types' predicted rates, and an unpenalised multinomial with the same factor
terms recovers the same split. Fitting separate frequency models also keeps
total frequency and claim-type mix consistent in one model suite.

Use `MultinomialLSS` when there is no exposure rate per class to divide by
(such as cover choice or sales channel) or when only occurred events are
available.

```python
claims = pd.DataFrame({"glass": rng.poisson(0.2, n), "theft": rng.poisson(0.001 * X.age)})
frequency = {
    kind: sg.SuperGLM(family="poisson", terms=[sg.s("age")]).fit_reml(X, claims[kind])
    for kind in claims
}
rates = pd.DataFrame({kind: fitted.predict(X) for kind, fitted in frequency.items()})
split = rates.div(rates.sum(axis=1), axis=0)
print(split.head(3).round(3).to_string(index=False))
```

```text
 glass  theft
 0.902  0.098
 0.786  0.214
 0.764  0.236
```
