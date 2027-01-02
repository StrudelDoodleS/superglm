# Rate policies with a blank value

By default, `superglm` refuses any blank value (`NaN`, `NaT`, `None`, pandas `NA`, or Polars `null`) in an input column at fit and prediction time. In a plain factor that has not opted in, literal `"(missing)"` is an ordinary level; once a factor or ordered term opts in, literal `"(missing)"` counts as blank too. Opt in on a term with `missing="level"` for a number of its own, or `missing="average"` to read the term's average.

The examples below use the public French motor book `freMTPL2` (678,007 policies, 26,383 claims recounted from `freMTPL2sev`):

- `policies`: the policy table; `n` is its row count.
- `X`: its rating columns (`VehAge`, `DrivAge`, `BonusMalus`, `VehBrand`), with 10% of `VehAge` blanked at random.
- `claims`: claim counts; `offset`: log exposure.
- `train`: boolean mask for a random half of the book (`~train` is the held-out half); `rng`: NumPy random generator.

## 1. Without the option: the refusal

Without `missing=`, fitting or `predict()` raises one `ValueError` naming every blank column, its count, and what to type. Columns blank on the same rows are listed together.

```python
terms = [sg.s("VehAge"), sg.s("DrivAge"), sg.s("BonusMalus"), sg.cat("VehBrand")]
model = sg.SuperGLM(family="poisson", terms=terms, discrete=True)
model.fit_reml(X[train], claims[train], offset=offset[train])
```

```text
ValueError: X column 'VehAge' must contain only finite values; 33757 of 339378 rows are blank. On each term (not a column-name list), use missing="level" to give blank rows a number of their own. Use missing="average" when another column explains the blank, or to read the term's average on blank new rows. Avoid "level" for a field completed only after the response is known: use its earlier value, or drop it.
```

## 2. Why is it blank, and what do I type?

Use **`missing="level"`** unless one of the exceptions below applies. Work down the table in order: the first row that holds is your choice. Neither option fills in or estimates a missing value.

| Exception | What to do |
|---|---|
| 1. A claim fills the field in, such as vehicle value, garage or mileage | Neither option mends it. Use the value from before any claim and re-check this table for its blanks, or drop the column; see section 5. `missing="average"` never asks how the blanks arose |
| 2. The blank is stored as a code such as `999` or text such as `"N/A"` | Turn it into a real blank first, in training and in new rows — see section 6 — then re-check this table |
| 3. The blank means zero of something counted, such as no earlier claims | Put `0` in the column, or use `missing="level"`; not `"average"`. Not for a time since something: there `0` means "just now", so use `"level"` |
| 4. A term of the model already marks the blank rows, or nearly — for example a company-car factor beside driver's age, or a policy-year factor where a question began in a later year | `missing="average"`. If that column is not a term of the model, add it as a factor or a yes/no column, or use `"level"` |
| 5. Fewer than about 30 claims lie on the blank rows, and case 1 does not hold | `missing="average"` |
| 6. Several columns are blank together, as when a bought record was not found | `missing="level"` on one column and `"average"` on the others; or add a yes/no term for whether the record was found to the model and put `"average"` on all |

Whatever you type, check the blank rows by segment in section 4: even a value lost by accident can move with another rating factor.

Pass `missing=` by keyword on the term: `sg.s`, `sg.cat`, `Spline` (every kind), `Numeric`, `Polynomial`, `Piecewise`, `Categorical`, and `OrderedCategorical`. On `OrderedCategorical`, pass `missing=` on the ordered term itself rather than on `basis=`. Shorthand column lists on `SuperGLMRegressor` and `SuperGLMClassifier` take no option; use `terms=` or `features={"VehAge": sg.Spline(missing="level")}`.

## 3. `missing="level"`: what the number means

Blank rows stay out of the curve's knots, bins and smoothing penalty. They get one unpenalised number estimated from them alone. Only a positive selection penalty shrinks a factor's `(missing)` level with its other levels, and `selection_penalty="auto"` can drop the factor altogether.

```python
terms = [sg.s("VehAge", missing="level"), sg.s("DrivAge"), sg.s("BonusMalus"), sg.cat("VehBrand")]
model = sg.SuperGLM(family="poisson", terms=terms, discrete=True)
model.fit_reml(X[train], claims[train], offset=offset[train])
level = model.term_inference("VehAge").missing
print("\n".join(line for line in str(model.summary()).splitlines() if "VehAge" in line))
```

```text
╠══════════════════════════════════════╡ VehAge ╞═══════════════════════════════════════╣
║ VehAge             [spline, 11 params, chi2(4.7)=173.8, p=<0.001]             ***     ║
║ VehAge[(missing)]    -0.0217     0.0293   -0.742    0.458    -0.079     0.036 --- --- ║
```

```{figure} ../images/missing-level/vehicle_age.png
:alt: Fitted VehAge relativity curve on half of freMTPL2 with 10% of vehicle ages blanked at random, beside the (missing) marker past a dotted divider at 0.98 with a 95% confidence interval from 0.92 to 1.04, and an exposure density strip below.

Fitted `VehAge` curve on half of `freMTPL2` with 10% of vehicle ages blanked at random. Blank rows stay out of the curve and sit past the dotted line at `0.979` (95% interval `0.924` to `1.036`); on the other half of the book, actual over expected claims on blank rows is `0.995`.
```

For a curve or polynomial, the level is measured against the average of the term on the log scale over rows with a value. For a factor or ordered term it is measured against the base level, and for `Piecewise` against the base break. For all of these, the same number appears in `summary()`, `term_inference().missing`, `relativities()`, rating tables and plots; `SuperLSS` has no `relativities()`, and its underlying summary DataFrame has no separate row for a plain factor's blank level, though the printed report lists `(missing)` as the last level under that factor. On numeric terms, `relativities()` puts the blank row last with `x` as `NaN`; drop it before nearest-`x` lookups.

**On a `Numeric` slope, the baseline depends on where you look.** `summary()` prints the blank level against a value of `0`, with no z, p-value or stars; `SuperLSS` omits statistic, rank and p-value too. Its footer note gives the ratio against the column's average value with its confidence interval. `level.relativity` and its interval are against `0`, while `level.log_against_average` and `level.se_against_average` compare against the average on the log scale. The `SuperLSS` plot draws both the line and the blank marker against the column's median.

**A value lost at random need not give `1.00`.** The level is measured against the average of the term on the log scale, and the plain average of the relativities lies above that. On a steep curve, values lost at random therefore come out above `1.00`: blanking 30% of `BonusMalus` at random on `freMTPL2` gives about `1.05`, and a simulated sum insured gives `1.13`. Those policies are no worse risks; expected claims are right in total, and right by segment only where the check in section 4 passes or after fitting its two-line fix.

**Always read the standard error.** `SuperGLM.summary()` flags low credibility only when blank rows are fewer than 20 and weigh less than 20 average rows; `SuperLSS.summary()` adds no such flag. Many claims on the blank rows and still a wide standard error mean another term already marks nearly the same rows, so switch to `missing="average"`. `summary()` omits the standard error when the data do not determine the level, such as against a claim-free base, on two columns blank on opposite rows, or on two yes-or-absent flags blank on the same rows.

Besides having no blank row at the fit (section 6), a term with `missing="level"` gets no level of its own — and `summary()` says why — in three cases:

- **Too few informative blank rows:** responses on blank rows are all 0, all 1, never 0 (in a
  standalone zero part — a base-form `Hurdle`, the default on counts, or untied base-form
  `ZIP`/`ZINB`/`ZIT` — not in a default-form amount `Hurdle`, whose `mean` counts the zeros), or
  all right-censored. Later `SuperLSS` parameters other than class odds and `Hurdle`'s `zero`
  (such as `scale`, `dispersion`, or `extra_zero`) need at least ten blank rows away from each
  boundary.
- **Another term already marks the same blank rows:** an uncapped factor or two-value numeric column without blanks holds the level, and `summary()` names it.
- **Several opted-in columns are blank on the same rows:** one holds the level (`level.held_by` names it) and the rest read their average.

## 4. Check blank rows by segment, and mend correlated blanks

`missing="level"` gives all blank rows one shared number. On training rows, that balances the blank rows' total expected claims in a family whose fit balances totals, such as log-link Poisson. That balance does not hold under a relativity cap, under group selection, or for a Gamma with a log link. Even when the total balances, individual segments inside the blank rows can still miss badly. Neither option recovers a value left blank because it was extreme.

Check actual against expected claims on held-out blank rows by each other rating factor. With 15% of `BonusMalus` blanked at random on `freMTPL2`, held-out blank rows total `1.03` overall (1,985 claims against 1,931 expected), yet drivers under 25 carry twice the claims expected because `BonusMalus` moves with `DrivAge`:

```python
B = X.assign(VehAge=policies.VehAge.clip(0, 20).astype(float), BonusMalus=X["BonusMalus"].mask(rng.random(n) < 0.15))
B["AgeBand"] = pd.cut(B["DrivAge"], [0, 24, 34, 49, 64, 99], labels=["18-24", "25-34", "35-49", "50-64", "65+"]).astype(str)
others = [sg.s("DrivAge"), sg.s("VehAge"), sg.cat("VehBrand")]
one = sg.SuperGLM(family="poisson", terms=[sg.s("BonusMalus", missing="level"), *others], discrete=True)
one.fit_reml(B[train], claims[train], offset=offset[train])
held = ~train & B["BonusMalus"].isna().to_numpy()
table = sg.actual_expected_table(one, B[held], claims[held], by=B["AgeBand"][held].to_numpy(), offset=offset[held], name="AgeBand")
print(pd.DataFrame({k: getattr(table, k) for k in ("label", "actual", "expected", "ratio", "lower", "upper")}).round(2).to_string(index=False))
```

```text
label  actual  expected  ratio  lower  upper
18-24   144.0     72.99   1.97   1.58   2.44
25-34   385.0    251.49   1.53   1.34   1.74
35-49   723.0    736.31   0.98   0.89   1.08
50-64   517.0    605.99   0.85   0.76   0.95
  65+   216.0    264.04   0.82   0.68   0.97
```

Two lines mend it: switch the blank column to `missing="average"`, and add a factor carrying the correlated band on blank rows and one constant level elsewhere:

```python
B["No bonus"] = np.where(B["BonusMalus"].isna(), B["AgeBand"], "has a value")
two = sg.SuperGLM(family="poisson", terms=[sg.s("BonusMalus", missing="average"), sg.cat("No bonus", base="has a value"), *others], discrete=True)
two.fit_reml(B[train], claims[train], offset=offset[train])
```

On the same held-out blank rows, `18-24` moves from `73` to `180` expected claims against `144` actual (`0.80`, interval `0.64` to `0.99`), `25-34` moves from `1.53` to `1.06`, and the rest sit between `1.00` and `1.09`. Each segment's estimate stays only as sure as its claims.

## 5. A field that a claim fills in

This is the most harmful case for `missing="level"`. Fields such as vehicle value, garage or mileage are sometimes completed only when a claim comes in, so a blank means "no claim yet", and a level predicts far too few claims on every new blank policy. Check before fitting whether blanks are rarer where there was a claim:

```python
filled = X.assign(VehAge=X["VehAge"].mask((claims == 0) & (rng.random(n) < 0.5)))
print("blank at random:", X["VehAge"].isna().groupby(claims > 0).mean().round(3).to_dict())
print("filled in by claims:", filled["VehAge"].isna().groupby(claims > 0).mean().round(3).to_dict())
bad = sg.SuperGLM(family="poisson", terms=[sg.s("VehAge", missing="level"), sg.s("DrivAge")], discrete=True)
bad.fit_reml(filled[train], claims[train], offset=offset[train])
print("relativity of a blank:", round(bad.term_inference("VehAge").missing.relativity, 3))
```

```text
blank at random: {False: 0.1, True: 0.099}
filled in by claims: {False: 0.549, True: 0.099}
relativity of a blank: 0.097
```

When the blank rows' whole confidence interval lies below every value the term gives its other rows, `summary()` notes: `VehAge[(missing)]: the confidence interval of the blank rows lies below every value the term gives its other rows. How did these rows come to be blank? If the field is only completed after the response is known, avoid missing="level" and use its earlier value.` It prints the same question when no blank row had an event and `3` over the expected count lies below the term's lowest relativity to its average. Under `missing="average"`, it never asks. A lower blank rate on claims is a reason to ask when the field is recorded, not proof on its own. Neither option mends it: **use the field as it stood before any claim, or drop the column — not the rows.** Dropping blank rows and rescaling biases segments with unequal blank shares.

## 6. `missing="average"`, codes such as `999`, and empty columns

**`missing="average"`** reads the plain mean of the term on the log scale over rows with a value. Each non-blank row counts once, or by its weight under frequency weights; factors and polynomials use sample weights. Separated claim-free levels are left out unless a relativity cap or curve holds them, as are the claim-free values of a numeric term whose claims all lie at one value (such as a flag or start year): with either `missing=` option, a blank then reads as that value.

This average is a convention, not an estimate of the blank rows. Because a mean of logs lies below the log of the mean — and the further below the steeper the curve — a blank row on a steep curve reads too low when values are lost at random (on French bonus-malus, relativity `1.000` where the blank rows' own rate is `1.028` times the average; on a curve that rises a hundredfold, about half). Use `missing="level"` there to read their own rate.

**Beside an interaction**, a blank in a factor with `missing="average"` weights each level's slope, curve or crossed cell by the same level shares, so its prediction on the linear-predictor scale is the share-weighted average of its levels' predictions at the same partner value. In a two-factor interaction, a blank prediction has no standard error (and the fit warns once) when the estimated pairs split into disconnected groups sharing no level or when a level's informative rows all occur beside a blank; use `missing="level"` there.

Beside a number, a polynomial or another factor, that averaged prediction does not depend on which level is the base; beside a smoothed curve per level or a relativity cap, the base level still affects predictions for every row, including blanks. In a two-factor interaction, any pair of levels with no rows or no informative responses (for example, all-zero counts or all-one binary responses) has no estimate of its own, with or without a cap, and enters the blank average at the weighted least-squares additive fit of the two factors' main effects to the estimated pairs so a sparse empty pair does not pull the prediction towards zero; blank rows in training do not alter what the model assigns to such a pair. `update()` refuses any interaction with an averaged categorical blank (including a `missing="level"` factor whose retained rows no longer support a separate blank level); refit with `fit_reml()`. Models saved before this rule keep predicting blanks at the base level's slope, curve or cell; refit them to use averaged-blank interactions.

A claim-free stretch of a curve (`s()`, `Piecewise`, `Polynomial`, or `OrderedCategorical`) is left out too: consecutive rows along the variable with no claims when the run is too long for chance given the claims beside it. Such a stretch says nothing about the rate and the fitted curve there is set only by smoothing, a relativity cap, or a shape rule, so it is left out even when a cap or shape rule holds the curve. Stretches are found from the training rows before fitting, and `summary()` counts the rows left out beside the blank rows. A short stretch that would have had fewer than about ten claims at the rate beside it often cannot be told from chance and stays in, and the blank row then reads too low.

- **Row counts:** each row counts once (multiplied by its weight under `weight_semantics="frequency"`), however many claims or responses it holds. In an aggregated table of about 20 rows or fewer, a claim-free stretch therefore usually stays in and the blank row reads too low (15 ages with 500 claims each and none in the last three read `0.024` for `0.050`). Where blank rows appear in training, `summary()` shows more claims on them than expected (`500 seen, 243 expected`). Use `missing="level"` there, or fit the rows before grouping.
- **Offsets:** exposure given as an offset on the first parameter's log link is allowed for. With a varying offset on any other link, on a later parameter, or on a `MultinomialLSS` odds predictor, no stretch is left out.
- **Closed and clipped curves:** on a closed curve (one with a `period`), a claim-free run across the join is tested as two separate runs, one on each side of it. Values beyond the end of a curve with `extrapolation="clip"` count at that end, where the curve reads them.
- **Yes/no responses, zero probabilities, and classes:** a stretch is left out when responses are all yes or all no, all zeros or no zeros (for `zero` and `extra_zero`), or only one of the two classes (for one class against another).
- **If every row would be left out:** all stay.

**Numeric codes:** a code such as `999` is read as a value until you replace it with `np.nan` in training and new rows. When an opted-in term sees no blank row with positive weight during fitting, `summary()` notes `no row was blank with positive weight at fit time (codes such as 999 are read as values); blank rows read the term's average.` Nothing is noted if `999` sits beside real `NaN` values, or if the term did not opt in.

**Text spellings in a factor:** group text spellings under `(missing)` with `sg.collapse_levels(df["Region"], groups={"(missing)": ["", "N/A"]})` where `df["Region"]` holds both spellings, and pass the result as `grouping=` alongside `missing=`. List only spellings present in the column, because any absent spelling raises an error.

**Dates:** a date column under a numeric term (`Spline`, `s()`, `Numeric`, `Polynomial`, `Piecewise`, or `FactorSmooth`) is read in seconds since 1970-01-01, regardless of its storage unit. `NaT` and `None` are treated as blanks just like `NaN`: without `missing=`, fitting and prediction refuse them by column name with the blank row count; pass `missing="level"` or `missing="average"` on the term (or fill the blanks) to handle them, except on `FactorSmooth`, which refuses blanks. See [Date columns](specify-features.md#date-columns).

**Unseen blanks:** when `missing="level"` has neither a fitted nor a held level, predictions of every kind warn once and read the term's average: `Blank values in 'VehAge' (1 row): the fit had no level for them, so they read the term's average.` That covers `predict()`, `predict_link()`, `mean_interval()`, `term_contributions()`, and `SuperLSS` distribution predictions, `scores()` and `compare()`. Reports by segment (`actual_expected_table`, `SuperLSS.actual_expected` and `residuals`) do not warn.

**All-blank columns:** on 100 or more rows where any opted-in column is blank on every row, prediction warns `Every row is blank in 'VehAge' (500 rows): did a join fail?` Predict the whole book once and slice blank rows afterwards so a blank-only subset does not look like a failed join.

## 7. What does not take `missing=`

- **`RandomEffect` and `FactorSmooth`:** refuse blanks in either column, even when a main effect on the numeric column opts in, and refuse `missing="level"` or `"average"`. Give a grouping column a label with `.fillna("unknown")`, calling `.astype(object)` first on a pandas `category` column. For a `FactorSmooth` numeric column, fill the blank values or leave the smooth out.
- **The browser editor:** refuses models with any opted-in term, naming them. Inspect the model in Python, or refit without `missing=` on complete rows.

## 8. In a `SuperLSS`

Each parameter opts in separately, and every term on a blank column must opt in: if the scale also uses that column, give it at least `missing="average"` or the fit is refused. Opt in on the mean first, and add `missing="level"` to the scale or dispersion only where at least about thirty blank claims stand behind it. Later parameters need at least ten non-boundary blank rows, and a level on a handful of claims distorts the distribution:

```python
from superglm.distributional import GammaLS

rng = np.random.default_rng(1)
rows = 20_000
age = np.floor(rng.uniform(0, 21, rows))
gap = rng.random(rows) < 0.1
paid = rng.gamma(np.where(gap, 1.0, 2.0), np.exp(7 - 0.03 * age + 0.3 * gap) / np.where(gap, 1.0, 2.0))
book = pd.DataFrame({"VehAge": np.where(gap, np.nan, age)})
age_or_blank = sg.s("VehAge", missing="level")
amounts = sg.SuperLSS(GammaLS(), mean=[age_or_blank], scale=[age_or_blank])
amounts.fit_reml(book, paid)
for parameter in ("mean", "scale"):
    level = amounts.term_inference(parameter, "VehAge").missing
    print(parameter, "| a blank over the average:", round(level.relativity, 3), "| error of its log:", round(level.se_log_relativity, 3))
```

```text
mean | a blank over the average: 1.372 | error of its log: 0.023
scale | a blank over the average: 1.403 | error of its log: 0.015
```

## Methods and references

Missing-indicator encoding inside one term uses $[(1 - r) B(x) + r a,\; r]$, with $r$ the blank-row indicator and $a$ the term's average row. Informative-row checks follow Santos Silva and Tenreyro (2010, *Economics Letters* 107, 310–312) and Correia, Guimarães and Zylkin (2019, arXiv:1903.01633, Proposition 1). Sharing one level when columns differ both ways is `superglm`'s own rule. The usual clustered standard error is far too small when all blank rows lie in one or two clusters; `sandwich_covariance()` reports that error and warns, for the reason shown in MacKinnon, Nielsen and Webb (2023, arXiv:2205.03285, section 4.3.2).
