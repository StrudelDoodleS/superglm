# Compare an old model with new data

When a newer period arrives and you also have a new feature to test, comparing
the new-feature model directly against the older deployed model mixes two
separate effects: **portfolio drift** (the world moved since the deployed model
was fitted) and **new features** (what the updated specification actually adds).
Splitting the evaluation into two `superglm.compare` steps separates them on the
same held-out rows.

## The two-step recipe

Hold out the newest period (or a clean held-out split of it) and prepare three
fitted models:

- **A (`deployed`)**: the older model, kept frozen as originally fitted on the
  old period.
- **B (`refitted`)**: the same specification as **A**, refitted on the new
  training rows.
- **C (`extended`)**: the new specification with the candidate feature, fitted
  on the same new training rows.

Then score all three fitted models **as they stand** on the newest held-out rows:

1. **Step 1 — Drift (`sg.compare(refitted, deployed, ...)`):** compares the
   refit against the deployed model. A negative mean difference means the newer
   training rows moved the fit closer to the newest held-out period.
2. **Step 2 — New features (`sg.compare(extended, refitted, ...)`):** compares
   the new specification against the refit on the exact same held-out rows. A
   negative mean difference isolates what the new feature adds beyond simply
   updating the old model on fresh data.

Do not refit both models on the new data (for example with `cross_validate`)
when measuring drift: refitting the deployed model erases the drift between its
deployed coefficients and the new period. When the held-out rows contain blank
values and only one of the two models opted in on that column, `sg.compare`
refuses with a message beginning `model a:` or `model b:` and naming the column
(see [Rate policies with a blank value](rate-blank-values.md)).

## Refitting the old specification (`SuperGLM` vs `SuperLSS`)

How you build **B (`refitted`)** depends on the model class:

- For a **`SuperGLM`**, call `deployed.clone_unfitted().fit(...)` (or
  `.fit_reml(...)`, matching how the deployed model was fitted).
  `clone_unfitted()` builds a fresh unfitted estimator from the same feature
  specification and re-derives knots and smoothing on the new training rows
  (the `FULL_ADAPTIVE` refit).
- For a **`SuperLSS`**, rebuild the model from the same family and predictor
  declarations — for example
  `SuperLSS(family, family.mean(...), family.scale(...))` — then fit it on the
  new training rows (`clone_unfitted()` is `SuperGLM`-only).

```python
import superglm as sg

# SuperGLM: clone_unfitted() keeps the feature specification and refits on new_train
refitted = deployed.clone_unfitted().fit(
    new_train,
    new_train["claims"] / new_train["exposure"],
    sample_weight=new_train["exposure"],
)

# Step 1 (drift) and Step 2 (features): score the fitted models as they stand
y_held = held["claims"] / held["exposure"]
e_held = held["exposure"]

drift = sg.compare(refitted, deployed, held, y_held, sample_weight=e_held, clusters="policy")
features = sg.compare(extended, refitted, held, y_held, sample_weight=e_held, clusters="policy")

# Check mean reliability on each fitted model on the same held-out rows
rel_deployed = sg.mean_reliability(deployed, held, y_held, sample_weight=e_held)
rel_refitted = sg.mean_reliability(refitted, held, y_held, sample_weight=e_held)
rel_extended = sg.mean_reliability(extended, held, y_held, sample_weight=e_held)
```

For a `SuperLSS` claim-size model, rebuild from the same declarations and pass
`which="log"` (or `which="crps"`, or a mean Bregman score such as `"gamma"`):

```python
from superglm import LogNormalLS, SuperLSS, s

family = LogNormalLS()
refitted_lss = SuperLSS(
    family,
    family.mean(s("age", kind="cr", k=8)),
    family.scale(s("age", kind="cr", k=6)),
).fit_reml(new_train, y_new_train)

drift_lss = sg.compare(refitted_lss, deployed_lss, held, y_held, which="log", clusters="policy")
features_lss = sg.compare(extended_lss, refitted_lss, held, y_held, which="log", clusters="policy")
```

## Worked example (simulated two-period book)

Because `freMTPL2` carries no calendar dates, this worked example uses a
**simulated** two-period motor frequency book (expected claim frequency in
claims per policy-year, weighted by policy exposure):

- **Old period:** 120,000 simulated policies.
- **New period:** 120,000 training policies and 120,000 held-out policies. Between
  periods, overall claim frequency drifts up by 10% and young drivers in
  powerful cars claim more (a `young_power` interaction missing from the old
  specification).
- Every comparison below passes `clusters="policy"` (in this single-year
  simulation each policy appears once, giving 120,000 clusters; on a real
  multi-year book, clustering by policy groups repeated renewals so the paired
  standard error and $t$ on $G - 1$ degrees of freedom are not overstated).

### Paired Poisson deviance differences on the held-out period

| Comparison | What it measures | Mean diff (per policy-year) | Cluster SE | $t$ | Clusters |
|---|---|---:|---:|---:|---:|
| `sg.compare(refitted, deployed, ...)` | **Step 1: drift** | `-0.004416` | `0.000571` | `-7.74` | `120,000` |
| `sg.compare(extended, refitted, ...)` | **Step 2: new features** | `-0.000890` | `0.000269` | `-3.31` | `120,000` |
| `sg.compare(extended, deployed, ...)` | Mixed (drift + features) | `-0.005305` | `0.000641` | `-8.28` | `120,000` |

Notice how the direct comparison (`-0.005305`, $t = -8.28$) equals the sum of
the drift step (`-0.004416`) and the feature step (`-0.000890`, matching up to
last-digit rounding). Without the refitted bridge **B**, over four fifths of
the apparent gain from the new specification would actually have been the 10%
level drift.

### Mean reliability of all three models on the same held-out rows

| Model | Steps | Outside 95% band | MCB | MCB luck line | DSC |
|---|---:|---:|---:|---:|---:|
| `deployed` (A) | `41` | `16` | `0.003290` | `0.000891` | `0.013251` |
| `refitted` (B) | `36` | `2` | `0.001471` | `0.001094` | `0.015848` |
| `new` / `extended` (C) | `38` | `0` | `0.001194` | `0.001129` | `0.016462` |

Reading `sg.mean_reliability` alongside `sg.compare` tells the full story:

- **Deployed (A)** shows severe level miscalibration (`16` of `41` steps
  outside the whole-graph band; MCB `0.003290` against luck line `0.000891`)
  because the 10% drift lifts the whole staircase above the diagonal.
- **Refitted (B)** removes most of the level miss (MCB falls from `0.003290` to
  `0.001471`, leaving `2` of `36` steps outside), but still lacks the new
  interaction.
- **New specification (C)** brings every step inside the band (`0` of `38`
  outside; MCB `0.001194` near its luck line `0.001129`) and lifts
  discrimination from `0.015848` to `0.016462`.

## How refit variants differ

In production monitoring you may compare against three refit levels for **B**:

- **`FULL_ADAPTIVE` (`clone_unfitted().fit(...)` / `.fit_reml(...)`):**
  re-derives spline knots, category levels and smoothing parameters from the new
  training rows, then refits coefficients. This is what the code above runs.
- **`REESTIMATE_LAMBDA`:** keeps the deployed model's knots and basis fixed,
  re-estimates smoothing parameters on the new rows, and refits coefficients.
- **`FROZEN_REFIT`:** keeps both the knots and the smoothing parameters fixed at
  the deployed values and refits coefficients only.

Whichever refit policy your governance process fixes for **B**, `sg.compare(B, A)`
measures what refreshing the old model under that policy recovers, and
`sg.compare(C, B)` isolates what the new features add on top.

## Say it like this

```{raw} html
<div class="sg-say">
  <p>&ldquo;Comparing the new model straight against the deployed model mixes drift with feature lift (-0.005305 per policy-year, t = -8.28); splitting at a refit of the old spec separates -0.004416 of drift (t = -7.74) from -0.000890 of real feature gain (t = -3.31).&rdquo;</p>
  <p>&ldquo;Both steps score the fitted models as they stand on the held-out period, clustered by policy so repeated policy-years are not double-counted as independent evidence.&rdquo;</p>
  <p>&ldquo;Mean reliability confirms why: the deployed model puts 16 of 41 steps outside the band from the 10% level drift, refitting drops that to 2 of 36, and adding the new feature brings all 38 steps inside while raising discrimination from 0.015848 to 0.016462.&rdquo;</p>
</div>
```

<details class="sg-deeper">
<summary>Deeper: paired decomposition and clustering</summary>

1. **Exact additivity of paired differences.** Because all three comparisons evaluate the same proper score $L(\cdot, y_i)$ on the same held-out rows and exposure weights $w_i$, the row-wise differences satisfy $L(\hat\mu_C, y_i) - L(\hat\mu_A, y_i) = [L(\hat\mu_C, y_i) - L(\hat\mu_B, y_i)] + [L(\hat\mu_B, y_i) - L(\hat\mu_A, y_i)]$ exactly, so the exposure-weighted mean differences sum identically up to display rounding.
2. **Cluster-robust standard errors (`clusters=`).** When a held-out period contains multiple rows from the same policy, fleet or calendar cohort, pass `clusters="policy"` (or an array of group labels). `sg.compare` computes the cluster-robust CV1 sandwich variance over the $G$ clusters and evaluates $t$ on $G - 1$ degrees of freedom (MacKinnon, Nielsen and Webb 2022, arXiv:2205.03285, eq. 8 and §4.2; Diebold and Mariano 1995, *JBES* 13(3)).
3. **Splitting further by segment (`by=`).** Pass `by="region"` or `by="year"` to `sg.compare` to check whether drift or feature lift is uniform across the book or concentrated in one segment or period. Add `murphy="mean"` to see which predicted-rate cut-offs drive each step.
4. **Reproducing the numbers.** Run `docs/scripts/model_checks_mean_figures.py` (`two_step_numbers`).

</details>

## Next steps

- [Read a reliability diagram](read-reliability-diagram.md)
- [Read a Murphy diagram](read-murphy-diagram.md)
- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
- [Compare models on holdout](compare-models-on-holdout.md)
