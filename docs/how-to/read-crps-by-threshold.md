# Read CRPS by threshold

One book-wide CRPS tells you which distributional model is closer to reality on
average, not *at which claim amounts* the gain sits or *where* a model's spread
and tail are miscalibrated. CRPS by threshold (`superglm.crps_by_threshold`)
plots each model's Brier score of the binary event $Y \le z$ across every
threshold $z$: the area under each curve equals the model's mean CRPS, the
difference curve adds a 95% simultaneous sup-t band, and `decompose=True` splits
every threshold into miscalibration, discrimination and uncertainty beside a
whole-curve luck line.

**What this figure shows (simulated gallery book).** Paired comparison of a
spliced expected claim size model (`Splice`: log-normal body below `25,000` with
a generalised Pareto tail above it) against a single `LogNormalLS` `SuperLSS`
whose spread varies with driver age, evaluated on 8,846 simulated held-out
claims (133 above `25,000`, largest claim 178,444) with
`superglm.crps_by_threshold`. On a log amount axis, plotting $z \times \mathrm{BS}(z)$
keeps visual areas equal to the mean CRPS. In the bottom panel, values **above
zero** mean the held-out claims prefer the splice at threshold $z$. Hover or
click any note to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/crps-by-threshold-splice.png" width="1440" height="990" alt="Two-panel CRPS by threshold diagram on 8,846 simulated held-out claims comparing a spliced log-normal plus GPD model against one age-varying log-normal: top panel shows z times Brier score at z for both models with vertical dashed line at 25,000; bottom panel shows the paired gain from the splice with a 95% whole-graph sup-t band and inner dotted 95% pointwise band.">
      <svg class="sg-marked__overlay" viewBox="0 0 1440 990" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="fine" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Whole-graph sup-t band clears zero around the threshold</strong><span class="sg-marked__tag">fine</span></div><p>The splice&#x27;s gain peaks at threshold 24,310 (z times gain 3.03). Across 17,620 to 27,064 and 30,129 to 33,541, the shaded 95% simultaneous sup-t band (critical value 3.279 across 200 thresholds) stays cleanly above zero. Overall paired CRPS drops by -2.9985 (SE 0.7349, t = -4.080).</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Each curve&#x27;s area equals that model&#x27;s mean CRPS</strong><span class="sg-marked__tag">note</span></div><p>Top panel: integrating z times Brier score over log z gives the curve area — 1750.0000 for the splice (exact mean CRPS 1750.0019, gap 1.91e-03) and 1753.0102 for the log-normal (exact 1753.0004, gap -9.86e-03). Because both curves sit almost on top of each other at full scale, read the bottom difference panel to see where they separate.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Pointwise dots peek above zero while sup-t still covers it</strong><span class="sg-marked__tag">note</span></div><p>In the body near 2,844, the inner dotted 95% pointwise band (1.96 SE) briefly clears zero while the outer shaded 95% sup-t band (3.279 SE) still straddles zero. Scanning 200 thresholds makes pointwise bands cross zero by luck; use the sup-t band for local claims, and read the overall paired CRPS t alongside it.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>The 25,000 splice threshold and tail CRPS above it</strong><span class="sg-marked__tag">note</span></div><p>The vertical dashed line marks 25,000, where the truncated log-normal body meets the generalised Pareto tail. Integrating only above 25,000 gives threshold-weighted tail CRPS: 280.0590 for the splice against 280.9443 for one log-normal (difference -0.8853, t = -3.019 across all 8,846 claims, 133 above 25,000).</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="5"><span class="sg-marked__dot" aria-hidden="true">5</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Ignore: far tail flattens to zero because large claims are rare</strong><span class="sg-marked__tag">ignore</span></div><p>Near the largest claim (178,444), both curves and their difference collapse toward zero because very few claims sit past 100k. Do not read a flat right edge as proof that the far tail is right: check threshold stability, exceedance reliability and return levels instead.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1440,
  "height": 990,
  "rings": [
    {"id": 1, "kind": "fine", "cx": 1057, "cy": 640, "rx": 72, "ry": 175, "r": 0, "bx": 1157, "by": 608},
    {"id": 2, "kind": "note", "cx": 722, "cy": 138, "rx": 134, "ry": 69, "r": 0, "bx": 884, "by": 128},
    {"id": 3, "kind": "note", "cx": 691, "cy": 755, "rx": 91, "ry": 129, "r": 0, "bx": 572, "by": 735},
    {"id": 4, "kind": "note", "cx": 1061, "cy": 221, "rx": 52, "ry": 60, "r": 0, "bx": 1141, "by": 205},
    {"id": 5, "kind": "ignore", "cx": 1326, "cy": 797, "rx": 75, "ry": 40, "r": 0, "bx": 1326, "by": 729}
  ]
}
  </script>
</div>
```

## Calibration by threshold: MCB, DSC, UNC and the luck line

Passing `decompose=True` splits each threshold's Brier score into its CORP
components — $\mathrm{BS}(z) = \mathrm{MCB}(z) - \mathrm{DSC}(z) + \mathrm{UNC}(z)$
with $\mathrm{MCB}(z), \mathrm{DSC}(z) \ge 0$ — and draws each model's
**luck line** (`luck_a`, `luck_b`), the highest miscalibration a correctly
specified model reaches by chance across the whole curve at once (39 law redraws,
each read at every threshold).

**What this figure shows (simulated gallery book, 900 thresholds).** Two
`LogNormalLS` expected claim size models on the same 8,846 held-out claims, both
with a smooth driver-age mean: one lets spread (CV) vary with driver age
(orange) and the other forces one constant spread for every age (blue). Hover or
click any note to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/crps-calibration-by-threshold.png" width="1440" height="900" alt="Calibration by threshold on 8,846 simulated held-out claims comparing MCB(z) against each model's dashed whole-curve luck line for one spread for every age (blue) versus a spread that varies with age (orange).">
      <svg class="sg-marked__overlay" viewBox="0 0 1440 900" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="problem" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Constant spread punches above its luck line</strong><span class="sg-marked__tag">problem</span></div><p>For one spread across every age (blue), MCB(z) leaves its dashed blue luck line at 110 of the 900 thresholds (from 15,618 to 111,776). Total MCB is 12.071 against a luck total of 4.954 (p = 0.025, CRPS 1756.2199, DSC 16.654, UNC 1760.803): forcing one CV across ages miscalibrates large-claim probabilities.</p></div></li>
      <li class="sg-marked__item" data-kind="fine" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Age-varying spread sits at its luck line with 0 thresholds outside</strong><span class="sg-marked__tag">fine</span></div><p>Letting spread vary with driver age (orange) cuts total MCB to 8.572 (CRPS 1753.0004, DSC 16.374, UNC 1760.803) with 0 of the 900 thresholds leaving its dashed orange luck line. Its total MCB sits right at its luck total of 7.856 (p = 0.050, the second-smallest rank 39 redraws can produce): treat it as sitting at its luck line, not cleanly below it.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Each model has its own whole-curve luck line</strong><span class="sg-marked__tag">note</span></div><p>Each dashed line redraws outcomes from that model&#x27;s own fitted law (39 redraws, each read at all 900 thresholds) and scales them to hold 95% simultaneously across every threshold. Two models with different spreads have different luck lines, so always compare a solid curve against its own dashed line.</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Ignore: MCB(z) tapers off in the sparse far tail</strong><span class="sg-marked__tag">ignore</span></div><p>Past 100k, only a few claims remain, so z times MCB(z) shrinks toward zero even when the tail family is a single log-normal. Calibration by threshold cannot clear an extreme tail on its own.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1440,
  "height": 900,
  "rings": [
    {"id": 1, "kind": "problem", "cx": 1030, "cy": 682, "rx": 76, "ry": 58, "r": 0, "bx": 926, "by": 656},
    {"id": 2, "kind": "fine", "cx": 730, "cy": 709, "rx": 123, "ry": 57, "r": 0, "bx": 579, "by": 689},
    {"id": 3, "kind": "note", "cx": 1014, "cy": 382, "rx": 93, "ry": 105, "r": 0, "bx": 893, "by": 362},
    {"id": 4, "kind": "ignore", "cx": 1319, "cy": 769, "rx": 82, "ry": 53, "r": 0, "bx": 1319, "by": 688}
  ]
}
  </script>
</div>
```

Notice the grid note for `decompose=True`: the exact CRPS (`totals[m]["crps"]`)
is independent of the threshold count, whereas `MCB` and `DSC` are integrated
from the threshold grid. The default `n_points=200` is fast for interactive
checks; passing `n_points=900` (as above) tightens the integrated MCB total.

## Spliced severity models: `Splice.scores`, tail CRPS and by-input checks

A `Splice` combines a body family below `threshold` with a generalised Pareto
tail above it, and works directly with `superglm.crps_by_threshold`,
`superglm.compare` (and `splice.compare`), and its own evaluation methods:

- **`Splice.scores(X, y, thresholds=(25_000,))`** returns a DataFrame with
  per-row `log`, `crps`, and one `twcrps_<t>` column per requested threshold.
  Passing `thresholds=(u,)` at the splice's own threshold scores the tail alone:
  on the 8,846 simulated held-out claims above, tail CRPS above `25,000` falls
  from `280.9443` (one log-normal) to `280.0590` (splice), a paired difference
  of `-0.8853` ($t = -3.019$). Right-censored claims carry only a lower bound,
  so `scores` scores them under `which=("log",)` (`-log P(Y > y)`) and refuses
  CRPS in words when any row is censored.
- **`sg.compare(splice, lognormal, X, y, which="crps")`** (or
  `splice.compare(lognormal, X, y, which="crps")`) pairs any `Splice`,
  `SuperLSS`, or `SuperGLM` row by row on exact CRPS (`-2.9985`, SE `0.7349`,
  $t = -4.080$ above) or log score (`which="log"`), with optional `by=` and
  `clusters=`.
- **`splice.residuals(X, y)` and `splice.actual_expected(X, y, covariate)`**
  check calibration by input. Quantile residuals are $\Phi^{-1}(F(y))$ (with
  censored claims randomised uniformly above their limit), and `actual_expected`
  reports the ratio of sums $\sum w y / \sum w \hat\mu$ per covariate bin or
  level with standard errors from the spliced law's total variance. Do not skip
  `actual_expected` by input: a pure-premium reliability chart on the whole book
  can pass cleanly while a missing severity covariate (such as driver age) shows
  a clear miss in `splice.actual_expected`.

## Counts: draw bars over whole numbers (`freMTPL2`)

When both models predict integer claim counts (`chart.lattice == True`, such as
Poisson or negative binomial `SuperGLM` and `NegativeBinomialLS`), each Brier
score holds from one whole number to the next, so `chart.notes` says:
*"the outcomes are counts, so each Brier score holds from one whole number to
the next: draw the curves as bars over the counts"*. The sum of the bar heights
equals the exact mean CRPS.

![CRPS by count on 135,135 held-out freMTPL2 policies comparing Poisson and negative binomial claim frequency models across counts 0 to 6](../images/model-checks/crps-by-count-fremtpl2.png)

On the 135,135 held-out `freMTPL2` policies (recounted claims, three covariates
`DrivAge`, `BonusMalus` and `Area` with `offset=log(Exposure)`), the count bars
show two practical lessons:

- **Low counts dominate CRPS while the log score feels higher counts.** Almost
  all of the mean CRPS (`0.037710` for Poisson, gap `1.7e-16`; `0.037722` for
  negative binomial with $\theta = 1$, gap `4.3e-11`) sits at `z = 0` (`0.035671`
  vs `0.0356805`) and `z = 1` (`0.0019794` vs `0.0019809`), with `z = 2` at
  `5.94e-05` vs `6.06e-05` and near zero from `z = 3` through `6`. Paired CRPS
  slightly favours Poisson (`-1.249e-05`, SE `6.119e-06`, $t = -2.04$) while the
  paired log score leans the other way (`1.331e-04`, SE `8.240e-05`, $t = 1.62$).
- **Miscalibration is a real finding about a sparse three-covariate model.**
  Both models sit above their MCB luck totals (`p = 0.025` for both: Poisson
  MCB `1.04e-04` vs luck `6.95e-05`, DSC `1.03e-03`, UNC `0.038636`, `0` thresholds
  outside; negative binomial MCB `1.11e-04` vs luck `8.53e-05`, DSC `1.02e-03`,
  UNC `0.038636`, `1` threshold outside). Read that as genuine miscalibration in a
  three-covariate frequency model on `freMTPL2`, not as noise — check
  [Read a reliability diagram](read-reliability-diagram.md) and add the missing
  rating factors.

## Where the far tail is invisible — and which charts to use instead

```{admonition} Far-tail blind spot
:class: warning

Every Brier score $\mathrm{BS}(z)$ averages over every row in the book. Out in
the far tail — where only a handful of the 133 tail claims lie near `178,444` —
both $z \times \mathrm{BS}(z)$ and $z \times \mathrm{MCB}(z)$ flatten toward
zero. A model whose 1-in-100 claim size is off by a factor of two can still tie
on CRPS, on CRPS by threshold, and even on threshold-weighted tail CRPS.
```

Never sign off an extreme quantile or a high excess layer from CRPS by threshold
alone. Pair it with the three tail-focused guides:

- **[Read a threshold stability plot](read-threshold-stability.md):** verify
  that the generalised Pareto tail starts on a stable plateau and not against
  the upper shape wall.
- **[Read an exceedance reliability diagram](read-exceedance-reliability.md):**
  check whether predicted large-loss exceedance probabilities match realised
  exceedance rates across risk cohorts.
- **[Read a return-level plot](read-return-levels.md):** inspect the implied
  1-year, 10-year and 100-year claim sizes and how wide their posterior bands
  grow where large claims are scarce.

## When `chart.notes` says the thresholds cannot resolve the law

Between adjacent thresholds, `crps_by_threshold` integrates each row's Brier
curve by treating $F_i(z)$ as linear across the cell while placing the observed
outcome step $\mathbf{1}\{y_i \le z\}$ at the exact value $y_i$. When a model's
predictive law is a **point mass** (for example an exact-fit GLM with zero
dispersion) or has a spread much narrower than the spacing between thresholds,
its CDF jumps from `0` to `1` inside one cell. Linear interpolation across that
cell then overstates the curve's area relative to the exact CRPS (which may be
near zero), and `chart.notes` warns:

> *the thresholds cannot resolve model a's law: on some rows it rises more
> steeply than they are spaced (a point mass, or a spread far below their
> spacing), so the curve's area is not the model's CRPS, and the split's totals
> can carry the grid's error too. Each threshold's Brier score is exact; to draw
> the curve between them, pass thresholds= spaced finer than the law's spread*

What that note tells you:

- **What is still exact:** `brier_a[j]` (and `brier_b[j]`) at every threshold
  $z_j$, `difference[j]` and its sup-t band, and the exact mean CRPS in
  `chart.totals[m]["crps"]`.
- **What is distorted:** the drawn curve's integrated `area` (and, under
  `decompose=True`, the integrated `mcb`/`dsc` totals, which can even drift
  slightly negative on an unresolved grid).
- **What to do:** pass explicit `thresholds=` spaced finer than the model's
  spread around the region of interest — or, if the model really is an exact
  point mass with zero spread, use `sg.compare(..., which="crps")` or a mean
  score instead of a threshold curve. (When a resolvable law simply has a
  slightly coarse grid, `chart.notes` instead reports the exact percentage
  missed: *"misses X% of its CRPS on these thresholds"*, and under
  `decompose=True` adds that the split's totals can carry the grid's error too, since the
  `mcb` total can then fall below 0.)

## Six shapes you will see

Top row: paired gain curves `z * -(brier_a - brier_b)` where **above zero**
prefers model `a` (shaded 95% simultaneous **sup-t** band, dotted 95% pointwise
band). Bottom row: calibration by threshold `z * MCB(z)` against its dashed
luck line, and count bars.

```{raw} html
<div class="sg-shapes">
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Gain curve above zero with sup-t band clear of zero"><polygon points="22.5,112.0 34.0,111.5 46.0,110.5 58.0,108.5 70.0,105.0 82.0,98.0 94.0,87.0 106.0,72.0 118.0,54.0 130.0,37.0 142.0,27.0 154.0,32.0 166.0,49.0 178.0,71.0 190.0,91.0 202.0,104.0 217.5,111.0 217.5,127.0 202.0,124.0 190.0,118.0 178.0,108.0 166.0,95.0 154.0,83.0 142.0,79.0 130.0,85.0 118.0,96.0 106.0,108.0 94.0,117.0 82.0,122.0 70.0,125.0 58.0,126.0 46.0,126.5 34.0,126.8 22.5,127.0" fill="#DCE6F5"/><line x1="14.0" y1="119.5" x2="226.0" y2="119.5" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 3"/><path d="M22.5,119.5 L34.0,119.2 L46.0,118.5 L58.0,117.2 L70.0,115.0 L82.0,110.0 L94.0,102.0 L106.0,90.0 L118.0,75.0 L130.0,61.0 L142.0,53.0 L154.0,57.5 L166.0,72.0 L178.0,89.5 L190.0,104.5 L202.0,114.0 L217.5,119.0" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Gain curve above zero, sup-t clears zero</h3><p>Model a beats model b cleanly in that claim-amount range, beyond simultaneous sampling luck.</p><p class="sg-shape__do">Confirm the winning range matches your change (e.g. a tail splice) and check paired CRPS.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Gain curve crosses zero between body and tail"><polygon points="22.5,72.0 34.0,64.0 46.0,52.0 58.0,39.0 70.0,32.0 82.0,35.0 94.0,47.0 106.0,64.0 118.0,82.0 130.0,96.0 142.0,106.0 154.0,110.0 166.0,107.0 178.0,98.0 190.0,88.0 202.0,80.0 217.5,76.0 217.5,93.0 202.0,98.0 190.0,108.0 178.0,122.0 166.0,136.0 154.0,142.0 142.0,138.0 130.0,126.0 118.0,108.0 106.0,90.0 94.0,74.0 82.0,64.0 70.0,61.0 58.0,68.0 46.0,79.0 34.0,88.0 22.5,93.0" fill="#DCE6F5"/><line x1="14.0" y1="84.5" x2="226.0" y2="84.5" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 3"/><path d="M22.5,82.5 L34.0,76.0 L46.0,65.5 L58.0,53.5 L70.0,46.5 L82.0,49.5 L94.0,60.5 L106.0,77.0 L118.0,95.0 L130.0,111.0 L142.0,122.0 L154.0,126.0 L166.0,121.5 L178.0,110.0 L190.0,98.0 L202.0,89.0 L217.5,84.5" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Crosses zero across amounts</h3><p>One model wins in the body while the other wins in the tail, so the book-wide CRPS hides a trade-off.</p><p class="sg-shape__do">Score the tail directly with thresholds=(u,) or consider a Splice.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Pointwise band clears zero while sup-t band still covers zero"><polygon points="22.5,82.0 38.0,79.0 54.0,73.0 70.0,63.0 86.0,53.0 102.0,48.0 118.0,52.0 134.0,62.0 150.0,72.0 166.0,78.0 182.0,81.0 198.0,82.0 217.5,82.5 217.5,112.5 198.0,113.0 182.0,114.0 166.0,116.0 150.0,118.0 134.0,116.0 118.0,112.0 102.0,109.0 86.0,112.0 70.0,116.0 54.0,117.0 38.0,115.0 22.5,113.0" fill="#DCE6F5"/><line x1="14.0" y1="97.5" x2="226.0" y2="97.5" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 3"/><path d="M22.5,91.0 L38.0,88.5 L54.0,84.0 L70.0,76.0 L86.0,67.0 L102.0,63.0 L118.0,66.5 L134.0,75.0 L150.0,83.5 L166.0,88.0 L182.0,90.0 L198.0,91.0 L217.5,91.5" fill="none" stroke="#6A95CB" stroke-width="1.1" stroke-dasharray="3 3"/><path d="M22.5,104.0 L38.0,104.5 L54.0,104.0 L70.0,101.0 L86.0,94.0 L102.0,91.0 L118.0,94.5 L134.0,101.0 L150.0,105.0 L166.0,105.5 L182.0,105.0 L198.0,104.5 L217.5,104.0" fill="none" stroke="#6A95CB" stroke-width="1.1" stroke-dasharray="3 3"/><path d="M22.5,97.5 L38.0,96.5 L54.0,94.0 L70.0,88.5 L86.0,80.5 L102.0,77.0 L118.0,80.5 L134.0,88.0 L150.0,94.2 L166.0,96.8 L182.0,97.5 L198.0,97.8 L217.5,97.8" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Pointwise clears zero, sup-t does not</h3><p>Pointwise 95% bands cross zero by luck across 200 thresholds; yet a diffuse gain can still have a large overall t.</p><p class="sg-shape__do">Trust the sup-t band for local claims, and read paired CRPS t beside it.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="MCB curve punches above its dashed luck line"><polygon points="22.5,151.0 42.0,145.0 62.0,132.0 82.0,115.0 102.0,103.0 122.0,92.0 142.0,74.0 162.0,68.0 182.0,96.0 202.0,134.0 217.5,148.0 217.5,151.0" fill="#FDE2DE"/><path d="M22.5,148.0 L42.0,137.0 L62.0,116.0 L82.0,94.0 L102.0,82.0 L122.0,102.0 L142.0,114.0 L162.0,112.0 L182.0,122.0 L202.0,142.0 L217.5,149.0" fill="none" stroke="#6B7280" stroke-width="1.4" stroke-dasharray="4 3"/><path d="M22.5,151.0 L42.0,145.0 L62.0,132.0 L82.0,115.0 L102.0,103.0 L122.0,92.0 L142.0,74.0 L162.0,68.0 L182.0,96.0 L202.0,134.0 L217.5,148.0" fill="none" stroke="#D6402B" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>MCB(z) punches above its luck line</h3><p>Real distributional miscalibration at those amounts — for example one constant spread missing age-varying CV.</p><p class="sg-shape__do">Add the missing covariate to scale/CV or switch body or tail family.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="MCB curve stays below its dashed luck line everywhere"><polygon points="22.5,151.0 42.0,146.0 62.0,138.0 82.0,126.0 102.0,118.0 122.0,124.0 142.0,115.0 162.0,120.0 182.0,135.0 202.0,146.0 217.5,150.0 217.5,151.0" fill="#DCE6F5"/><path d="M22.5,147.0 L42.0,132.0 L62.0,106.0 L82.0,78.0 L102.0,66.0 L122.0,56.0 L142.0,36.0 L162.0,44.0 L182.0,84.0 L202.0,120.0 L217.5,138.0" fill="none" stroke="#6B7280" stroke-width="1.4" stroke-dasharray="4 3"/><path d="M22.5,151.0 L42.0,146.0 L62.0,138.0 L82.0,126.0 L102.0,118.0 L122.0,124.0 L142.0,115.0 L162.0,120.0 L182.0,135.0 L202.0,146.0 L217.5,150.0" fill="none" stroke="#2E5AAC" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>MCB(z) stays below its luck line</h3><p>No threshold shows miscalibration beyond luck. Still check mcb_p and whether total MCB sits near its luck total.</p><p class="sg-shape__do">Compare DSC and paired CRPS: calibrated is not the same as sharp.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Bars over whole numbers for count outcomes"><rect x="28" y="28" width="22" height="123" fill="#DCE6F5" stroke="#2E5AAC" stroke-width="1.5"/><rect x="50" y="30" width="22" height="121" fill="#FDE3BD" stroke="#F08C00" stroke-width="1.5"/><rect x="86" y="116" width="22" height="35" fill="#DCE6F5" stroke="#2E5AAC" stroke-width="1.5"/><rect x="108" y="117" width="22" height="34" fill="#FDE3BD" stroke="#F08C00" stroke-width="1.5"/><rect x="144" y="143" width="22" height="8" fill="#DCE6F5" stroke="#2E5AAC" stroke-width="1.5"/><rect x="166" y="143" width="22" height="8" fill="#FDE3BD" stroke="#F08C00" stroke-width="1.5"/><rect x="200" y="149" width="14" height="2" fill="#DCE6F5" stroke="#2E5AAC" stroke-width="1.2"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Bars over whole numbers (counts)</h3><p>For count models (lattice=True), each Brier score holds from one integer to the next and the bars sum to mean CRPS.</p><p class="sg-shape__do">Read z = 0, 1, 2 for CRPS and pair with log score for rare high counts.</p></div>
</div>
```

## How to draw it

`superglm.crps_by_threshold` works on any fitted `SuperGLM` (Gaussian, Gamma,
Tweedie, Poisson, negative binomial or binomial), any scalar `SuperLSS`, or a
`Splice` on the same held-out rows. Pass `clusters=` when policies repeat across
years, `decompose=True` for `MCB(z)`/`DSC(z)`/`UNC(z)` and luck lines, and
`Splice.scores`/`residuals`/`actual_expected` to inspect spliced models.

```python
import superglm as sg

# 1. CRPS by threshold: splice against one log-normal
chart = sg.crps_by_threshold(splice, X_held, y_held, b=lognormal)
z = chart.z[1:]
gain = -chart.difference[1:]              # above zero: splice wins at z
half = chart.sup_t * chart.difference_se[1:]
print(chart.totals["a"]["crps"], chart.totals["a"]["area"], chart.totals["a"]["gap"])
print(chart.notes)

# 2. Calibration split by threshold (MCB, DSC, UNC and luck line)
split = sg.crps_by_threshold(
    moving_spread, X_held, y_held, b=constant_spread, decompose=True, n_points=900
)
print(split.totals["a"]["mcb"], split.totals["a"]["mcb_luck"], split.totals["a"]["outside"])
print(split.totals["b"]["mcb"], split.totals["b"]["mcb_luck"], split.totals["b"]["outside"])

# 3. Splice scores, tail CRPS, paired comparison, residuals, and A/E by input
scores = splice.scores(X_held, y_held, thresholds=(25_000.0,))
paired = sg.compare(splice, lognormal, X_held, y_held, which="crps")
resid = splice.residuals(X_held, y_held)
ae_age = splice.actual_expected(X_held, y_held, "driver_age")
```

## In the editor

The browser editor draws the same curves for a SuperLSS model in its **Assess** tab (see
[Edit a model in the browser](../tutorials/edit-a-model-in-the-browser.md#calibration-by-threshold)).
There are two views, and each is computed only when you open it, because it reads every row at 200
thresholds (or at each count). After an edit, each keeps its earlier result until you press
**Update**.

- **Calibration by threshold** (under **Calibration**, added from **+**) is
  `crps_by_threshold(model, ..., decompose=True)` for the current model, on the validation rows
  when you supplied them, else the training rows. It answers: *at which values are the model's
  chances off by more than luck?* It reads `MCB(z)` two ways, chosen in the view's header:
  - **Against the luck line**, where the view opens, draws `MCB(z)` divided by `luck_a` on a log
    axis, so the luck line is flat at 1. Each threshold is judged on its own chance, as a scaled
    global envelope judges each point of a curve (Myllymäki et al. 2017).
  - **Where the score is lost** draws $z \times \mathrm{MCB}(z)$ beside the luck line, as this
    page's charts do. Its area is the score's `mcb` total, so it shows where the total comes from.

  The two readings answer different questions. Small values carry little of the CRPS, so a miss
  among them barely shows when you read the score, even when it is far beyond luck. On public
  freMTPL2 severity data (26,444 claims), the threshold at 300 is about 8 times its luck line, yet
  draws at 1.4 on a scale of 100 under **Where the score is lost**. The largest miss, about 85 times
  its luck line, sits at the point masses from 1,128 to 1,204, where many claims share one amount:
  the "narrow spike" shape.
- **Edit against fit**'s **By threshold** mode (under **Compare**) is
  `crps_by_threshold(current, ..., b=original)` beside `sg.compare(current, original, ..., which="crps")`. It
  answers: *at which values do these rows prefer the current model's chances, or the original's?* The top panel is
  each model's Brier curve; the bottom is original minus current with the sup-t band and each threshold's
  own band, so above zero these rows prefer the current model. The CRPS gap, its `±` and $t$ come from
  `compare`'s row scores, not from the curves' areas.

How the **Calibration by threshold** card relates to the library's `totals["a"]`:

| In the editor | From the library |
|---|---|
| The orange flag | `outside` above 0: some threshold's `MCB(z)` is above `luck_a` |
| "Above the luck line in 2 stretches from 3.8 to 23,516, a range holding 99% of rows" | The editor's own reading of the same thresholds: the lowest and highest with `mcb_a > luck_a`, how many runs of neighbouring thresholds they make, and the share of rows whose values lie between the two, gaps included. The library does not report this. |
| The card's note, "MCB on the thresholds … against luck … · p …" | `mcb_on_thresholds` against `mcb_luck`, with `mcb_p` |
| Under the chart: MCB, DSC, UNC and CRPS on the thresholds | `mcb`, `dsc`, `unc` and `area`, with `mcb - dsc + unc = area` |
| Under the chart: CRPS from the row scores | `crps` |

The card names a range rather than a count of thresholds because the grid runs far past the data:
"12 of 200 thresholds" would be diluted by thresholds no row comes near. The editor calls the
library with its defaults, 200 thresholds and 39 redraws at a 5% level, so on the training rows its
numbers match a call you make yourself with the default seed. On validation rows its luck line also
allows for the uncertainty in the fitted parameters: each redraw comes from a different draw of the
fit's posterior, passed to the library through `samplers=`, and `luck_source` reads `"supplied"`.
Where those rows each stand for several (frequency weights other than 1), or the posterior cannot
be drawn, the editor keeps the model's own law, and the split line above the chart says so.

## Say it like this

```{raw} html
<div class="sg-say">
  <p>&ldquo;Each point along the bottom is a claim-amount threshold z, and the area under each curve is that model&#x27;s exact mean CRPS — 1750.0019 for the splice against 1753.0004 for one log-normal.&rdquo;</p>
  <p>&ldquo;The splice wins cleanly around the 25,000 threshold: the 95% simultaneous sup-t band clears zero from 17,620 to 27,064 and 30,129 to 33,541, lowering overall CRPS by -2.9985 (t = -4.080) and tail CRPS above 25,000 by -0.8853 (t = -3.019).&rdquo;</p>
  <p>&ldquo;On calibration by threshold, forcing one spread for every age puts MCB at 12.071 against a luck total of 4.954 (p = 0.025, 110 of 900 thresholds outside); letting spread vary with age brings 0 of 900 thresholds outside and places MCB at 8.572, right at its luck line of 7.856 (p = 0.050).&rdquo;</p>
  <p>&ldquo;Past 100k the curves flatten toward zero because large claims are rare — CRPS by threshold cannot clear the far tail, so we check threshold stability, exceedance reliability and return levels beside it.&rdquo;</p>
</div>
```

<details class="sg-deeper">
<summary>Deeper: how it is built</summary>

1. **CRPS as an integral of Brier scores.** For any forecast CDF $F$ with a finite mean and realised outcome $y$, $\mathrm{CRPS}(F, y) = \int_{-\infty}^{\infty} (F(z) - \mathbf{1}\{y \le z\})^2 \, dz$ (Gneiting and Raftery 2007; Gneiting and Ranjan 2011; Arnold, Walz, Ziegel and Gneiting 2024, eqs. 6 and 14). Averaging across rows gives $\mathrm{CRPS} = \int \mathrm{BS}(z)\,dz$. On a logarithmic amount axis ($d(\log z) = dz / z$), plotting $z \cdot \mathrm{BS}(z)$ against $\log z$ preserves visual areas exactly.
2. **Exact cell rule, curve area and counts.** For continuous amounts, `crps_by_threshold` evaluates each row's $F_i(z)$ on the threshold grid (by default `0` plus 199 geometrically spaced thresholds extending until omitted ends are below $10^{-7}$ of CRPS), integrates each cell treating $F_i$ as linear while placing the outcome step $\mathbf{1}\{y_i \le z\}$ at the exact $y_i$, and compares that curve `area` against each model's exact mean `crps` (`gap = crps - area`). For integer counts (`lattice=True`), thresholds are the whole numbers and each Brier score is constant on $[k, k+1)$, so the bars sum directly to the CRPS.
3. **Simultaneous sup-t difference band.** The difference $\mathrm{BS}_a(z) - \mathrm{BS}_b(z)$ carries an HC1 (or cluster-robust CV1 with `clusters=`) covariance matrix $\hat V$ across all thresholds, and `sup_t` is the 95% quantile of $\max_j |Z_j| / \sqrt{\hat V_{jj}}$ for $Z \sim \mathcal{N}(0, \hat V)$ (Montiel Olea and Plagborg-Møller 2019).
4. **Threshold-wise CORP split and whole-curve luck line.** With `decompose=True`, each threshold runs CORP isotonic recalibration of the indicators $\mathbf{1}\{y_i \le z\}$ on $F_i(z)$ (Dimitriadis, Gneiting and Jordan 2021; secondary tie treatment, de Leeuw, Hornik and Mair 2009; modified PAVA, Henzi, Mösching and Dümbgen 2022), giving $\mathrm{BS}(z) = \mathrm{MCB}(z) - \mathrm{DSC}(z) + \mathrm{UNC}(z)$ with $\mathrm{MCB}(z), \mathrm{DSC}(z) \ge 0$ (Arnold et al. 2024, eq. 16, Proposition 2.1). Isotonic distributional regression (IDR, their §3.2) is not used because predictive laws with varying spreads cross. Totals are integrated cell by cell from per-row differences with compensated summation so `mcb - dsc + unc = area` holds to rounding. The luck line redraws synthetic outcomes from each model's own law via one shared uniform per row (for frequency weights, each row's count of its outcomes, kept as the least outcome still to come and a binomial count of the others once a threshold reaches it, never expanding weights into rows; Gneiting and Resin 2023, Appendix B), reads every redraw's MCB at every threshold the chart reports, so a law that rises between two thresholds is not joined over, and scales them to a one-sided simultaneous 95% global envelope (Myllymäki et al. 2017) with Barnard's (1963) Monte Carlo rank `mcb_p`.
5. **Splice CRPS and tail CRPS.** `Splice.scores` splits the CRPS at threshold $u$ into the truncated body's quantile integral (Laio and Tamea 2007; 8 probit panels × 12 Gauss–Legendre nodes), the atom term at $u$, and the closed-form generalised Pareto tail term with point mass (Friederichs and Thorarinsdottir 2012; Jordan, Krüger and Lerch 2019, Appendix A). Threshold-weighted CRPS above $r$ uses the chaining identity of Allen, Ginsbourger and Ziegel (2023), reducing to shifted GPD threshold stability for $r \ge u$.
6. **Sources.** Gneiting, T., and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378; Gneiting, T., and Ranjan, R. (2011). Comparing density forecasts using threshold- and quantile-weighted scoring rules. *JBES*, 29(3), 411–422; Arnold, S., Walz, E.-M., Ziegel, J., and Gneiting, T. (2024). Decompositions of the continuous ranked probability score. *Electronic Journal of Statistics*, 18(2), 4992–5044; Dimitriadis, T., Gneiting, T., and Jordan, A. I. (2021). Stable reliability diagrams for probabilistic classifiers. *PNAS*, 118(8); Gneiting, T., and Resin, J. (2023). Regression diagnostics meets forecast evaluation. *EJS*, 17(2), 3226–3286; Myllymäki, M., et al. (2017). Global envelope tests for spatial processes. *JRSS-B*, 79(2), 381–404; Montiel Olea, J. L., and Plagborg-Møller, M. (2019). Simultaneous confidence bands. *JAE*, 34(1), 1–17; Laio, F., and Tamea, S. (2007). Verification tools for probabilistic forecasts of continuous hydrological variables. *HESS*, 11, 1267–1277; Friederichs, P., and Thorarinsdottir, T. L. (2012). Forecast verification for extreme value distributions. *Environmetrics*, 23(7), 579–594; Jordan, A., Krüger, F., and Lerch, S. (2019). Evaluating probabilistic forecasts with scoringRules. *JSS*, 90(12); Allen, S., Ginsbourger, D., and Ziegel, J. (2023). Evaluating forecasts for high-impact events using transformed kernel scores (arXiv:2202.12732).
7. **Reproducing the numbers.** Run `docs/scripts/model_checks_threshold_figures.py`.

</details>

## Next steps

- [Read a reliability diagram](read-reliability-diagram.md)
- [Read a Murphy diagram](read-murphy-diagram.md)
- [Read a threshold stability plot](read-threshold-stability.md)
- [Read an exceedance reliability diagram](read-exceedance-reliability.md)
- [Read a return-level plot](read-return-levels.md)
- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
- [Checking and explaining a distributional fit](check-a-distributional-fit.md#5-how-do-candidates-compare)
