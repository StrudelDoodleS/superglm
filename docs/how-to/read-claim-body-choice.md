# Read claim-body choice

In a spliced severity model, the generalised Pareto tail handles claims above
the threshold $u$, while a parametric body family handles the bulk of expected
claim sizes at or below $u$. Choosing that body family calls for two checks: a
**held-out log-score ladder** (`superglm.score_ladder`) that ranks non-nested
truncated `SuperLSS` bodies on unseen claims, and the **generalized gamma map**
(`superglm.gg_map`) that places a fitted `GeneralizedGammaLSS` beside its named
special cases (log-normal, Weibull and gamma).

**What this figure shows (simulated gallery book).** Six candidate `SuperLSS`
claim-size bodies fitted by REML to `8,000` simulated training claims cut at
`25,000` (`truncation=(None, 25_000)`) — each with its centre and spread (or
tail) smooth in driver age — and ranked on `8,000` held-out claims under the
same truncation with `superglm.score_ladder`. The simulated book's true body is
a truncated log-normal whose median and spread fall with driver age. Each dot
shows the rung's held-out log-score gap to the best body (lower is better), with
its paired 95% interval; orange dots tie with the best (interval reaches zero).
Hover or click any note to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/body_ladder.png" width="1440" height="810" alt="Held-out truncated log-score ladder across six candidate claim-size bodies on 8,000 simulated held-out claims cut at 25,000: Log-normal, Generalized gamma and Two-piece log-normal tie at zero (orange), Log-logistic sits slightly behind at +0.00747, and Gamma (+0.05386) and Lomax (+0.08457) sit far to the right.">
      <svg class="sg-marked__overlay" viewBox="0 0 1440 810" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="fine" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Three-way tie at zero: log-normal, generalized gamma and two-piece</strong><span class="sg-marked__tag">fine</span></div><p>Log-normal leads with mean log score 8.69396 (EDF 10.79). Generalized gamma (8.69399, gap +0.00003, 95% interval -0.00017 to +0.00022, t = 0.28, 0.00% less likely, EDF 11.78) and two-piece log-normal (8.69400, gap +0.00004, 95% interval -0.00024 to +0.00032, t = 0.29, 0.00% less likely, EDF 11.73) both reach zero. All three converged; on held-out claims the extra shape or skew parameter adds nothing, so prefer the simpler log-normal.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Exact true law sits inside the tie (simulated book)</strong><span class="sg-marked__tag">note</span></div><p>Because this book is simulated, we know the closed-form truncated log-normal truth: it scores 8.69390, a gap of -0.00006 per claim (SE 0.00041, 95% interval -0.00086 to +0.00074) to the fitted log-normal. At 8,000 held-out claims, the fitted body cannot be told apart from the exact truth.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Small but real separation: log-logistic</strong><span class="sg-marked__tag">note</span></div><p>Log-logistic (mean score 8.70143, EDF 9.97, converged) sits +0.00747 behind the log-normal (SE 0.00114, 95% interval +0.00522 to +0.00971, t = 6.52). Each held-out claim is 0.74% less likely under it (1 - exp(-0.00747)) than under the log-normal on the geometric mean — measurably worse, though much closer than gamma or Lomax.</p></div></li>
      <li class="sg-marked__item" data-kind="problem" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Clear body misfit: gamma loses 5.24% likelihood per claim</strong><span class="sg-marked__tag">problem</span></div><p>Gamma (mean score 8.74782, EDF 11.06, converged) sits +0.05386 behind the log-normal (SE 0.00378, 95% interval +0.04645 to +0.06127, t = 14.24). A held-out claim is 5.24% less likely under gamma (1 - exp(-0.05386), relative likelihood 0.94757): choosing gamma as the body below 25,000 is a clear misfit.</p></div></li>
      <li class="sg-marked__item" data-kind="problem" data-ring-id="5"><span class="sg-marked__dot" aria-hidden="true">5</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Worst body misfit: Lomax (Pareto II)</strong><span class="sg-marked__tag">problem</span></div><p>Lomax (mean score 8.77853, EDF 5.89, converged) trails by +0.08457 per claim (SE 0.00323, 95% interval +0.07824 to +0.09089, t = 26.20), making each held-out claim 8.11% less likely (relative likelihood 0.91891). Its tail smooth flattens to a near-constant (EDF 5.89) and misses the hump-shaped claim-size body.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1440,
  "height": 810,
  "rings": [
    {"id": 1, "kind": "fine", "cx": 377, "cy": 279, "rx": 33, "ry": 113, "r": 0, "bx": 442, "by": 279},
    {"id": 2, "kind": "note", "cx": 432, "cy": 124, "rx": 72, "ry": 23, "r": 0, "bx": 534, "by": 124},
    {"id": 3, "kind": "note", "cx": 452, "cy": 459, "rx": 39, "ry": 26, "r": 0, "bx": 521, "by": 459},
    {"id": 4, "kind": "problem", "cx": 919, "cy": 549, "rx": 89, "ry": 28, "r": 0, "bx": 919, "by": 493},
    {"id": 5, "kind": "problem", "cx": 1228, "cy": 638, "rx": 78, "ry": 28, "r": 0, "bx": 1228, "by": 582}
  ]
}
  </script>
</div>
```

## Reading "less likely per claim" and comparing two bounded bodies

A log-score gap $d = \overline{S}_{\text{rung}} - \overline{S}_{\text{best}}$
is an average difference of negative log densities per claim. Exponentiating
gives the geometric-mean likelihood ratio:

- **Relative likelihood:** `rung.relative_likelihood` $= \exp(-d)$. For gamma
  above ($d = +0.05386$), $\exp(-0.05386) = 0.94757$: a held-out claim is
  about `0.94757` times as likely under gamma as under the log-normal.
- **Percent less likely:** `rung.less_likely` $= 1 - \exp(-d)$. For gamma,
  $1 - \exp(-0.05386) = 5.24\%$. Do **not** use $\exp(d) - 1$: that measures
  how much *more* likely a claim is under the best body, not how much *less*
  likely it is under the runner-up.

To compare just two fitted `SuperLSS` bodies on truncated or right-/left-censored
rows — including by segment (`by=`) or with cluster-robust standard errors
(`clusters=`) — call either `superglm.compare` or `SuperLSS.compare` with
`truncation=` and `censored=`:

- **One bounded log-score route:** `sg.compare(gamma_fit, lognormal_fit, X, y, truncation=(None, 25_000))`
  and `gamma_fit.compare(lognormal_fit, X, y, truncation=(None, 25_000))` return
  the exact same paired comparison (`score="log"`, `mean_diff = +0.05386`, SE
  `0.00378`, `t = 14.24`, `n = 8,000`), matching the ladder's gamma rung to
  rounding.
- **Defaults and refusals on bounded rows:** whenever real bounds are passed
  (a `truncation=` window with a finite side, or `censored=` flags that censor a
  row), `sg.compare` defaults `which` to `"log"`. CRPS, scores for the mean, `murphy=`,
  `murphy_quantile=`, `exposure=` and non-`SuperLSS` models (including `Splice`)
  are refused with a plain message because only the `SuperLSS` log score reads
  truncation and censoring bounds.
- **Bounds belong to the rows:** pass `truncation=(None, None)` (or
  `(-inf, inf)`, or `censored=False`) if you want to score complete rows with a
  model fitted on bounded rows (no warning); every route then reads them as
  complete, as `SuperLSS.scores` does. Passing `truncation=(0, None)` has the same
  effect for two positive-support laws (which assign no probability at or below 0),
  once every outcome lies inside the bounds. If you
  omit both `truncation=` and `censored=` on a bounded fit, `score_ladder`
  **refuses** rather than scoring silently as complete, while `sg.compare` and
  `SuperLSS.compare` emit a warning naming `truncation=` and `censored=` and
  read the rows as complete.

## The generalized gamma map (`superglm.gg_map`)

The generalized gamma (`GeneralizedGammaLSS`) nests three two-parameter claim
bodies as lines on its $(\sigma, Q)$ plane. In Prentice's (1974)
parametrisation — the coordinates `GeneralizedGammaLSS` uses in both its
default mean form and its location form — $\log Y = \mu + \sigma W$ with
$W = \log(Q^2 G) / Q$ and $G \sim \mathrm{Gamma}(Q^{-2})$:

- $\sigma$ is the `scale` parameter (on the link $\log(\sigma - 0.01)$, where
  `scale_floor` defaults to `0.01`);
- $Q$ is the `shape` parameter (identity link);
- the default mean form replaces $\mu$ by $\mathbb{E}[Y]$ on a log link;
- the named special cases are **$Q = 0$ (log-normal)**, **$Q = 1$ (Weibull)**
  and **$Q = \sigma$ (gamma)**;
- the expected claim size is infinite for **$Q \le -1/\sigma$** (shaded on the
  map).

**What this figure shows (simulated gallery book).** `superglm.gg_map(fits["gg"])`
evaluated on the `8,000` training claims (the default when `X` is omitted). The
blue line spans the `67` distinct driver ages (`sigma` from `0.862` for older
drivers to `1.188` at age 18) at constant `Q = -0.0249`, with the vertical blue
bar showing Q's 95% Wald interval (`-0.084` to `0.035`). Hover or click any note
to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/gg_map.png" width="1440" height="960" alt="Generalized gamma map on the (sigma, Q) plane over 8,000 simulated training claims: the fitted blue bar spans sigma 0.862 to 1.188 at Q = -0.0249 with its 95% Wald interval (-0.084 to 0.035) landing squarely on the log-normal line (Q = 0), far from the Weibull (Q = 1) and gamma (Q = sigma) lines and far above the shaded no-finite-mean region.">
      <svg class="sg-marked__overlay" viewBox="0 0 1440 960" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="fine" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Fit lands squarely on the log-normal line (Q = 0)</strong><span class="sg-marked__tag">fine</span></div><p>Across all 67 driver ages (sigma running from 0.862 for older drivers to 1.188 at age 18), the constant shape is Q = -0.0249 with a 95% Wald interval of -0.084 to 0.035. The log-normal line (Q = 0) sits 0.82 standard errors away (|z| = 0.82) and lies inside the 95% interval at all 8,000 of 8,000 training rows.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Weibull line (Q = 1) sits far above the fit</strong><span class="sg-marked__tag">note</span></div><p>The horizontal Q = 1 line is 33.71 standard errors away (|z| = 33.71) and lies inside Q&#x27;s 95% interval at 0 of 8,000 rows. A Weibull claim-size body is ruled out across every age.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Gamma line (Q = sigma) misses at every age — read as pointwise</strong><span class="sg-marked__tag">note</span></div><p>Along the diagonal Q = sigma, the Wald distance |z| runs from 12.65 to 28.40 (using the delta method with the sigma-Q covariance), with 0 of 8,000 rows inside the 95% interval. Because sigma varies with age while Q is constant, gamma is not nested in this GG fit (Q would have to track sigma across ages): read its z as a pointwise check at each age, and use the ladder&#x27;s gamma gap (+0.05386, t = 14.24) for the non-nested comparison.</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Ignore: empty shaded region where the mean is infinite</strong><span class="sg-marked__tag">ignore</span></div><p>Below Q = -1/sigma (grey corner), the generalized gamma has no finite expected claim size; the default mean form of GeneralizedGammaLSS rejects that region. Because our fit sits near Q = 0, far above the boundary, the shading is only a reference edge here.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1440,
  "height": 960,
  "rings": [
    {"id": 1, "kind": "fine", "cx": 895, "cy": 506, "rx": 190, "ry": 31, "r": 0, "bx": 895, "by": 567},
    {"id": 2, "kind": "note", "cx": 288, "cy": 199, "rx": 130, "ry": 31, "r": 0, "bx": 448, "by": 199},
    {"id": 3, "kind": "note", "cx": 1091, "cy": 141, "rx": 196, "ry": 60, "r": 0, "bx": 865, "by": 141},
    {"id": 4, "kind": "ignore", "cx": 1228, "cy": 792, "rx": 141, "ry": 54, "r": 0, "bx": 1057, "by": 792}
  ]
}
  </script>
</div>
```

## What the body ladder cannot tell you

```{admonition} Relative ranking and far-tail blind spot
:class: warning

1. **A body far from every rung.** `score_ladder` is strictly relative: the best
   of six wrong bodies still sits at gap `0`. If your claim-size body is
   bimodal, has a strong omitted covariate in spread, or lies outside every
   candidate family, the winner on the ladder can still fail residual checks.
   Always inspect the winning body's truncated quantile residuals, worm plot and
   PIT histogram (`model.plot_diagnostics(X, y, truncation=...)` and
   `model.check(X, y, covariate, truncation=...)`).
2. **The far tail.** A body ladder under `truncation=(None, u)` sees **zero**
   claims above `u`, and even an untruncated log score averages over every row
   so rare large claims carry tiny weight. Never choose a tail family or sign
   off an extreme quantile from a body ladder.
```

Pair the body ladder with the tail and threshold-specific guides once you move
above the splice threshold:

- **[Read a threshold stability plot](read-threshold-stability.md):** verify
  that the generalised Pareto tail starts on a stable plateau above the body.
- **[Read an exceedance reliability diagram](read-exceedance-reliability.md):**
  check whether predicted large-loss exceedance probabilities match realised
  exceedance rates.
- **[Read a return-level plot](read-return-levels.md):** check implied 1-year,
  10-year and 100-year claim sizes and how wide their posterior bands grow.
- **[Read CRPS by threshold](read-crps-by-threshold.md):** see at which claim
  amounts a spliced model beats a single claim-size body across both body and
  tail.

## Six shapes you will see

Top row: patterns on `score_ladder` (gap to the best body, orange when the 95%
interval reaches zero). Bottom row: patterns on `gg_map` on the $(\sigma, Q)$
plane.

```{raw} html
<div class="sg-shapes">
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Score ladder with three tied bodies at zero and worse bodies to the right"><line x1="58" y1="16" x2="58" y2="148" stroke="#9CA3AF" stroke-width="1.2" stroke-dasharray="4 3"/><line x1="52" y1="32" x2="64" y2="32" stroke="#F47230" stroke-width="2.4"/><circle cx="58" cy="32" r="5" fill="#F47230" stroke="#FFFFFF" stroke-width="1.2"/><line x1="53" y1="58" x2="66" y2="58" stroke="#F47230" stroke-width="2.4"/><circle cx="60" cy="58" r="5" fill="#F47230" stroke="#FFFFFF" stroke-width="1.2"/><line x1="54" y1="84" x2="68" y2="84" stroke="#F47230" stroke-width="2.4"/><circle cx="61" cy="84" r="5" fill="#F47230" stroke="#FFFFFF" stroke-width="1.2"/><line x1="126" y1="110" x2="162" y2="110" stroke="#15171C" stroke-width="2.2"/><circle cx="144" cy="110" r="5" fill="#15171C" stroke="#FFFFFF" stroke-width="1.2"/><line x1="176" y1="136" x2="214" y2="136" stroke="#15171C" stroke-width="2.2"/><circle cx="195" cy="136" r="5" fill="#15171C" stroke="#FFFFFF" stroke-width="1.2"/><line x1="18" y1="150" x2="226" y2="150" stroke="#15171C" stroke-width="1.2"/></svg><h3>Tie at the top</h3><p>Several rungs have 95% intervals crossing zero: held-out claims cannot separate them beyond sampling noise.</p><p class="sg-shape__do">Keep the simpler family (lower EDF, fewer parameters) and confirm on gg_map and residual checks.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Score ladder with one clear winner at zero and every rival far to the right"><line x1="48" y1="16" x2="48" y2="148" stroke="#9CA3AF" stroke-width="1.2" stroke-dasharray="4 3"/><circle cx="48" cy="32" r="5.2" fill="#F47230" stroke="#FFFFFF" stroke-width="1.2"/><line x1="104" y1="62" x2="136" y2="62" stroke="#15171C" stroke-width="2.2"/><circle cx="120" cy="62" r="5" fill="#15171C" stroke="#FFFFFF" stroke-width="1.2"/><line x1="138" y1="92" x2="174" y2="92" stroke="#15171C" stroke-width="2.2"/><circle cx="156" cy="92" r="5" fill="#15171C" stroke="#FFFFFF" stroke-width="1.2"/><line x1="178" y1="126" x2="216" y2="126" stroke="#15171C" stroke-width="2.2"/><circle cx="197" cy="126" r="5" fill="#15171C" stroke="#FFFFFF" stroke-width="1.2"/><line x1="18" y1="150" x2="226" y2="150" stroke="#15171C" stroke-width="1.2"/></svg><h3>One clear winner</h3><p>One body leads at zero while every other candidate&#x27;s interval clears zero cleanly to the right.</p><p class="sg-shape__do">Adopt the winner after verifying its truncated Q-Q, worm and PIT checks.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Score ladder with an unconverged or high-variance rung flagged in red"><line x1="48" y1="16" x2="48" y2="148" stroke="#9CA3AF" stroke-width="1.2" stroke-dasharray="4 3"/><circle cx="48" cy="34" r="5" fill="#F47230" stroke="#FFFFFF" stroke-width="1.2"/><line x1="56" y1="66" x2="86" y2="66" stroke="#15171C" stroke-width="2.2"/><circle cx="71" cy="66" r="5" fill="#15171C" stroke="#FFFFFF" stroke-width="1.2"/><line x1="112" y1="100" x2="152" y2="100" stroke="#15171C" stroke-width="2.2"/><circle cx="132" cy="100" r="5" fill="#15171C" stroke="#FFFFFF" stroke-width="1.2"/><line x1="140" y1="132" x2="220" y2="132" stroke="#D6402B" stroke-width="2.4" stroke-dasharray="4 3"/><circle cx="180" cy="132" r="5.2" fill="#FFFFFF" stroke="#D6402B" stroke-width="2.2"/><line x1="18" y1="150" x2="226" y2="150" stroke="#15171C" stroke-width="1.2"/></svg><h3>Unconverged or collapsed rung</h3><p>A rung reports converged=False or a collapsed smooth EDF: a bad score may reflect an unfinished fit rather than the family.</p><p class="sg-shape__do">Raise max_reml_iter or simplify the flat predictor before ruling the family out.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="GG map with blue fit bar and vertical Wald interval resting on Q = 0"><polygon points="124,151 154,136 188,125 224,117 224,151" fill="#E5E7EB"/><line x1="20" y1="42" x2="224" y2="42" stroke="#15171C" stroke-width="1.1"/><line x1="20" y1="92" x2="224" y2="92" stroke="#15171C" stroke-width="1.1"/><line x1="20" y1="108" x2="224" y2="24" stroke="#15171C" stroke-width="1.1"/><line x1="102" y1="95" x2="178" y2="95" stroke="#257DE0" stroke-width="3.2" stroke-linecap="round"/><line x1="140" y1="84" x2="140" y2="106" stroke="#257DE0" stroke-width="2"/><line x1="20" y1="151" x2="224" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="20" y1="14" x2="20" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>GG lands on a named line</h3><p>Q&#x27;s 95% Wald interval straddles Q = 0 (log-normal), Q = 1 (Weibull), or Q = sigma (gamma) across rows.</p><p class="sg-shape__do">The data do not rule out that two-parameter body; confirm it ties on the held-out ladder.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="GG map with blue fit bar and Wald interval sitting cleanly between Q = 0 and Q = 1"><polygon points="124,151 154,136 188,125 224,117 224,151" fill="#E5E7EB"/><line x1="20" y1="42" x2="224" y2="42" stroke="#15171C" stroke-width="1.1"/><line x1="20" y1="92" x2="224" y2="92" stroke="#15171C" stroke-width="1.1"/><line x1="20" y1="108" x2="224" y2="24" stroke="#15171C" stroke-width="1.1"/><line x1="102" y1="67" x2="178" y2="67" stroke="#257DE0" stroke-width="3.2" stroke-linecap="round"/><line x1="140" y1="58" x2="140" y2="76" stroke="#257DE0" stroke-width="2"/><line x1="20" y1="151" x2="224" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="20" y1="14" x2="20" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>GG sits cleanly between lines</h3><p>Q&#x27;s 95% Wald interval clears Q = 0, Q = 1 and Q = sigma: no two-parameter special case matches the body&#x27;s skewness.</p><p class="sg-shape__do">Keep GeneralizedGammaLSS (or test TwoPieceLogNormalLSS) and confirm its lead on the ladder.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="GG map with blue fit bar approaching the shaded no-finite-mean edge"><polygon points="124,151 154,136 188,125 224,117 224,151" fill="#E5E7EB"/><line x1="20" y1="42" x2="224" y2="42" stroke="#15171C" stroke-width="1.1"/><line x1="20" y1="92" x2="224" y2="92" stroke="#15171C" stroke-width="1.1"/><line x1="20" y1="108" x2="224" y2="24" stroke="#15171C" stroke-width="1.1"/><line x1="134" y1="126" x2="196" y2="126" stroke="#D6402B" stroke-width="3.2" stroke-linecap="round"/><line x1="165" y1="114" x2="165" y2="138" stroke="#D6402B" stroke-width="2"/><line x1="20" y1="151" x2="224" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="20" y1="14" x2="20" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Approaches the no-finite-mean edge</h3><p>Negative Q approaches -1/sigma (grey zone): claims inside the window are far heavier-tailed than a log-normal body.</p><p class="sg-shape__do">Check threshold stability — the splice threshold may be too high — or use location form carefully.</p></div>
</div>
```

## How to draw it

Fit every candidate body on the training rows with the same `truncation=` (and
`censored=`, if any claims hit a policy limit), then score them on held-out rows
with `superglm.score_ladder`, compare any two with `superglm.compare` or
`SuperLSS.compare`, and map the generalized gamma fit with `superglm.gg_map`.

```python
import superglm as sg

window = (None, 25_000.0)

# 1. Rank candidate bodies on held-out claims under the same truncation
ladder = sg.score_ladder(
    {"gg": gg_fit, "twopiece": tp_fit, "lognormal": ln_fit, "gamma": gam_fit},
    X_held,
    y_held,
    truncation=window,
)
print(ladder.best)
print(ladder.to_frame()[["mean_score", "gap", "lower", "upper", "t", "less_likely", "edf", "converged"]])

# 2. Pair any two bodies on truncated or censored rows (with optional by= and clusters=)
paired = sg.compare(gam_fit, ln_fit, X_held, y_held, truncation=window)
same = gam_fit.compare(ln_fit, X_held, y_held, truncation=window)
# With right-censored claims (boolean or "right"/"left"/"none" array):
# paired_cens = sg.compare(gam_fit, ln_fit, X_held, y_held, truncation=window, censored=is_censored)

# 3. Place the generalized gamma fit against Q = 0 (log-normal), Q = 1 (Weibull), Q = sigma (gamma)
body_map = sg.gg_map(gg_fit)          # reads training rows by default; pass X= for another frame
print(body_map.to_frame().head())
for line in body_map.lines:
    print(line.name, line.rule, line.rows_inside, "of", body_map.n_rows)
```

## Say it like this

```{raw} html
<div class="sg-say">
  <p>&ldquo;On 8,000 held-out claims below 25,000, the log-normal, generalized gamma and two-piece log-normal tie at zero (gaps +0.00003 and +0.00004, t = 0.28 and 0.29), so the extra shape or skew parameter adds no held-out lift and we keep the log-normal body.&rdquo;</p>
  <p>&ldquo;Choosing gamma as the body below 25,000 costs +0.05386 log score per claim (SE 0.00378, t = 14.24) — each held-out claim is 5.24% less likely on the geometric mean (1 - exp(-gap), relative likelihood 0.94757).&rdquo;</p>
  <p>&ldquo;On the generalized gamma map, the fitted shape is Q = -0.0249 with a 95% Wald interval of -0.084 to 0.035, landing squarely on the log-normal line (|z| = 0.82 at all 8,000 rows) while Weibull (|z| = 33.71) and gamma (|z| = 12.65 to 28.40) miss at every age.&rdquo;</p>
  <p>&ldquo;The body ladder only compares candidates below 25,000 and cannot prove the winner fits in absolute terms or clear the far tail — we pair it with truncated residual checks on the winner and threshold stability, exceedance reliability and return levels above 25,000.&rdquo;</p>
</div>
```

<details class="sg-deeper">
<summary>Deeper: how it is built</summary>

1. **Proper log score under truncation and censoring.** A claim observed inside the window $(L, U]$ has truncated density $f(y) / P(L < Y \le U)$, and a censored claim has interval probability $P(Y > c)$ (right-censored) or $P(Y \le c)$ (left-censored). Each is a valid probability law over the observed event, so its negative log likelihood $-\log p_i$ remains a strictly proper scoring rule (Good 1952; Gneiting and Raftery 2007, §4.1). Averaging the per-row score difference $d_i = S_a(y_i) - S_b(y_i)$ estimates the difference of Kullback–Leibler divergences from the rows' true bounded law.
2. **Paired standard error and geometric-mean likelihood ratio.** `score_ladder` ranks the rungs by mean held-out log score and sets every rung against the best using the paired mean difference $\bar d = \frac{1}{n}\sum_i d_i$ and its standard error (Diebold and Mariano 1995; on held-out rows, Vuong's 1989 statistic for non-nested models, requiring neither nesting nor correct specification). Under frequency weights each row carries its replication mass; `sg.compare(..., clusters=...)` uses the cluster-robust CV1 standard error on $G - 1$ degrees of freedom. Because $\bar d = -\frac{1}{n}\sum_i \log(p_{\text{rung}}(y_i)/p_{\text{best}}(y_i))$, the geometric-mean likelihood ratio is $\exp(-\bar d)$ (`relative_likelihood`), so a claim is $1 - \exp(-\bar d)$ (`less_likely`) less likely under the rung than under the best.
3. **Generalized gamma parametrisation and delta-method map.** `GeneralizedGammaLSS` uses Prentice's (1974) $(\mu, \sigma, Q)$ coordinates: $\log Y = \mu + \sigma W$, $W = \log(Q^2 G)/Q$, $G \sim \mathrm{Gamma}(Q^{-2})$, with $\sigma = \texttt{scale\_floor} + \exp(\eta_\sigma)$ (`scale_floor = 0.01`), $Q = \eta_Q$, and (in the default mean form) $\mu$ determined from $\mathbb{E}[Y]$ on a log link for $Q > -1/\sigma$. The named special cases are $Q = 0$ (log-normal), $Q = 1$ (Weibull) and $Q = \sigma$ (gamma) (Cox, Chu, Schneider and Muñoz 2007). `gg_map` reads the Bayesian coefficient covariance (`covariance="fixed"` by default, or `"corrected"`; Marra and Wood 2012; Wood 2017, §6.10) at each row's own design rows and computes delta-method standard errors for $\sigma$, $Q$ and $Q - \sigma$ (carrying the $\sigma$–$Q$ cross-covariance); rows whose point, intervals and distances all agree are one map entry.
4. **Wald coverage.** Because $Q$ is interior in Prentice's regular parametrisation, first-order Wald intervals from the observed-information covariance match the asymptotic normal approximation closely once claim counts are in the thousands, and tend to be slightly conservative at smaller claim counts.
5. **Sources.** Good, I. J. (1952). Rational decisions. *JRSS-B*, 14(1), 107–114; Gneiting, T., and Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *JASA*, 102(477), 359–378; Diebold, F. X., and Mariano, R. S. (1995). Comparing predictive accuracy. *JBES*, 13(3), 253–263; Vuong, Q. H. (1989). Likelihood ratio tests for model selection and non-nested hypotheses. *Econometrica*, 57(2), 307–333; Prentice, R. L. (1974). A log gamma model and its maximum likelihood estimation. *Biometrika*, 61(3), 539–544; Cox, C., Chu, H., Schneider, M. F., and Muñoz, A. (2007). Parametric survival analysis and taxonomy of hazard functions for the generalized gamma distribution. *Statistics in Medicine*, 26(23), 4352–4374; Marra, G., and Wood, S. N. (2012). Coverage properties of confidence intervals for generalized additive model components. *Scandinavian Journal of Statistics*, 39(1), 53–74; Wood, S. N. (2017). *Generalized Additive Models* (2nd ed.), §6.10.
6. **Reproducing the numbers.** Run `docs/scripts/model_checks_body_figures.py`.

</details>

## Next steps

- [Read CRPS by threshold](read-crps-by-threshold.md)
- [Read a threshold stability plot](read-threshold-stability.md)
- [Read an exceedance reliability diagram](read-exceedance-reliability.md)
- [Read a return-level plot](read-return-levels.md)
- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
- [Checking and explaining a distributional fit](check-a-distributional-fit.md#5-how-do-candidates-compare)
