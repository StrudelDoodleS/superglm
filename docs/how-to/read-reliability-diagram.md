# Read a reliability diagram

When a model predicts an expected claim frequency of 0.10 claims per
policy-year (or an expected claim size of 1,000, or a pure premium of 300),
does the realised weighted average match it? The CORP mean reliability diagram
(`superglm.mean_reliability`) checks calibration across the entire range of
predictions with no arbitrary bin count, adds a whole-graph consistency band,
and splits the mean score into miscalibration, discrimination and uncertainty.

**What this figure shows (`freMTPL2` recounted claims).** A Poisson `SuperGLM`
predicting expected claim frequency (claims per policy-year, weighted by policy
exposure) fitted to 542,406 training policies and evaluated on 135,601 held-out
policies (5,303 claims over 71,826.5 policy-years) with
`superglm.mean_reliability`. Hover or click any note to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/mean-reliability-fremtpl2.png" width="1440" height="930" alt="Mean reliability diagram from superglm.mean_reliability on 135,601 held-out freMTPL2 policies showing the exposure-weighted isotonic staircase on log axes, its 95% whole-graph consistency band, the zero-claims strip below a broken axis, and the MCB, DSC, UNC and R* summary box.">
      <svg class="sg-marked__overlay" viewBox="0 0 1440 930" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="fine" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Staircase tracks the diagonal inside the whole-graph band</strong><span class="sg-marked__tag">fine</span></div><p>Across the dense middle of the book, the exposure-weighted isotonic staircase hugs the dashed diagonal inside the shaded 95% whole-graph band. All 49 steps stay inside the band (0 outside) across 135,601 held-out policies, 5,303 claims and 71,826.5 policy-years.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Three numbers and R*: calibrated is not the same as good</strong><span class="sg-marked__tag">note</span></div><p>Mean Poisson deviance is 0.458290 = MCB 0.000945 minus DSC 0.024109 plus UNC 0.481454 (R* = 0.0481). MCB sits below its luck line (0.001228, p = 0.835). Yet the same model without BonusMalus is also calibrated — 37 steps, 0 outside, MCB 0.000933 below luck 0.000974 — while its discrimination collapses to DSC 0.009516 (R* = 0.0178). Calibrated is not the same as good: compare models with sg.compare and read the Murphy diagram.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Zero strip keeps zero-claim steps off the log axis</strong><span class="sg-marked__tag">note</span></div><p>The lowest-risk step (predictions 0.0105 to 0.0215 across 189 policies and 113.2 policy-years) recorded 0.0 claims against 2.18 expected (observed 0.0000, band 0.0000 to 0.0399). Drawing it in a dedicated zero strip below a broken axis avoids plunging off the log scale.</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Ignore: sparse top step on one policy-year</strong><span class="sg-marked__tag">ignore</span></div><p>At the top right, the highest step predicts 1.1165 and observes 2.0000 claims per policy-year (2.0 claims on 1.0 policy-year). Because exposure is tiny, the whole-graph band widens to 0.1934 to 5.6956. Do not chase a single high-risk policy when the band already covers it.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="5"><span class="sg-marked__dot" aria-hidden="true">5</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Law-redrawn band and Pearson dispersion (1.7588)</strong><span class="sg-marked__tag">note</span></div><p>The 95% band is where a model whose distribution is right keeps the whole staircase, about 19 times in 20 (199 redraws from the fitted Poisson law). Because Pearson dispersion here is 1.7588 — overdispersed relative to Poisson — a Poisson-law band is if anything narrower than the book&#x27;s scatter, and still 0 steps leave it. On an overdispersed book that does flag steps, check Pearson dispersion before concluding the mean is biased.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1440,
  "height": 930,
  "rings": [
    {"id": 1, "kind": "fine", "cx": 759, "cy": 428, "rx": 244, "ry": 44, "r": -19, "bx": 694, "by": 352},
    {"id": 2, "kind": "note", "cx": 1065, "cy": 623, "rx": 332, "ry": 75, "r": 0, "bx": 705, "by": 623},
    {"id": 3, "kind": "note", "cx": 296, "cy": 789, "rx": 104, "ry": 37, "r": 0, "bx": 296, "by": 726},
    {"id": 4, "kind": "ignore", "cx": 1309, "cy": 243, "rx": 54, "ry": 147, "r": 0, "bx": 1227, "by": 213},
    {"id": 5, "kind": "note", "cx": 440, "cy": 596, "rx": 78, "ry": 111, "r": 0, "bx": 544, "by": 628}
  ]
}
  </script>
</div>
```

## Calibrated is not the same as good

Passing a reliability diagram only says that policies with a given predicted
mean average out to that prediction. A weak model can sit right on the diagonal
simply by predicting near the portfolio average for everyone.

On the held-out `freMTPL2` policies above, dropping `BonusMalus` leaves a
calibrated model (`37` steps, `0` outside the band, MCB `0.000933` below its
luck line `0.000974`), yet its discrimination drops from `0.024109` to
`0.009516` and $R^*$ falls from `0.0481` to `0.0178`. A multiplicative rescale
can remove miscalibration (MCB); only better features raise discrimination
(DSC). Always pair mean reliability with `superglm.compare` and the
[Murphy diagram](read-murphy-diagram.md).

## Six shapes you will see

The shaded band is where a model whose distribution is right keeps the **whole
staircase**, about 19 times in 20. Dashed is perfect calibration ($y = x$); the
staircase is the exposure-weighted isotonic fit.

```{raw} html
<div class="sg-shapes">
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="On the diagonal inside the band"><polygon points="22.5,136.6 27.4,133.4 32.2,130.1 37.1,126.9 42.0,123.6 46.9,120.3 51.7,117.0 56.6,113.6 61.5,110.3 66.4,106.9 71.2,103.5 76.1,100.1 81.0,96.7 85.9,93.3 90.7,89.9 95.6,86.4 100.5,82.9 105.4,79.4 110.2,75.9 115.1,72.4 120.0,68.9 124.9,65.3 129.8,61.8 134.6,58.2 139.5,54.6 144.4,51.0 149.3,47.4 154.1,43.7 159.0,40.1 163.9,36.4 168.8,32.8 173.6,29.1 178.5,25.4 183.4,21.7 188.3,17.9 193.1,14.2 198.0,14.0 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,43.7 212.6,46.2 207.8,48.7 202.9,51.2 198.0,53.7 193.1,56.3 188.3,58.8 183.4,61.4 178.5,64.0 173.6,66.6 168.8,69.2 163.9,71.9 159.0,74.5 154.1,77.2 149.3,79.8 144.4,82.5 139.5,85.2 134.6,87.9 129.8,90.6 124.9,93.4 120.0,96.1 115.1,98.9 110.2,101.7 105.4,104.5 100.5,107.3 95.6,110.1 90.7,113.0 85.9,115.8 81.0,118.7 76.1,121.6 71.2,124.5 66.4,127.4 61.5,130.3 56.6,133.3 51.7,136.3 46.9,139.2 42.0,142.3 37.1,145.3 32.2,148.3 27.4,151.0 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,135.0 L46.9,135.0 L46.9,121.4 L71.2,121.4 L71.2,108.9 L95.6,108.9 L95.6,90.6 L120.0,90.6 L120.0,71.9 L144.4,71.9 L144.4,58.8 L168.8,58.8 L168.8,45.9 L193.1,45.9 L193.1,27.2 L217.5,27.2" fill="none" stroke="#2E5AAC" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>On the diagonal, inside the band</h3><p>Predicted means match realised weighted averages across the entire forecast range.</p><p class="sg-shape__do">Calibration passes; still read DSC and sg.compare to judge lift.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Whole staircase above or below the diagonal"><polygon points="22.5,136.6 27.4,133.4 32.2,130.1 37.1,126.9 42.0,123.6 46.9,120.3 51.7,117.0 56.6,113.6 61.5,110.3 66.4,106.9 71.2,103.5 76.1,100.1 81.0,96.7 85.9,93.3 90.7,89.9 95.6,86.4 100.5,82.9 105.4,79.4 110.2,75.9 115.1,72.4 120.0,68.9 124.9,65.3 129.8,61.8 134.6,58.2 139.5,54.6 144.4,51.0 149.3,47.4 154.1,43.7 159.0,40.1 163.9,36.4 168.8,32.8 173.6,29.1 178.5,25.4 183.4,21.7 188.3,17.9 193.1,14.2 198.0,14.0 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,43.7 212.6,46.2 207.8,48.7 202.9,51.2 198.0,53.7 193.1,56.3 188.3,58.8 183.4,61.4 178.5,64.0 173.6,66.6 168.8,69.2 163.9,71.9 159.0,74.5 154.1,77.2 149.3,79.8 144.4,82.5 139.5,85.2 134.6,87.9 129.8,90.6 124.9,93.4 120.0,96.1 115.1,98.9 110.2,101.7 105.4,104.5 100.5,107.3 95.6,110.1 90.7,113.0 85.9,115.8 81.0,118.7 76.1,121.6 71.2,124.5 66.4,127.4 61.5,130.3 56.6,133.3 51.7,136.3 46.9,139.2 42.0,142.3 37.1,145.3 32.2,148.3 27.4,151.0 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,111.6 L46.9,111.6 L46.9,95.9 L71.2,95.9 L71.2,80.1 L95.6,80.1 L95.6,64.3 L120.0,64.3 L120.0,48.6 L144.4,48.6 L144.4,32.8 L168.8,32.8 L168.8,17.1 L193.1,17.1 L193.1,16.7 L217.5,16.7" fill="none" stroke="#D6402B" stroke-width="2.6"/><path d="M22.5,146.9 L46.9,146.9 L46.9,146.9 L71.2,146.9 L71.2,132.2 L95.6,132.2 L95.6,116.4 L120.0,116.4 L120.0,100.7 L144.4,100.7 L144.4,84.9 L168.8,84.9 L168.8,69.1 L193.1,69.1 L193.1,53.4 L217.5,53.4" fill="none" stroke="#D6402B" stroke-width="1.9" stroke-dasharray="4 3"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Whole staircase above or below the diagonal</h3><p>The commonest miss: an overall level shift. Above means predictions are too low everywhere; below means too high everywhere.</p><p class="sg-shape__do">Re-level the base rate or refit on newer data (see the two-step recipe).</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Top steps leave the band above the diagonal"><polygon points="22.5,136.6 27.4,133.4 32.2,130.1 37.1,126.9 42.0,123.6 46.9,120.3 51.7,117.0 56.6,113.6 61.5,110.3 66.4,106.9 71.2,103.5 76.1,100.1 81.0,96.7 85.9,93.3 90.7,89.9 95.6,86.4 100.5,82.9 105.4,79.4 110.2,75.9 115.1,72.4 120.0,68.9 124.9,65.3 129.8,61.8 134.6,58.2 139.5,54.6 144.4,51.0 149.3,47.4 154.1,43.7 159.0,40.1 163.9,36.4 168.8,32.8 173.6,29.1 178.5,25.4 183.4,21.7 188.3,17.9 193.1,14.2 198.0,14.0 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,43.7 212.6,46.2 207.8,48.7 202.9,51.2 198.0,53.7 193.1,56.3 188.3,58.8 183.4,61.4 178.5,64.0 173.6,66.6 168.8,69.2 163.9,71.9 159.0,74.5 154.1,77.2 149.3,79.8 144.4,82.5 139.5,85.2 134.6,87.9 129.8,90.6 124.9,93.4 120.0,96.1 115.1,98.9 110.2,101.7 105.4,104.5 100.5,107.3 95.6,110.1 90.7,113.0 85.9,115.8 81.0,118.7 76.1,121.6 71.2,124.5 66.4,127.4 61.5,130.3 56.6,133.3 51.7,136.3 46.9,139.2 42.0,142.3 37.1,145.3 32.2,148.3 27.4,151.0 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,137.6 L46.9,137.6 L46.9,121.9 L71.2,121.9 L71.2,106.1 L95.6,106.1 L95.6,90.4 L120.0,90.4 L120.0,74.6 L144.4,74.6 L144.4,44.3 L168.8,44.3 L168.8,14.0 L193.1,14.0 L193.1,14.0 L217.5,14.0" fill="none" stroke="#D6402B" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Top steps above the band</h3><p>The highest predictions are too low: the riskiest cohort costs or claims more than predicted.</p><p class="sg-shape__do">Check missing curvature, caps or interactions in the top segment.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Flatter than the diagonal"><polygon points="22.5,136.6 27.4,133.4 32.2,130.1 37.1,126.9 42.0,123.6 46.9,120.3 51.7,117.0 56.6,113.6 61.5,110.3 66.4,106.9 71.2,103.5 76.1,100.1 81.0,96.7 85.9,93.3 90.7,89.9 95.6,86.4 100.5,82.9 105.4,79.4 110.2,75.9 115.1,72.4 120.0,68.9 124.9,65.3 129.8,61.8 134.6,58.2 139.5,54.6 144.4,51.0 149.3,47.4 154.1,43.7 159.0,40.1 163.9,36.4 168.8,32.8 173.6,29.1 178.5,25.4 183.4,21.7 188.3,17.9 193.1,14.2 198.0,14.0 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,43.7 212.6,46.2 207.8,48.7 202.9,51.2 198.0,53.7 193.1,56.3 188.3,58.8 183.4,61.4 178.5,64.0 173.6,66.6 168.8,69.2 163.9,71.9 159.0,74.5 154.1,77.2 149.3,79.8 144.4,82.5 139.5,85.2 134.6,87.9 129.8,90.6 124.9,93.4 120.0,96.1 115.1,98.9 110.2,101.7 105.4,104.5 100.5,107.3 95.6,110.1 90.7,113.0 85.9,115.8 81.0,118.7 76.1,121.6 71.2,124.5 66.4,127.4 61.5,130.3 56.6,133.3 51.7,136.3 46.9,139.2 42.0,142.3 37.1,145.3 32.2,148.3 27.4,151.0 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,108.1 L46.9,108.1 L46.9,101.2 L71.2,101.2 L71.2,94.3 L95.6,94.3 L95.6,87.3 L120.0,87.3 L120.0,80.4 L144.4,80.4 L144.4,73.5 L168.8,73.5 L168.8,66.5 L193.1,66.5 L193.1,59.6 L217.5,59.6" fill="none" stroke="#D6402B" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Flatter than the diagonal</h3><p>Predicted spread is too wide: high predictions overshoot and low predictions undershoot — classic overfitting.</p><p class="sg-shape__do">Increase smoothing or shrinkage (fit_reml / fit_ncv).</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Steeper than the diagonal"><polygon points="22.5,136.6 27.4,133.4 32.2,130.1 37.1,126.9 42.0,123.6 46.9,120.3 51.7,117.0 56.6,113.6 61.5,110.3 66.4,106.9 71.2,103.5 76.1,100.1 81.0,96.7 85.9,93.3 90.7,89.9 95.6,86.4 100.5,82.9 105.4,79.4 110.2,75.9 115.1,72.4 120.0,68.9 124.9,65.3 129.8,61.8 134.6,58.2 139.5,54.6 144.4,51.0 149.3,47.4 154.1,43.7 159.0,40.1 163.9,36.4 168.8,32.8 173.6,29.1 178.5,25.4 183.4,21.7 188.3,17.9 193.1,14.2 198.0,14.0 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,43.7 212.6,46.2 207.8,48.7 202.9,51.2 198.0,53.7 193.1,56.3 188.3,58.8 183.4,61.4 178.5,64.0 173.6,66.6 168.8,69.2 163.9,71.9 159.0,74.5 154.1,77.2 149.3,79.8 144.4,82.5 139.5,85.2 134.6,87.9 129.8,90.6 124.9,93.4 120.0,96.1 115.1,98.9 110.2,101.7 105.4,104.5 100.5,107.3 95.6,110.1 90.7,113.0 85.9,115.8 81.0,118.7 76.1,121.6 71.2,124.5 66.4,127.4 61.5,130.3 56.6,133.3 51.7,136.3 46.9,139.2 42.0,142.3 37.1,145.3 32.2,148.3 27.4,151.0 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,146.9 L46.9,146.9 L46.9,140.8 L71.2,140.8 L71.2,117.5 L95.6,117.5 L95.6,94.2 L120.0,94.2 L120.0,70.8 L144.4,70.8 L144.4,47.5 L168.8,47.5 L168.8,24.2 L193.1,24.2 L193.1,16.7 L217.5,16.7" fill="none" stroke="#D6402B" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Steeper than the diagonal</h3><p>Predicted spread is too narrow: actual risk varies more sharply than the predictions allow.</p><p class="sg-shape__do">Relax over-strong penalties or check a capped offset / term.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="A step in the zero strip"><rect x="14.0" y="131.8" width="212.0" height="19.2" fill="#F3F5F9"/><line x1="14.0" y1="130.4" x2="226.0" y2="130.4" stroke="#D1D5DB" stroke-width="1.0" stroke-dasharray="3 3"/><rect x="22.5" y="135.2" width="33.9" height="12.3" fill="#DCE6F5"/><line x1="22.5" y1="141.4" x2="56.4" y2="141.4" stroke="#2E5AAC" stroke-width="2.8"/><polygon points="60.6,89.6 65.5,87.0 70.4,84.4 75.3,81.7 80.2,79.1 85.2,76.4 90.1,73.7 95.0,71.0 99.9,68.3 104.8,65.6 109.7,62.9 114.6,60.2 119.5,57.4 124.4,54.6 129.3,51.9 134.2,49.1 139.1,46.3 144.0,43.5 148.9,40.7 153.8,37.9 158.7,35.1 163.6,32.2 168.5,29.4 173.4,26.5 178.3,23.7 183.2,20.8 188.1,17.9 193.0,15.0 197.9,14.0 202.8,14.0 207.7,14.0 212.6,14.0 217.5,14.0 217.5,36.1 212.6,38.1 207.7,40.2 202.8,42.2 197.9,44.2 193.0,46.2 188.1,48.3 183.2,50.4 178.3,52.4 173.4,54.5 168.5,56.6 163.6,58.7 158.7,60.8 153.8,62.9 148.9,65.0 144.0,67.2 139.1,69.3 134.2,71.5 129.3,73.6 124.4,75.8 119.5,78.0 114.6,80.2 109.7,82.4 104.8,84.6 99.9,86.8 95.0,89.1 90.1,91.3 85.2,93.6 80.2,95.9 75.3,98.1 70.4,100.4 65.5,102.7 60.6,105.1" fill="#DCE6F5"/><line x1="22.5" y1="116.6" x2="221.8" y2="16.1" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M60.6,91.3 L86.8,91.3 L86.8,79.7 L112.9,79.7 L112.9,64.3 L139.1,64.3 L139.1,49.1 L165.2,49.1 L165.2,37.8 L191.4,37.8 L191.4,27.0 L217.5,27.0" fill="none" stroke="#2E5AAC" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>A step in the zero strip</h3><p>No events occurred in the lowest-prediction block, where few were expected — shown below a broken log axis.</p><p class="sg-shape__do">Normal when expected events are small and inside the band; inspect only if flagged.</p></div>
</div>
```

## How to draw it

`superglm.mean_reliability` works on any fitted `SuperGLM`, `SuperLSS`,
`Splice`, `Forecast`, or array of stored predictions. For a count model fitted
with `offset=np.log(exposure)`, pass `exposure=exposure` explicitly — an offset
is never read as exposure.

```python
import superglm as sg

# Rate model (y_held = claims / exposure) with exposure as sample_weight
chart = sg.mean_reliability(model, X_held, y_held, sample_weight=exposure_held)

print(
    f"steps={chart.n_steps}, outside={chart.outside}, "
    f"MCB={chart.mcb:.6f} (luck={chart.mcb_luck:.6f}, p={chart.mcb_p:.3f}), "
    f"DSC={chart.dsc:.6f}, R*={chart.r_star:.4f}"
)

# Count model fitted with offset=np.log(exposure): pass exposure= explicitly
count_chart = sg.mean_reliability(
    count_model,
    X_held,
    claim_counts_held,
    offset=np.log(exposure_held),
    exposure=exposure_held,
)
```

## Say it like this

```{raw} html
<div class="sg-say">
  <p>&ldquo;The shaded band is where a model whose distribution is right keeps the whole staircase, about 19 times in 20.&rdquo;</p>
  <p>&ldquo;All 49 steps stay inside the whole-graph band and MCB is 0.000945 against a luck line of 0.001228 (p = 0.835), so this expected claim frequency model is calibrated.&rdquo;</p>
  <p>&ldquo;Calibrated is not the same as good: dropping BonusMalus stays calibrated (0 of 37 steps outside) yet cuts discrimination from 0.024109 to 0.009516 (R* from 0.0481 to 0.0178).&rdquo;</p>
  <p>&ldquo;A rescale fixes miscalibration (MCB); only better inputs raise discrimination (DSC).&rdquo;</p>
</div>
```

<details class="sg-deeper">
<summary>Deeper: how it is built</summary>

1. **Exposure-weighted isotonic staircase (CORP).** Sort rows by predicted mean $\hat\mu_i$, pool exact ties, and fit exposure-weighted isotonic regression (`scipy.optimize.isotonic_regression`) of realised outcomes $y_i$ on $\hat\mu_i$ with weights $w_i$ (Gneiting and Resin 2023, Definition 3.2; Wüthrich 2026, Definition 3.2 and eq. 4.12). Weighting by exposure ensures every cohort of predicted rates is self-financing; unweighted isotonic regression instead targets the policy-weighted mean, which shifts away from the diagonal by $\mathrm{Cov}(V, Y \mid \Pi) / \mathbb{E}[V \mid \Pi]$ whenever exposure correlates with risk (Wüthrich eq. 3.7).
2. **Whole-graph consistency band and MCB luck line.** Assuming the forecast is auto-calibrated under the model's law, redraw every row's outcome from its fitted law 199 times (Gneiting and Resin 2023, Appendix B, Algorithms 2–3) and refit the staircase on each redraw. Rather than using a pointwise envelope (which flags calibrated curves far more than 5% of the time when there are many steps), `mean_reliability` scales the redraws to a simultaneous directional quantile envelope (Myllymäki et al. 2017, eqs. 18 and 22, Theorem 5.1) at Barnard's Monte Carlo rank (`superglm.stats.monte_carlo_level`). The envelope's median and quantiles are read from the redraws and the observed staircase together (their Remark 2), so the observed staircase leaves the band exactly when it ranks among the most extreme 5% of all the curves: the rank test's level, not more. The same redraws yield `mcb_luck` and the Monte Carlo p-value `mcb_p`. Because redraws come from the model's law, they also test the variance law (Gneiting and Resin B.1); `pearson_dispersion` is reported alongside the band so overdispersion is visible.
3. **Exact score decomposition.** For any consistent Bregman score $S$ (Poisson deviance, Gamma deviance, Tweedie($p$) deviance or squared error), the exposure-weighted mean score decomposes identically as $S = \mathrm{MCB} - \mathrm{DSC} + \mathrm{UNC}$ with $\mathrm{MCB}, \mathrm{DSC} \ge 0$ (Gneiting and Resin 2023, Theorem 3.3) and $R^* = (\mathrm{DSC} - \mathrm{MCB}) / \mathrm{UNC}$. The staircase is identical under every Bregman score; the three numbers change with `score=`.
4. **Sources.** Gneiting, T., and Resin, J. (2023). Regression diagnostics meets forecast evaluation: conditional calibration, reliability diagrams, and coefficient of determination. *Electronic Journal of Statistics*, 17(2), 3226–3286 (arXiv:2108.03210); Wüthrich, M. V. (2026). Auto-calibration, balance property, and Murphy diagrams in insurance (arXiv:2609.26445); Myllymäki, M., Mrkvička, T., Grabarnik, P., Seijo, H., and Hahn, U. (2017). Global envelope tests for spatial processes. *JRSS-B*, 79(2), 381–404.
5. **Reproducing the numbers.** Run `docs/scripts/model_checks_mean_figures.py`.

</details>

## Next steps

- [Read a Murphy diagram](read-murphy-diagram.md)
- [Compare an old model with new data](compare-an-old-model-with-new-data.md)
- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
- [Read an exceedance reliability diagram](read-exceedance-reliability.md)
