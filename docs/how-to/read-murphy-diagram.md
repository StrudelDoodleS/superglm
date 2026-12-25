# Read a Murphy diagram

One overall deviance difference tells you which model wins on average; a mean
Murphy diagram (`superglm.compare(..., murphy="mean")`) shows *at which
predicted-risk cut-offs* the gain sits, whether every Bregman score agrees, and
how wide the simultaneous uncertainty band is.

**What this figure shows (`freMTPL2` recounted claims).** Paired comparison of
two Poisson `SuperGLM` expected claim frequency models — with `BonusMalus`
minus without `BonusMalus` — on the 135,601 held-out policies (71,826.5
policy-years) from `superglm.compare(..., murphy="mean")`. The curve plots the
elementary-score gain `-(with - without)` per policy-year so values **above
zero** mean these held-out rows prefer the model with `BonusMalus`. Hover or
click any note to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/murphy-fremtpl2.png" width="1440" height="870" alt="Mean Murphy diagram from superglm.compare on 135,601 held-out freMTPL2 policies showing elementary-score gain from BonusMalus across 61 cut-offs from 0.0265 to 0.2829 claims per policy-year, with shaded 95% sup-t simultaneous band, dashed 95% pointwise band, zero line, and deviance summary box.">
      <svg class="sg-marked__overlay" viewBox="0 0 1440 870" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="fine" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Clear gain across the main risk range</strong><span class="sg-marked__tag">fine</span></div><p>The gain peaks at cut-off 0.0801 claims per policy-year at 0.007080 per policy-year (SE 0.000582, 95% sup-t band 0.005247 to 0.008913). Across 50 of 61 cut-offs (from 0.0410 to 0.2829), the whole-curve band stays clearly above zero.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Sup-t band holds 95% across all 61 cut-offs at once</strong><span class="sg-marked__tag">note</span></div><p>The outer shaded ribbon uses the sup-t critical value 3.148 against 1.96 for the inner dashed pointwise band. Widening the band adjusts for scanning all 61 cut-offs simultaneously, so equal models stay inside zero everywhere in at least 95% of books.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Zero line: cost on these data, not a verdict</strong><span class="sg-marked__tag">note</span></div><p>Above zero, these held-out rows prefer the candidate (here, with BonusMalus); below zero, they prefer the baseline. When reviewing a manual edit against a fit, remember held-out rows from the same book carry its historical biases: a gap below zero is the edit&#x27;s cost on these data, not an automatic verdict against it.</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Ignore: sparse low-cut-off edge touching zero</strong><span class="sg-marked__tag">ignore</span></div><p>At the lowest 11 cut-offs (0.0265 to 0.0394 claims per policy-year), few policies sit on opposite sides of the cut-off between the two models, so differences are tiny and the sup-t band touches zero. That is sparse disagreement at an edge, not a loss.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="5"><span class="sg-marked__dot" aria-hidden="true">5</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Read the score line and power sweep beside the band</strong><span class="sg-marked__tag">note</span></div><p>Overall Poisson deviance difference is -0.014580 per policy-year (SE 0.001009, t = -14.46, n = 135,601). Always read this line beside the band: a diffuse gain can leave the sup-t band touching zero everywhere while the overall t is large. In the power sweep, BonusMalus wins from Poisson (1.0) through Tweedie 1.9 (-0.018431 to -0.128681, t from -14.70 to -15.21); Gamma (2.0) is undefined on 130590 zero-claim rows, and squared error (-0.001584, t = -10.00) is flagged heavy-tailed.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1440,
  "height": 870,
  "rings": [
    {"id": 1, "kind": "fine", "cx": 738, "cy": 280, "rx": 139, "ry": 134, "r": 0, "bx": 571, "by": 260},
    {"id": 2, "kind": "note", "cx": 1077, "cy": 521, "rx": 103, "ry": 113, "r": 0, "bx": 1208, "by": 509},
    {"id": 3, "kind": "note", "cx": 1068, "cy": 693, "rx": 170, "ry": 27, "r": 0, "bx": 868, "by": 693},
    {"id": 4, "kind": "ignore", "cx": 299, "cy": 669, "rx": 110, "ry": 60, "r": 0, "bx": 311, "by": 581},
    {"id": 5, "kind": "note", "cx": 1113, "cy": 176, "rx": 274, "ry": 72, "r": 0, "bx": 1113, "by": 274}
  ]
}
  </script>
</div>
```

## Cost on these data, not a verdict

When you compare a manually edited model against its original fit, held-out
rows drawn from the same book carry the same historical biases as the training
rows. Holdout catches overfitting to noise, never a historical pattern that you
deliberately chose not to carry forward. Read a Murphy diagram and its overall
score line as **what the edit costs on these data**, with three distinct
readings:

- **Within luck** (band covers zero and overall $t$ is small): the edit is
  effectively free on these data.
- **A real gap where you edited**: judgement against these data — now with an
  explicit, auditable cost to record.
- **A real gap where you did not edit**: an unintended side effect (for
  example from correlated features or a refit of the remaining terms; check
  `superglm.refit_undo` to see how much of the edit a refit undid).

Split the gap by year, region or channel with `by=` (`sg.compare(..., by="year")`):
a gap confined to one year or channel points at a local bias, while a gap
spread evenly across periods and segments points at a stable underlying pattern.

## Power sweep: checking whether the score choice matters

`sg.compare(..., murphy="mean")` also returns `result.power_sweep`, which
re-scores the exact same paired rows across squared error (`p = 0.0`), Poisson
deviance (`1.0`), Tweedie deviances (`1.1` through `1.9`), and Gamma deviance
(`2.0`):

- **Undefined scores stop cleanly:** a score that is not defined on the
  observed outcomes is marked `defined=False` with its reason — here Gamma
  (`p = 2.0`) stops because `130590` rows have zero claims.
- **Heavy-tailed scores carry a caution:** when the weighted score differences
  have a tail shape at or above 0.5 (`heavy_tail=True`), a handful of extreme
  rows dominate the variance and the paired SE and $t$ understate uncertainty.
  On `freMTPL2` rates, short policies give large claim rates so squared error
  is flagged heavy-tailed; on heavy-tailed positive claim amounts, both squared
  error and Poisson deviance carry that caution and should be read greyed out
  beside Gamma and Tweedie.

## Six shapes you will see

The curve plots `gain = -(a - b)`: **above zero**, these rows prefer model `a`
(the candidate or edit); **below zero**, they prefer model `b` (the baseline or
fit). The shaded ribbon is the 95% whole-curve **sup-t** band.

```{raw} html
<div class="sg-shapes">
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Whole curve above zero with sup-t band clear of zero"><polygon points="22.5,96.6 27.4,92.4 32.2,88.0 37.1,83.4 42.0,78.8 46.9,74.2 51.7,69.6 56.6,65.2 61.5,61.0 66.4,56.9 71.2,53.1 76.1,49.5 81.0,46.2 85.9,43.3 90.7,40.6 95.6,38.4 100.5,36.5 105.4,35.1 110.2,34.0 115.1,33.4 120.0,33.2 124.9,33.4 129.8,34.0 134.6,35.1 139.5,36.5 144.4,38.4 149.3,40.6 154.1,43.3 159.0,46.2 163.9,49.5 168.8,53.1 173.6,56.9 178.5,61.0 183.4,65.2 188.3,69.6 193.1,74.2 198.0,78.8 202.9,83.4 207.8,88.0 212.6,92.4 217.5,96.6 217.5,118.2 212.6,115.4 207.8,112.3 202.9,109.0 198.0,105.7 193.1,102.3 188.3,99.0 183.4,95.7 178.5,92.5 173.6,89.5 168.8,86.6 163.9,83.9 159.0,81.5 154.1,79.2 149.3,77.2 144.4,75.5 139.5,74.1 134.6,73.0 129.8,72.2 124.9,71.7 120.0,71.5 115.1,71.7 110.2,72.2 105.4,73.0 100.5,74.1 95.6,75.5 90.7,77.2 85.9,79.2 81.0,81.5 76.1,83.9 71.2,86.6 66.4,89.5 61.5,92.5 56.6,95.7 51.7,99.0 46.9,102.3 42.0,105.7 37.1,109.0 32.2,112.3 27.4,115.4 22.5,118.2" fill="#DCE6F5"/><line x1="14.0" y1="120.9" x2="226.0" y2="120.9" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 3"/><path d="M22.5,107.4 L27.4,103.9 L32.2,100.1 L37.1,96.2 L42.0,92.2 L46.9,88.2 L51.7,84.3 L56.6,80.5 L61.5,76.7 L66.4,73.2 L71.2,69.8 L76.1,66.7 L81.0,63.8 L85.9,61.2 L90.7,58.9 L95.6,57.0 L100.5,55.3 L105.4,54.0 L110.2,53.1 L115.1,52.5 L120.0,52.4 L124.9,52.5 L129.8,53.1 L134.6,54.0 L139.5,55.3 L144.4,57.0 L149.3,58.9 L154.1,61.2 L159.0,63.8 L163.9,66.7 L168.8,69.8 L173.6,73.2 L178.5,76.7 L183.4,80.5 L188.3,84.3 L193.1,88.2 L198.0,92.2 L202.9,96.2 L207.8,100.1 L212.6,103.9 L217.5,107.4" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Whole curve above zero, band clears zero</h3><p>The candidate wins at every decision cut-off, so every consistent Bregman score agrees.</p><p class="sg-shape__do">Robust improvement; verify across segments with by= and check calibration.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Above zero in one range only"><polygon points="22.5,101.7 27.4,101.7 32.2,101.7 37.1,101.7 42.0,101.6 46.9,101.6 51.7,101.6 56.6,101.5 61.5,101.3 66.4,101.1 71.2,100.8 76.1,100.2 81.0,99.3 85.9,98.0 90.7,96.0 95.6,93.3 100.5,89.6 105.4,84.8 110.2,79.0 115.1,72.2 120.0,64.8 124.9,57.3 129.8,50.3 134.6,44.5 139.5,40.5 144.4,38.7 149.3,39.4 154.1,42.5 159.0,47.6 163.9,54.2 168.8,61.5 173.6,69.0 178.5,76.1 183.4,82.4 188.3,87.6 193.1,91.8 198.0,94.9 202.9,97.2 207.8,98.8 212.6,99.9 217.5,100.5 217.5,123.5 212.6,123.2 207.8,122.6 202.9,121.5 198.0,119.9 193.1,117.6 188.3,114.3 183.4,110.0 178.5,104.7 173.6,98.6 168.8,92.0 163.9,85.5 159.0,79.6 154.1,75.0 149.3,72.2 144.4,71.6 139.5,73.2 134.6,76.8 129.8,82.0 124.9,88.3 120.0,94.9 115.1,101.3 110.2,107.1 105.4,112.0 100.5,115.8 95.6,118.7 90.7,120.7 85.9,122.0 81.0,122.9 76.1,123.3 71.2,123.6 66.4,123.7 61.5,123.7 56.6,123.7 51.7,123.7 46.9,123.7 42.0,123.6 37.1,123.6 32.2,123.6 27.4,123.6 22.5,123.6" fill="#DCE6F5"/><line x1="14.0" y1="112.6" x2="226.0" y2="112.6" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 3"/><path d="M22.5,112.6 L27.4,112.6 L32.2,112.6 L37.1,112.6 L42.0,112.6 L46.9,112.6 L51.7,112.6 L56.6,112.6 L61.5,112.5 L66.4,112.4 L71.2,112.2 L76.1,111.8 L81.0,111.1 L85.9,110.0 L90.7,108.4 L95.6,106.0 L100.5,102.7 L105.4,98.4 L110.2,93.0 L115.1,86.8 L120.0,79.9 L124.9,72.8 L129.8,66.2 L134.6,60.7 L139.5,56.8 L144.4,55.2 L149.3,55.8 L154.1,58.8 L159.0,63.6 L163.9,69.8 L168.8,76.8 L173.6,83.8 L178.5,90.4 L183.4,96.2 L188.3,101.0 L193.1,104.7 L198.0,107.4 L202.9,109.4 L207.8,110.7 L212.6,111.5 L217.5,112.0" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Above zero in one range</h3><p>The gain comes from one band of predicted risk while the two models tie elsewhere.</p><p class="sg-shape__do">Confirm the winning range matches the feature or segment you targeted.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Below zero in one range"><polygon points="22.5,41.4 27.4,41.4 32.2,41.4 37.1,41.4 42.0,41.4 46.9,41.3 51.7,41.3 56.6,41.3 61.5,41.3 66.4,41.4 71.2,41.6 76.1,42.0 81.0,42.7 85.9,43.9 90.7,45.7 95.6,48.3 100.5,51.8 105.4,56.3 110.2,61.7 115.1,67.7 120.0,74.0 124.9,80.0 129.8,85.1 134.6,88.8 139.5,90.6 144.4,90.3 149.3,87.9 154.1,83.7 159.0,78.3 163.9,72.1 168.8,65.9 173.6,60.0 178.5,54.9 183.4,50.6 188.3,47.4 193.1,45.1 198.0,43.5 202.9,42.5 207.8,41.8 212.6,41.5 217.5,41.4 217.5,64.0 212.6,64.5 207.8,65.2 202.9,66.3 198.0,67.9 193.1,70.2 188.3,73.3 183.4,77.4 178.5,82.6 173.6,88.7 168.8,95.5 163.9,102.7 159.0,109.7 154.1,115.8 149.3,120.4 144.4,123.1 139.5,123.5 134.6,121.5 129.8,117.4 124.9,111.6 120.0,104.9 115.1,97.7 110.2,90.7 105.4,84.3 100.5,78.9 95.6,74.4 90.7,71.0 85.9,68.5 81.0,66.7 76.1,65.5 71.2,64.7 66.4,64.2 61.5,63.8 56.6,63.6 51.7,63.5 46.9,63.4 42.0,63.4 37.1,63.4 32.2,63.3 27.4,63.3 22.5,63.3" fill="#DCE6F5"/><line x1="14.0" y1="52.4" x2="226.0" y2="52.4" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 3"/><path d="M22.5,52.4 L27.4,52.4 L32.2,52.4 L37.1,52.4 L42.0,52.4 L46.9,52.4 L51.7,52.4 L56.6,52.5 L61.5,52.6 L66.4,52.8 L71.2,53.1 L76.1,53.7 L81.0,54.7 L85.9,56.2 L90.7,58.4 L95.6,61.4 L100.5,65.3 L105.4,70.3 L110.2,76.2 L115.1,82.7 L120.0,89.4 L124.9,95.8 L129.8,101.3 L134.6,105.1 L139.5,107.0 L144.4,106.7 L149.3,104.2 L154.1,99.7 L159.0,94.0 L163.9,87.4 L168.8,80.7 L173.6,74.3 L178.5,68.7 L183.4,64.0 L188.3,60.4 L193.1,57.6 L198.0,55.7 L202.9,54.4 L207.8,53.5 L212.6,53.0 L217.5,52.7" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Below zero in one range</h3><p>These data prefer the baseline specifically in that risk range. Check whether you edited there on purpose or caused a side effect.</p><p class="sg-shape__do">Split the gap by year or channel with by= and record the cost if intentional.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Crosses zero: wins on one side and loses on the other"><polygon points="22.5,21.7 27.4,21.9 32.2,22.5 37.1,23.3 42.0,24.4 46.9,25.7 51.7,27.3 56.6,29.2 61.5,31.4 66.4,33.7 71.2,36.3 76.1,39.1 81.0,42.0 85.9,45.2 90.7,48.5 95.6,51.9 100.5,55.4 105.4,59.0 110.2,62.7 115.1,66.4 120.0,70.2 124.9,73.7 129.8,77.3 134.6,80.8 139.5,84.2 144.4,87.5 149.3,90.7 154.1,93.8 159.0,96.8 163.9,99.6 168.8,102.2 173.6,104.5 178.5,106.7 183.4,108.7 188.3,110.3 193.1,111.8 198.0,113.0 202.9,113.9 207.8,114.5 212.6,114.8 217.5,114.9 217.5,143.3 212.6,143.1 207.8,142.5 202.9,141.7 198.0,140.6 193.1,139.3 188.3,137.7 183.4,135.8 178.5,133.6 173.6,131.3 168.8,128.7 163.9,125.9 159.0,123.0 154.1,119.8 149.3,116.5 144.4,113.1 139.5,109.6 134.6,106.0 129.8,102.3 124.9,98.6 120.0,94.8 115.1,91.3 110.2,87.7 105.4,84.2 100.5,80.8 95.6,77.5 90.7,74.3 85.9,71.2 81.0,68.2 76.1,65.4 71.2,62.8 66.4,60.5 61.5,58.3 56.6,56.3 51.7,54.7 46.9,53.2 42.0,52.0 37.1,51.1 32.2,50.5 27.4,50.2 22.5,50.1" fill="#DCE6F5"/><line x1="14.0" y1="82.5" x2="226.0" y2="82.5" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 3"/><path d="M22.5,35.9 L27.4,36.1 L32.2,36.5 L37.1,37.2 L42.0,38.2 L46.9,39.5 L51.7,41.0 L56.6,42.8 L61.5,44.8 L66.4,47.1 L71.2,49.6 L76.1,52.2 L81.0,55.1 L85.9,58.2 L90.7,61.4 L95.6,64.7 L100.5,68.1 L105.4,71.6 L110.2,75.2 L115.1,78.8 L120.0,82.5 L124.9,86.2 L129.8,89.8 L134.6,93.4 L139.5,96.9 L144.4,100.3 L149.3,103.6 L154.1,106.8 L159.0,109.9 L163.9,112.8 L168.8,115.4 L173.6,117.9 L178.5,120.2 L183.4,122.2 L188.3,124.0 L193.1,125.5 L198.0,126.8 L202.9,127.8 L207.8,128.5 L212.6,128.9 L217.5,129.1" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Crosses zero</h3><p>The winner flips across cut-offs: different Bregman scores weight different parts of the curve and can disagree.</p><p class="sg-shape__do">Inspect power_sweep and decide which predicted-risk region matters most.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Band straddles zero everywhere and overall t is small"><polygon points="22.5,61.2 27.4,60.0 32.2,58.9 37.1,57.9 42.0,57.0 46.9,56.3 51.7,55.6 56.6,55.2 61.5,54.9 66.4,54.7 71.2,54.7 76.1,54.8 81.0,55.1 85.9,55.4 90.7,55.9 95.6,56.4 100.5,57.0 105.4,57.6 110.2,58.2 115.1,58.8 120.0,59.4 124.9,59.9 129.8,60.3 134.6,60.6 139.5,60.9 144.4,61.0 149.3,61.0 154.1,61.0 159.0,60.8 163.9,60.6 168.8,60.3 173.6,60.0 178.5,59.7 183.4,59.3 188.3,59.0 193.1,58.7 198.0,58.5 202.9,58.3 207.8,58.3 212.6,58.4 217.5,58.6 217.5,98.6 212.6,99.4 207.8,100.3 202.9,101.3 198.0,102.3 193.1,103.5 188.3,104.6 183.4,105.8 178.5,106.9 173.6,108.0 168.8,109.0 163.9,109.9 159.0,110.7 154.1,111.3 149.3,111.8 144.4,112.2 139.5,112.3 134.6,112.4 129.8,112.2 124.9,111.9 120.0,111.4 115.1,110.8 110.2,110.1 105.4,109.4 100.5,108.5 95.6,107.6 90.7,106.7 85.9,105.8 81.0,104.9 76.1,104.1 71.2,103.3 66.4,102.6 61.5,102.1 56.6,101.6 51.7,101.3 46.9,101.0 42.0,100.9 37.1,100.9 32.2,100.9 27.4,101.1 22.5,101.3" fill="#DCE6F5"/><line x1="14.0" y1="82.5" x2="226.0" y2="82.5" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 3"/><path d="M22.5,81.2 L27.4,80.5 L32.2,79.9 L37.1,79.4 L42.0,79.0 L46.9,78.6 L51.7,78.5 L56.6,78.4 L61.5,78.5 L66.4,78.7 L71.2,79.0 L76.1,79.4 L81.0,80.0 L85.9,80.6 L90.7,81.3 L95.6,82.0 L100.5,82.8 L105.4,83.5 L110.2,84.2 L115.1,84.8 L120.0,85.4 L124.9,85.9 L129.8,86.2 L134.6,86.5 L139.5,86.6 L144.4,86.6 L149.3,86.4 L154.1,86.1 L159.0,85.7 L163.9,85.2 L168.8,84.6 L173.6,84.0 L178.5,83.3 L183.4,82.5 L188.3,81.8 L193.1,81.1 L198.0,80.4 L202.9,79.8 L207.8,79.3 L212.6,78.9 L217.5,78.6" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Band straddles zero, overall t is small</h3><p>Within luck across all cut-offs and on the integrated deviance: these data cannot separate the two models.</p><p class="sg-shape__do">Keep the simpler model, or take the edit as free on these rows.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Band straddles zero everywhere yet curve stays above zero and overall t is large"><polygon points="22.5,63.1 27.4,61.2 32.2,59.5 37.1,57.9 42.0,56.5 46.9,55.2 51.7,54.0 56.6,52.8 61.5,51.7 66.4,50.8 71.2,49.9 76.1,49.0 81.0,48.3 85.9,47.7 90.7,47.1 95.6,46.6 100.5,46.2 105.4,45.9 110.2,45.7 115.1,45.6 120.0,45.5 124.9,45.6 129.8,45.7 134.6,45.9 139.5,46.2 144.4,46.6 149.3,47.1 154.1,47.7 159.0,48.3 163.9,49.0 168.8,49.9 173.6,50.8 178.5,51.7 183.4,52.8 188.3,54.0 193.1,55.2 198.0,56.5 202.9,57.9 207.8,59.5 212.6,61.2 217.5,63.1 217.5,116.6 212.6,115.4 207.8,114.5 202.9,113.7 198.0,113.0 193.1,112.4 188.3,111.8 183.4,111.3 178.5,110.9 173.6,110.5 168.8,110.1 163.9,109.8 159.0,109.5 154.1,109.3 149.3,109.1 144.4,108.9 139.5,108.8 134.6,108.7 129.8,108.6 124.9,108.5 120.0,108.5 115.1,108.5 110.2,108.6 105.4,108.7 100.5,108.8 95.6,108.9 90.7,109.1 85.9,109.3 81.0,109.5 76.1,109.8 71.2,110.1 66.4,110.5 61.5,110.9 56.6,111.3 51.7,111.8 46.9,112.4 42.0,113.0 37.1,113.7 32.2,114.5 27.4,115.4 22.5,116.6" fill="#DCE6F5"/><line x1="14.0" y1="96.2" x2="226.0" y2="96.2" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 3"/><path d="M22.5,105.4 L27.4,104.0 L32.2,102.9 L37.1,102.0 L42.0,101.1 L46.9,100.4 L51.7,99.7 L56.6,99.0 L61.5,98.5 L66.4,98.0 L71.2,97.5 L76.1,97.1 L81.0,96.7 L85.9,96.4 L90.7,96.1 L95.6,95.8 L100.5,95.6 L105.4,95.5 L110.2,95.4 L115.1,95.3 L120.0,95.3 L124.9,95.3 L129.8,95.4 L134.6,95.5 L139.5,95.6 L144.4,95.8 L149.3,96.1 L154.1,96.4 L159.0,96.7 L163.9,97.1 L168.8,97.5 L173.6,98.0 L178.5,98.5 L183.4,99.0 L188.3,99.7 L193.1,100.4 L198.0,101.1 L202.9,102.0 L207.8,102.9 L212.6,104.0 L217.5,105.4" fill="none" stroke="#6A95CB" stroke-width="1.1" stroke-dasharray="3 3"/><path d="M22.5,74.4 L27.4,72.6 L32.2,71.0 L37.1,69.6 L42.0,68.4 L46.9,67.2 L51.7,66.1 L56.6,65.1 L61.5,64.2 L66.4,63.3 L71.2,62.5 L76.1,61.8 L81.0,61.2 L85.9,60.6 L90.7,60.1 L95.6,59.7 L100.5,59.4 L105.4,59.1 L110.2,58.9 L115.1,58.8 L120.0,58.7 L124.9,58.8 L129.8,58.9 L134.6,59.1 L139.5,59.4 L144.4,59.7 L149.3,60.1 L154.1,60.6 L159.0,61.2 L163.9,61.8 L168.8,62.5 L173.6,63.3 L178.5,64.2 L183.4,65.1 L188.3,66.1 L193.1,67.2 L198.0,68.4 L202.9,69.6 L207.8,71.0 L212.6,72.6 L217.5,74.4" fill="none" stroke="#6A95CB" stroke-width="1.1" stroke-dasharray="3 3"/><path d="M22.5,89.9 L27.4,88.3 L32.2,87.0 L37.1,85.8 L42.0,84.7 L46.9,83.8 L51.7,82.9 L56.6,82.1 L61.5,81.3 L66.4,80.6 L71.2,80.0 L76.1,79.4 L81.0,78.9 L85.9,78.5 L90.7,78.1 L95.6,77.8 L100.5,77.5 L105.4,77.3 L110.2,77.1 L115.1,77.0 L120.0,77.0 L124.9,77.0 L129.8,77.1 L134.6,77.3 L139.5,77.5 L144.4,77.8 L149.3,78.1 L154.1,78.5 L159.0,78.9 L163.9,79.4 L168.8,80.0 L173.6,80.6 L178.5,81.3 L183.4,82.1 L188.3,82.9 L193.1,83.8 L198.0,84.7 L202.9,85.8 L207.8,87.0 L212.6,88.3 L217.5,89.9" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Band touches zero, yet overall t is large</h3><p>A band that never clears zero is not &ldquo;no difference&rdquo; when the overall score line&#x27;s t is large: a small diffuse gain adds up across cut-offs.</p><p class="sg-shape__do">Read the overall score line beside the band; the integrated gain is real.</p></div>
</div>
```

## How to draw it

`superglm.compare` (and `SuperGLM.compare`) works on any pair of `SuperGLM`,
`SuperLSS`, `Splice`, `Forecast`, or arrays of stored predictions on the same
rows. Pass `clusters=` when policies repeat across years, and `by=` to split
the gap by year, region or channel.

```python
import superglm as sg

# Rate models: y_held is claims per policy-year; for count models pass
# claim counts with offset=np.log(exposure_held) and exposure=exposure_held
result = sg.compare(
    model_with_bm,
    model_without_bm,
    X_held,
    y_held,
    sample_weight=exposure_held,
    murphy="mean",
    by="Region",
)

# Overall paired score difference (below zero prefers model_with_bm)
print(result.overall)

# Murphy curve: plot gain = -result.murphy.difference with +/- sup_t * difference_se
m = result.murphy
gain = -m.difference
half_width = m.sup_t * m.difference_se

# Power sweep across squared error, Poisson, Tweedie 1.1..1.9 and Gamma
for entry in result.power_sweep:
    print(entry["power"], entry["score"], entry["mean_diff"], entry["t"], entry["heavy_tail"])
```

## Say it like this

```{raw} html
<div class="sg-say">
  <p>&ldquo;Every point along the bottom is a decision cut-off; above zero, these held-out rows prefer the model with BonusMalus at that cut-off.&rdquo;</p>
  <p>&ldquo;The shaded ribbon is a 95% sup-t simultaneous band (3.148 standard errors, not 1.96), and it clears zero at 50 of 61 cut-offs — peaking at 0.007080 at cut-off 0.0801.&rdquo;</p>
  <p>&ldquo;A sup-t band that never clears zero is not &lsquo;no difference&rsquo; when the overall score line&#x27;s t is large; here overall Poisson deviance improves by -0.014580 per policy-year (t = -14.46) and wins across every Tweedie power from 1.0 to 1.9.&rdquo;</p>
  <p>&ldquo;For a manual edit, this curve is the edit&#x27;s cost on these data, not a verdict: split it by year or channel with by= to tell local bias apart from a stable pattern.&rdquo;</p>
</div>
```

<details class="sg-deeper">
<summary>Deeper: how it is built</summary>

1. **Elementary scores for the mean.** Every consistent Bregman score $S_\phi(x, y)$ for the mean is a weighted integral of elementary scores over cut-offs $\theta$: $L_\theta(x, y) = |y - \theta|\,(\mathbf{1}\{y \le \theta < x\} + \mathbf{1}\{x \le \theta < y\})$ (Wüthrich 2026, eqs. 5.9–5.12; twice Ehm et al. 2016's expectile elementary score at $\alpha = \frac{1}{2}$). Integrating $L_\theta$ against weight $1$ gives half the squared error, against $2/\theta$ gives Poisson deviance, and against $2\theta^{-p}$ gives Tweedie($p$) deviance. Averaging $L_\theta$ per unit of exposure weight ensures the area under the curve matches the exposure-weighted deviance difference.
2. **Count grid size.** For count models, `sg.compare(..., murphy="mean")` uses 61 cut-offs across the central 99% of pooled predictions (against 101 for continuous outcomes) so the curve reads cleanly without affecting the integrated deviance scores.
3. **Sup-t simultaneous band.** Rather than plotting pointwise $\pm 1.96\,\mathrm{SE}$ bars across 61 cut-offs (where equal models leave the band somewhere more than 40% of the time), `compare` forms the HC1 (or cluster-robust CV1 with `clusters=`) covariance matrix $\hat V$ of the elementary-score differences across all cut-offs and simulates $\max_j |Z_j| / \sqrt{\hat V_{jj}}$ for $Z \sim \mathcal{N}(0, \hat V)$ to obtain the 95% sup-t critical value (Montiel Olea and Plagborg-Møller 2019, Algorithm 1). Equal models remain inside the band everywhere in at least 95% of books.
4. **Heavy-tail caution.** Asymptotic normality of paired mean differences fails when the score differences have infinite variance (tail index $\ge \frac{1}{2}$; Frederiksen, Matsui and Pedersen 2026). `compare` checks a Hill tail-shape estimate on the top $\sqrt{n}$ weighted contributions and flags `heavy_tail=True` with a note whenever the tail shape reaches $0.5$.
5. **Sources.** Ehm, W., Gneiting, T., Jordan, A., and Krüger, F. (2016). Of quantiles and expectiles: consistent scoring functions, Choquet representations and forecast rankings. *JRSS-B*, 78(3), 505–562; Wüthrich, M. V. (2026). Auto-calibration, balance property, and Murphy diagrams in insurance (arXiv:2609.26445, §5.1.2); Montiel Olea, J. L., and Plagborg-Møller, M. (2019). Simultaneous confidence bands: theory, implementation, and an application to SVARs. *Journal of Applied Econometrics*, 34(1), 1–17; Fissler, T., Lorentzen, C., and Mayer, M. (2023). Model comparison and calibration assessment (arXiv:2202.12780); Frederiksen, A. H., Matsui, M., and Pedersen, M. S. (2026). Heavy-tailed forecast evaluation (arXiv:2605.16866).
6. **Reproducing the numbers.** Run `docs/scripts/model_checks_mean_figures.py`.

</details>

## Next steps

- [Read a reliability diagram](read-reliability-diagram.md)
- [Compare an old model with new data](compare-an-old-model-with-new-data.md)
- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
- [Compare models on holdout](compare-models-on-holdout.md)
