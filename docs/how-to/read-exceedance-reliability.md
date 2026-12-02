# Read an exceedance reliability diagram

When a severity model says a claim has a 6% chance of exceeding 10,000, does it exceed 10,000 about 6% of the time? The CORP reliability diagram checks predicted exceedance probabilities without asking you to pick bins.

**What this figure shows (simulated book).** A `LogNormalLS` model fitted to 8,813 simulated training claims with driver age in Mean and one constant CV (scale) across all ages, evaluated on 8,846 held-out claims at threshold 10,000 with `SuperLSS.calibration` and `superglm.plotting.plot_calibration`. Hover or click any note to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/exceedance_reliability.png" width="1620" height="1170" alt="Four-panel calibration figure from plot_calibration on 8,846 simulated held-out claims at threshold 10,000: interval coverage, tail exceedance counts by decile, quantile calibration, and the CORP exceedance reliability staircase.">
      <svg class="sg-marked__overlay" viewBox="0 0 1620 1170" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes"></ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1620,
  "height": 1170,
  "rings": [
    {
      "id": 1,
      "kind": "problem",
      "cx": 1431,
      "cy": 865,
      "rx": 91,
      "ry": 72,
      "r": 0,
      "bx": 1314,
      "by": 853,
      "title": "Top forecasts under-predict large claims",
      "body": "Bottom-right panel: predicted exceedance probabilities cap at 6.7%, while the recalibrated staircase climbs out of the 95% consistency band to 12.8% over 156 claims. Across the whole curve, 2,034 claims (23.0%) sit outside the band because one constant CV misses young drivers' wider spread."
    },
    {
      "id": 2,
      "kind": "fine",
      "cx": 1059,
      "cy": 988,
      "rx": 122,
      "ry": 39,
      "r": 0,
      "bx": 1059,
      "by": 923,
      "title": "Lower forecasts track the diagonal",
      "body": "From 2.9% up to about 4.5%, the staircase hugs the dashed diagonal inside the shaded consistency band. For ordinary-risk drivers, the predicted chance of a claim over 10,000 matches what happened."
    },
    {
      "id": 3,
      "kind": "ignore",
      "cx": 1509,
      "cy": 741,
      "rx": 26,
      "ry": 67,
      "r": 0,
      "bx": 1457,
      "by": 745,
      "title": "Ignore: sparse right-edge spike",
      "body": "Right at the 6.7% ceiling, a handful of claims push the final step up to 33.3% and the band blows open vertically. Do not judge the model from that tiny right-hand sliver alone; ring 1 already shows the real miss over 156 claims."
    },
    {
      "id": 4,
      "kind": "note",
      "cx": 449,
      "cy": 246,
      "rx": 255,
      "ry": 64,
      "r": -29,
      "bx": 284,
      "by": 164,
      "title": "Overall coverage looks fine; look at the tail panel anyway",
      "body": "Top-left panel: the 50% interval holds 52.2% of claims and the 90% interval holds 90.4% (bottom-left quantile exceedance reads 48.9% and 9.1%). Those book-wide checks look calm while the exceedance reliability panel catches the tail defect."
    },
    {
      "id": 5,
      "kind": "note",
      "cx": 1496,
      "cy": 420,
      "rx": 44,
      "ry": 63,
      "r": 0,
      "bx": 1426,
      "by": 392,
      "title": "The same miss in claim counts",
      "body": "Top-right panel: across all 8,846 held-out claims, 346 exceeded 10,000 against 311.5 expected (SE 17.3). In the highest decile (d10) alone, 77 claims exceeded 10,000 against 49.3 expected (SE 6.8)."
    }
  ]
}
  </script>
  <noscript>
    <p class="sg-marked__noscript-note">JavaScript is off, so the numbered rings are not drawn on the chart. Each numbered note still describes the matching region of the figure above:</p>
    <ol class="sg-marked__notes sg-marked__notes--static">
      <li class="sg-marked__item" data-kind="problem" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Top forecasts under-predict large claims</strong><span class="sg-marked__tag">problem</span></div><p>Bottom-right panel: predicted exceedance probabilities cap at 6.7%, while the recalibrated staircase climbs out of the 95% consistency band to 12.8% over 156 claims. Across the whole curve, 2,034 claims (23.0%) sit outside the band because one constant CV misses young drivers&#x27; wider spread.</p></div></li>
      <li class="sg-marked__item" data-kind="fine" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Lower forecasts track the diagonal</strong><span class="sg-marked__tag">fine</span></div><p>From 2.9% up to about 4.5%, the staircase hugs the dashed diagonal inside the shaded consistency band. For ordinary-risk drivers, the predicted chance of a claim over 10,000 matches what happened.</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Ignore: sparse right-edge spike</strong><span class="sg-marked__tag">ignore</span></div><p>Right at the 6.7% ceiling, a handful of claims push the final step up to 33.3% and the band blows open vertically. Do not judge the model from that tiny right-hand sliver alone; ring 1 already shows the real miss over 156 claims.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Overall coverage looks fine; look at the tail panel anyway</strong><span class="sg-marked__tag">note</span></div><p>Top-left panel: the 50% interval holds 52.2% of claims and the 90% interval holds 90.4% (bottom-left quantile exceedance reads 48.9% and 9.1%). Those book-wide checks look calm while the exceedance reliability panel catches the tail defect.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="5"><span class="sg-marked__dot" aria-hidden="true">5</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>The same miss in claim counts</strong><span class="sg-marked__tag">note</span></div><p>Top-right panel: across all 8,846 held-out claims, 346 exceeded 10,000 against 311.5 expected (SE 17.3). In the highest decile (d10) alone, 77 claims exceeded 10,000 against 49.3 expected (SE 6.8).</p></div></li>
    </ol>
  </noscript>
</div>
```

## Six shapes you will see

The shaded band is where a calibrated forecast's staircase lands 95% of the time (step by step). Dashed is perfect calibration; the staircase is the model.

```{raw} html
<div class="sg-shapes">
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="On the diagonal inside the band"><polygon points="22.5,137.2 27.4,134.0 32.2,130.8 37.1,127.5 42.0,124.2 46.9,120.9 51.7,117.5 56.6,114.2 61.5,110.8 66.4,107.4 71.2,104.0 76.1,100.5 81.0,97.1 85.9,93.6 90.7,90.1 95.6,86.6 100.5,83.1 105.4,79.5 110.2,76.0 115.1,72.4 120.0,68.8 124.9,65.2 129.8,61.5 134.6,57.9 139.5,54.2 144.4,50.5 149.3,46.8 154.1,43.1 159.0,39.4 163.9,35.6 168.8,31.9 173.6,28.1 178.5,24.3 183.4,20.5 188.3,16.7 193.1,14.0 198.0,14.0 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,45.5 212.6,47.9 207.8,50.3 202.9,52.7 198.0,55.2 193.1,57.6 188.3,60.1 183.4,62.6 178.5,65.1 173.6,67.6 168.8,70.1 163.9,72.6 159.0,75.2 154.1,77.8 149.3,80.4 144.4,83.0 139.5,85.6 134.6,88.2 129.8,90.9 124.9,93.5 120.0,96.2 115.1,98.9 110.2,101.7 105.4,104.4 100.5,107.1 95.6,109.9 90.7,112.7 85.9,115.5 81.0,118.3 76.1,121.2 71.2,124.0 66.4,126.9 61.5,129.8 56.6,132.8 51.7,135.7 46.9,138.7 42.0,141.6 37.1,144.6 32.2,147.7 27.4,150.7 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,135.0 L46.9,135.0 L46.9,121.4 L71.2,121.4 L71.2,108.9 L95.6,108.9 L95.6,90.6 L120.0,90.6 L120.0,71.9 L144.4,71.9 L144.4,58.8 L168.8,58.8 L168.8,45.9 L193.1,45.9 L193.1,27.2 L217.5,27.2" fill="none" stroke="#2E5AAC" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>On the diagonal, inside the band</h3><p>Predicted exceedance probabilities match realised exceedance rates across the range.</p><p class="sg-shape__do">No calibration fix needed.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Whole staircase above the diagonal"><polygon points="22.5,137.2 27.4,134.0 32.2,130.8 37.1,127.5 42.0,124.2 46.9,120.9 51.7,117.5 56.6,114.2 61.5,110.8 66.4,107.4 71.2,104.0 76.1,100.5 81.0,97.1 85.9,93.6 90.7,90.1 95.6,86.6 100.5,83.1 105.4,79.5 110.2,76.0 115.1,72.4 120.0,68.8 124.9,65.2 129.8,61.5 134.6,57.9 139.5,54.2 144.4,50.5 149.3,46.8 154.1,43.1 159.0,39.4 163.9,35.6 168.8,31.9 173.6,28.1 178.5,24.3 183.4,20.5 188.3,16.7 193.1,14.0 198.0,14.0 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,45.5 212.6,47.9 207.8,50.3 202.9,52.7 198.0,55.2 193.1,57.6 188.3,60.1 183.4,62.6 178.5,65.1 173.6,67.6 168.8,70.1 163.9,72.6 159.0,75.2 154.1,77.8 149.3,80.4 144.4,83.0 139.5,85.6 134.6,88.2 129.8,90.9 124.9,93.5 120.0,96.2 115.1,98.9 110.2,101.7 105.4,104.4 100.5,107.1 95.6,109.9 90.7,112.7 85.9,115.5 81.0,118.3 76.1,121.2 71.2,124.0 66.4,126.9 61.5,129.8 56.6,132.8 51.7,135.7 46.9,138.7 42.0,141.6 37.1,144.6 32.2,147.7 27.4,150.7 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,113.0 L46.9,113.0 L46.9,97.2 L71.2,97.2 L71.2,81.5 L95.6,81.5 L95.6,65.7 L120.0,65.7 L120.0,50.0 L144.4,50.0 L144.4,34.2 L168.8,34.2 L168.8,18.5 L193.1,18.5 L193.1,14.0 L217.5,14.0" fill="none" stroke="#D6402B" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Whole staircase above the diagonal</h3><p>Large claims happen more often than predicted at every forecast level.</p><p class="sg-shape__do">Check the tail family or widen CV.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Whole staircase below the diagonal"><polygon points="22.5,137.2 27.4,134.0 32.2,130.8 37.1,127.5 42.0,124.2 46.9,120.9 51.7,117.5 56.6,114.2 61.5,110.8 66.4,107.4 71.2,104.0 76.1,100.5 81.0,97.1 85.9,93.6 90.7,90.1 95.6,86.6 100.5,83.1 105.4,79.5 110.2,76.0 115.1,72.4 120.0,68.8 124.9,65.2 129.8,61.5 134.6,57.9 139.5,54.2 144.4,50.5 149.3,46.8 154.1,43.1 159.0,39.4 163.9,35.6 168.8,31.9 173.6,28.1 178.5,24.3 183.4,20.5 188.3,16.7 193.1,14.0 198.0,14.0 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,45.5 212.6,47.9 207.8,50.3 202.9,52.7 198.0,55.2 193.1,57.6 188.3,60.1 183.4,62.6 178.5,65.1 173.6,67.6 168.8,70.1 163.9,72.6 159.0,75.2 154.1,77.8 149.3,80.4 144.4,83.0 139.5,85.6 134.6,88.2 129.8,90.9 124.9,93.5 120.0,96.2 115.1,98.9 110.2,101.7 105.4,104.4 100.5,107.1 95.6,109.9 90.7,112.7 85.9,115.5 81.0,118.3 76.1,121.2 71.2,124.0 66.4,126.9 61.5,129.8 56.6,132.8 51.7,135.7 46.9,138.7 42.0,141.6 37.1,144.6 32.2,147.7 27.4,150.7 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,146.9 L46.9,146.9 L46.9,146.5 L71.2,146.5 L71.2,130.8 L95.6,130.8 L95.6,115.0 L120.0,115.0 L120.0,99.3 L144.4,99.3 L144.4,83.5 L168.8,83.5 L168.8,67.8 L193.1,67.8 L193.1,52.0 L217.5,52.0" fill="none" stroke="#D6402B" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Whole staircase below the diagonal</h3><p>The model over-predicts the chance of exceeding the threshold everywhere.</p><p class="sg-shape__do">Tail is too heavy or CV is too wide; review family choice.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Leaves the band at the top end"><polygon points="22.5,137.2 27.4,134.0 32.2,130.8 37.1,127.5 42.0,124.2 46.9,120.9 51.7,117.5 56.6,114.2 61.5,110.8 66.4,107.4 71.2,104.0 76.1,100.5 81.0,97.1 85.9,93.6 90.7,90.1 95.6,86.6 100.5,83.1 105.4,79.5 110.2,76.0 115.1,72.4 120.0,68.8 124.9,65.2 129.8,61.5 134.6,57.9 139.5,54.2 144.4,50.5 149.3,46.8 154.1,43.1 159.0,39.4 163.9,35.6 168.8,31.9 173.6,28.1 178.5,24.3 183.4,20.5 188.3,16.7 193.1,14.0 198.0,14.0 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,45.5 212.6,47.9 207.8,50.3 202.9,52.7 198.0,55.2 193.1,57.6 188.3,60.1 183.4,62.6 178.5,65.1 173.6,67.6 168.8,70.1 163.9,72.6 159.0,75.2 154.1,77.8 149.3,80.4 144.4,83.0 139.5,85.6 134.6,88.2 129.8,90.9 124.9,93.5 120.0,96.2 115.1,98.9 110.2,101.7 105.4,104.4 100.5,107.1 95.6,109.9 90.7,112.7 85.9,115.5 81.0,118.3 76.1,121.2 71.2,124.0 66.4,126.9 61.5,129.8 56.6,132.8 51.7,135.7 46.9,138.7 42.0,141.6 37.1,144.6 32.2,147.7 27.4,150.7 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,137.6 L46.9,137.6 L46.9,121.9 L71.2,121.9 L71.2,106.1 L95.6,106.1 L95.6,90.4 L120.0,90.4 L120.0,74.6 L144.4,74.6 L144.4,50.6 L168.8,50.6 L168.8,16.7 L193.1,16.7 L193.1,14.0 L217.5,14.0" fill="none" stroke="#D6402B" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Leaves the band at the top end</h3><p>The riskiest segment exceeds the threshold far more often than predicted, as in ring 1.</p><p class="sg-shape__do">Let CV or tail parameters vary with the missing risk factor.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Flatter than the diagonal"><polygon points="22.5,137.2 27.4,134.0 32.2,130.8 37.1,127.5 42.0,124.2 46.9,120.9 51.7,117.5 56.6,114.2 61.5,110.8 66.4,107.4 71.2,104.0 76.1,100.5 81.0,97.1 85.9,93.6 90.7,90.1 95.6,86.6 100.5,83.1 105.4,79.5 110.2,76.0 115.1,72.4 120.0,68.8 124.9,65.2 129.8,61.5 134.6,57.9 139.5,54.2 144.4,50.5 149.3,46.8 154.1,43.1 159.0,39.4 163.9,35.6 168.8,31.9 173.6,28.1 178.5,24.3 183.4,20.5 188.3,16.7 193.1,14.0 198.0,14.0 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,45.5 212.6,47.9 207.8,50.3 202.9,52.7 198.0,55.2 193.1,57.6 188.3,60.1 183.4,62.6 178.5,65.1 173.6,67.6 168.8,70.1 163.9,72.6 159.0,75.2 154.1,77.8 149.3,80.4 144.4,83.0 139.5,85.6 134.6,88.2 129.8,90.9 124.9,93.5 120.0,96.2 115.1,98.9 110.2,101.7 105.4,104.4 100.5,107.1 95.6,109.9 90.7,112.7 85.9,115.5 81.0,118.3 76.1,121.2 71.2,124.0 66.4,126.9 61.5,129.8 56.6,132.8 51.7,135.7 46.9,138.7 42.0,141.6 37.1,144.6 32.2,147.7 27.4,150.7 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,110.1 L46.9,110.1 L46.9,103.0 L71.2,103.0 L71.2,95.9 L95.6,95.9 L95.6,88.8 L120.0,88.8 L120.0,81.7 L144.4,81.7 L144.4,74.6 L168.8,74.6 L168.8,67.5 L193.1,67.5 L193.1,60.4 L217.5,60.4" fill="none" stroke="#D6402B" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Flatter than the diagonal</h3><p>Extreme forecasts are over-confident: high predictions are too high and low ones too low.</p><p class="sg-shape__do">Smooth more or check for overfitting.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Wide band at the sparse end"><polygon points="22.5,138.7 27.4,135.5 32.2,132.4 37.1,129.2 42.0,126.1 46.9,122.9 51.7,119.8 56.6,116.6 61.5,113.5 66.4,110.3 71.2,107.2 76.1,104.0 81.0,100.9 85.9,97.7 90.7,94.6 95.6,91.4 100.5,88.3 105.4,85.1 110.2,82.0 115.1,78.8 120.0,75.6 124.9,72.5 129.8,69.3 134.6,65.9 139.5,62.3 144.4,58.6 149.3,54.8 154.1,50.9 159.0,47.0 163.9,43.1 168.8,39.1 173.6,35.1 178.5,31.1 183.4,27.0 188.3,23.0 193.1,18.9 198.0,14.7 202.9,14.0 207.8,14.0 212.6,14.0 217.5,14.0 217.5,40.9 212.6,43.0 207.8,45.2 202.9,47.3 198.0,49.4 193.1,51.6 188.3,53.8 183.4,56.0 178.5,58.3 173.6,60.5 168.8,62.9 163.9,65.2 159.0,67.6 154.1,70.0 149.3,72.4 144.4,74.9 139.5,77.5 134.6,80.2 129.8,83.0 124.9,86.2 120.0,89.3 115.1,92.5 110.2,95.7 105.4,98.8 100.5,102.0 95.6,105.1 90.7,108.3 85.9,111.4 81.0,114.6 76.1,117.7 71.2,120.9 66.4,124.0 61.5,127.2 56.6,130.3 51.7,133.5 46.9,136.6 42.0,139.8 37.1,142.9 32.2,146.1 27.4,149.2 22.5,151.0" fill="#DCE6F5"/><line x1="14.0" y1="151.0" x2="226.0" y2="14.0" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><path d="M22.5,137.6 L46.9,137.6 L46.9,121.9 L71.2,121.9 L71.2,106.1 L95.6,106.1 L95.6,90.4 L120.0,90.4 L120.0,74.6 L144.4,74.6 L144.4,58.9 L168.8,58.9 L168.8,41.9 L193.1,41.9 L193.1,24.9 L217.5,24.9" fill="none" stroke="#2E5AAC" stroke-width="2.6"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Band blows open at one end</h3><p>Very few claims received forecasts in that region, so luck dominates that step.</p><p class="sg-shape__do">Do not act on that corner alone; collect more data or check nearby steps.</p></div>
</div>
```

## How to draw it

```python
from superglm.plotting import plot_calibration

cal = model.calibration(X_held, y_held, thresholds=(10_000.0,), seed=13)
fig = plot_calibration(cal)
# Optional: zoom the reliability panel (bottom right) when a sparse edge stretches y
fig.axes[3].set_ylim(-0.008, 0.21)
```

## Say it like this

```{raw} html
<div class="sg-say">
  <p>&ldquo;Each step is a group of claims the data grouped for us, with no arbitrary bin count.&rdquo;</p>
  <p>&ldquo;On the diagonal, claims exceed 10,000 as often as the model predicts; above the shaded band, they exceed it more often than luck explains.&rdquo;</p>
  <p>&ldquo;Book-wide coverage looks healthy here (90.4% at nominal 90%), yet the top forecasts cap at 6.7% while 12.8% actually cross 10,000 — that is why we check exceedance reliability.&rdquo;</p>
  <p>&ldquo;That thin spike at the far right has only a handful of claims; the real evidence is the flat step beside it covering 156 claims.&rdquo;</p>
</div>
```

<details class="sg-deeper">
<summary>Deeper: how it is built</summary>

1. **The staircase (PAV isotonic regression).** Sort held-out claims by their predicted exceedance probability $p_i = \hat P(Y_i > u \mid x_i)$ and record the indicator $e_i = \mathbf{1}\{Y_i > u\}$. Pool-adjacent-violators (PAV) finds the non-decreasing recalibrated probabilities $\hat q_i$ that minimise squared error (Brier score), letting the data choose the grouping with no tuning parameters.
2. **The consistency band.** Assuming the original predictions $p_i$ are perfectly calibrated, draw synthetic outcomes $e_i^* \sim \mathrm{Bernoulli}(p_i)$ repeatedly and refit the isotonic staircase each time. The shaded band is the pointwise 95% envelope of those redrawn staircases. Because it is pointwise across steps, one small touch outside can happen by chance; a run of steps or a high-count block clear of the band is evidence of miscalibration.
3. **Why four panels sit together.** `plot_calibration` pairs exceedance reliability with interval coverage, expected-versus-realised tail counts (with Poisson-binomial standard errors) and quantile calibration so you can see whether a defect is book-wide or confined to large losses.
4. **Source.** Dimitriadis, T., Gneiting, T., and Jordan, A. I. (2021). Stable reliability diagrams for probabilistic classifiers. *Proceedings of the National Academy of Sciences*, 118(8), e2016191118 (doi:10.1073/pnas.2016191118).
5. **Reproducing the numbers.** Run `docs/scripts/model_checks_figures.py` (Stage 1.1).

</details>

## Next steps

- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
- [Read a threshold stability plot](read-threshold-stability.md)
- [Checking and explaining a distributional fit](check-a-distributional-fit.md#2-where-is-it-wrong-and-in-which-moment)
