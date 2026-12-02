# Read a threshold stability plot

A spliced severity model puts a body family below a threshold and a generalised Pareto tail above it. A threshold stability plot tells you the lowest threshold where the tail parameters stop drifting and settle into a plateau.

**What this figure shows (`freMTPL2` recounted claims).** Classical threshold stability (one scale, one shape) across 16 candidate thresholds from 2,000 (3,825 claims above) to 50,000 (88 claims above) on all 26,383 recounted claims from `freMTPL2`, drawn directly by `superglm.plot_threshold_stability`. Hover or click any note to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/threshold_stability.png" width="1650" height="720" alt="Two-panel threshold stability plot from plot_threshold_stability on 26,383 recounted freMTPL2 claims: fitted generalised Pareto tail shape with dashed walls at 0 and 1 on the left, and threshold-free modified scale on the right.">
      <svg class="sg-marked__overlay" viewBox="0 0 1650 720" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes"></ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1650,
  "height": 720,
  "rings": [
    {
      "id": 1,
      "kind": "problem",
      "cx": 217,
      "cy": 161,
      "rx": 32,
      "ry": 32,
      "r": 0,
      "bx": 275,
      "by": 169,
      "title": "Hollow point on the upper wall at 7,500",
      "body": "With 735 claims above 7,500, ordinary body claims still contaminate the excesses. The fitted tail shape hits the upper wall at 1.000 and is drawn hollow with a full-width band — do not pick a threshold in or below this region."
    },
    {
      "id": 2,
      "kind": "fine",
      "cx": 473,
      "cy": 256,
      "rx": 125,
      "ry": 36,
      "r": 0,
      "bx": 473,
      "by": 194,
      "title": "Tail shape levels out from 20,000",
      "body": "From 20,000 (215 claims above) through 35,000 (129 claims above), the shape holds steady at 0.769 to 0.775, and stays inside its 95% band at 50,000 (0.717). Pick the start of the plateau — 20,000 — to keep as many tail claims as possible."
    },
    {
      "id": 3,
      "kind": "fine",
      "cx": 1298,
      "cy": 412,
      "rx": 125,
      "ry": 32,
      "r": 0,
      "bx": 1288,
      "by": 354,
      "title": "Threshold-free scale confirms the plateau",
      "body": "Right panel: for a valid generalised Pareto tail, scale minus shape times threshold stays constant as the threshold rises. It climbs out of negative values below 12,500 and flattens at 7,885 at 20,000 to 6,764 at 35,000."
    },
    {
      "id": 4,
      "kind": "ignore",
      "cx": 1522,
      "cy": 378,
      "rx": 78,
      "ry": 196,
      "r": 0,
      "bx": 1416,
      "by": 268,
      "title": "Ignore: wide bands past 40,000",
      "body": "Only 88 claims remain above 50,000, so both 95% bands flare wide (shape 0.300 to 0.938; modified scale from negative to over 45,000). Wide bands at the right reflect shrinking sample size, not a failure of the tail law."
    },
    {
      "id": 5,
      "kind": "note",
      "cx": 274,
      "cy": 595,
      "rx": 91,
      "ry": 26,
      "r": 0,
      "bx": 274,
      "by": 543,
      "title": "What the dashed walls mean",
      "body": "Default shape walls sit at 0 and 1: shape 0 is an exponential tail, positive shape is heavy-tailed, and at 1 the expected claim size diverges. Any hollow marker either stopped at a wall or failed to converge."
    }
  ]
}
  </script>
  <noscript>
    <p class="sg-marked__noscript-note">JavaScript is off, so the numbered rings are not drawn on the chart. Each numbered note still describes the matching region of the figure above:</p>
    <ol class="sg-marked__notes sg-marked__notes--static">
      <li class="sg-marked__item" data-kind="problem" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Hollow point on the upper wall at 7,500</strong><span class="sg-marked__tag">problem</span></div><p>With 735 claims above 7,500, ordinary body claims still contaminate the excesses. The fitted tail shape hits the upper wall at 1.000 and is drawn hollow with a full-width band — do not pick a threshold in or below this region.</p></div></li>
      <li class="sg-marked__item" data-kind="fine" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Tail shape levels out from 20,000</strong><span class="sg-marked__tag">fine</span></div><p>From 20,000 (215 claims above) through 35,000 (129 claims above), the shape holds steady at 0.769 to 0.775, and stays inside its 95% band at 50,000 (0.717). Pick the start of the plateau — 20,000 — to keep as many tail claims as possible.</p></div></li>
      <li class="sg-marked__item" data-kind="fine" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Threshold-free scale confirms the plateau</strong><span class="sg-marked__tag">fine</span></div><p>Right panel: for a valid generalised Pareto tail, scale minus shape times threshold stays constant as the threshold rises. It climbs out of negative values below 12,500 and flattens at 7,885 at 20,000 to 6,764 at 35,000.</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Ignore: wide bands past 40,000</strong><span class="sg-marked__tag">ignore</span></div><p>Only 88 claims remain above 50,000, so both 95% bands flare wide (shape 0.300 to 0.938; modified scale from negative to over 45,000). Wide bands at the right reflect shrinking sample size, not a failure of the tail law.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="5"><span class="sg-marked__dot" aria-hidden="true">5</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>What the dashed walls mean</strong><span class="sg-marked__tag">note</span></div><p>Default shape walls sit at 0 and 1: shape 0 is an exponential tail, positive shape is heavy-tailed, and at 1 the expected claim size diverges. Any hollow marker either stopped at a wall or failed to converge.</p></div></li>
    </ol>
  </noscript>
</div>
```

## Six shapes you will see

Look left to right along candidate thresholds. You want the lowest threshold above which both shape and modified scale stay flat within their 95% bands.

```{raw} html
<div class="sg-shapes">
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Drifts left then flattens into a plateau"><line x1="14.0" y1="25.0" x2="226.0" y2="25.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><line x1="14.0" y1="140.0" x2="226.0" y2="140.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><polygon points="26.7,94.8 47.4,70.2 68.2,38.7 88.9,41.4 109.6,42.8 130.4,38.7 151.1,38.7 171.8,37.3 192.6,33.2 213.3,30.4 213.3,108.5 192.6,101.7 171.8,97.6 151.1,93.5 130.4,90.7 109.6,89.3 88.9,85.2 68.2,77.0 47.4,94.8 26.7,111.3" fill="#DCE6F5"/><path d="M26.7,103.1 L47.4,82.5 L68.2,57.8 L88.9,63.3 L109.6,66.1 L130.4,64.7 L151.1,66.1 L171.8,67.4 L192.6,64.7 L213.3,68.8" fill="none" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="26.7" cy="103.1" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="47.4" cy="82.5" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="68.2" cy="57.8" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="88.9" cy="63.3" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="109.6" cy="66.1" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="130.4" cy="64.7" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="151.1" cy="66.1" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="171.8" cy="67.4" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="192.6" cy="64.7" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="213.3" cy="68.8" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Drifts left, flat plateau right</h3><p>Body claims bias the low thresholds; above the bend the tail law holds.</p><p class="sg-shape__do">Choose the start of the plateau (here 20,000).</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Hollow marker on a wall"><line x1="14.0" y1="25.0" x2="226.0" y2="25.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><line x1="14.0" y1="140.0" x2="226.0" y2="140.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><polygon points="26.7,42.8 47.4,26.3 68.2,25.0 88.9,25.0 109.6,33.2 130.4,33.2 151.1,31.8 171.8,31.8 192.6,30.4 213.3,30.4 213.3,104.4 192.6,98.9 171.8,96.2 151.1,93.5 130.4,90.7 109.6,88.0 88.9,89.3 68.2,140.0 47.4,49.6 26.7,62.0" fill="#DCE6F5"/><path d="M26.7,52.4 L47.4,35.9 L68.2,25.0 L88.9,38.7 L109.6,57.8 L130.4,60.6 L151.1,60.6 L171.8,62.0 L192.6,63.3 L213.3,64.7" fill="none" stroke="#D6402B" stroke-width="2.2"/><circle cx="26.7" cy="52.4" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="47.4" cy="35.9" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="68.2" cy="25.0" r="3.6" fill="#ffffff" stroke="#D6402B" stroke-width="1.8"/><circle cx="88.9" cy="38.7" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="109.6" cy="57.8" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="130.4" cy="60.6" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="151.1" cy="60.6" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="171.8" cy="62.0" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="192.6" cy="63.3" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="213.3" cy="64.7" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Hollow markers on a wall</h3><p>The optimiser hit a shape wall (0 or 1) or failed to converge there.</p><p class="sg-shape__do">Never pick a threshold at or left of a hollow point; move right.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="False early plateau then a second step"><line x1="14.0" y1="25.0" x2="226.0" y2="25.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><line x1="14.0" y1="140.0" x2="226.0" y2="140.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><polygon points="26.7,96.2 47.4,93.5 68.2,92.1 88.9,92.1 109.6,66.1 130.4,38.7 151.1,33.2 171.8,31.8 192.6,29.1 213.3,27.7 213.3,98.9 192.6,90.7 171.8,86.6 151.1,82.5 130.4,82.5 109.6,98.9 88.9,114.0 68.2,111.3 47.4,112.6 26.7,112.6" fill="#DCE6F5"/><path d="M26.7,104.4 L47.4,103.1 L68.2,101.7 L88.9,103.1 L109.6,82.5 L130.4,60.6 L151.1,57.8 L171.8,59.2 L192.6,57.8 L213.3,60.6" fill="none" stroke="#D6402B" stroke-width="2.2"/><circle cx="26.7" cy="104.4" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="47.4" cy="103.1" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="68.2" cy="101.7" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="88.9" cy="103.1" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="109.6" cy="82.5" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="130.4" cy="60.6" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="151.1" cy="57.8" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="171.8" cy="59.2" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="192.6" cy="57.8" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="213.3" cy="60.6" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>False early plateau, then a step</h3><p>Body curvature can look briefly flat before the real tail takes over.</p><p class="sg-shape__do">Check a wider threshold grid and pair with plot_mean_excess.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Drifts across the whole grid"><line x1="14.0" y1="25.0" x2="226.0" y2="25.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><line x1="14.0" y1="140.0" x2="226.0" y2="140.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><polygon points="26.7,112.6 47.4,102.8 68.2,92.9 88.9,83.0 109.6,73.2 130.4,63.3 151.1,53.5 171.8,43.6 192.6,33.7 213.3,23.9 213.3,61.3 192.6,68.8 171.8,76.3 151.1,83.9 130.4,91.4 109.6,98.9 88.9,106.5 68.2,114.0 47.4,121.5 26.7,129.1" fill="#DCE6F5"/><path d="M26.7,120.9 L47.4,111.5 L68.2,102.2 L88.9,92.9 L109.6,83.6 L130.4,74.3 L151.1,65.0 L171.8,55.6 L192.6,46.3 L213.3,37.0" fill="none" stroke="#D6402B" stroke-width="2.2"/><circle cx="26.7" cy="120.9" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="47.4" cy="111.5" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="68.2" cy="102.2" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="88.9" cy="92.9" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="109.6" cy="83.6" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="130.4" cy="74.3" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="151.1" cy="65.0" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="171.8" cy="55.6" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="192.6" cy="46.3" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="213.3" cy="37.0" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Drifts across the whole grid</h3><p>One constant tail does not fit: either the tail is not GPD or covariates move scale.</p><p class="sg-shape__do">Pass a covariate tail= to threshold_stability or check data caps.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Shape flat but modified scale still sloping"><line x1="14.0" y1="25.0" x2="226.0" y2="25.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><line x1="14.0" y1="140.0" x2="226.0" y2="140.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><polygon points="26.7,120.9 47.4,109.9 68.2,97.6 88.9,85.2 109.6,71.5 130.4,57.8 151.1,44.1 171.8,33.2 192.6,25.0 213.3,20.8 213.3,89.3 192.6,86.6 171.8,88.0 151.1,90.7 130.4,96.2 109.6,104.4 88.9,112.6 68.2,119.5 47.4,126.3 26.7,131.8" fill="#DCE6F5"/><path d="M26.7,126.3 L47.4,118.1 L68.2,108.5 L88.9,98.9 L109.6,88.0 L130.4,77.0 L151.1,67.4 L171.8,59.2 L192.6,52.4 L213.3,48.2" fill="none" stroke="#D6402B" stroke-width="2.2"/><circle cx="26.7" cy="126.3" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="47.4" cy="118.1" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="68.2" cy="108.5" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="88.9" cy="98.9" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="109.6" cy="88.0" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="130.4" cy="77.0" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="151.1" cy="67.4" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="171.8" cy="59.2" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="192.6" cy="52.4" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><circle cx="213.3" cy="48.2" r="3.6" fill="#D6402B" stroke="#D6402B" stroke-width="1.8"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Shape flat, modified scale sloping</h3><p>Shape alone looks calm while the threshold-free scale is still adjusting.</p><p class="sg-shape__do">Move the threshold right until both panels level out together.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Band blows open at the right"><line x1="14.0" y1="25.0" x2="226.0" y2="25.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><line x1="14.0" y1="140.0" x2="226.0" y2="140.0" stroke="#D1D5DB" stroke-dasharray="4 4"/><polygon points="26.7,68.8 47.4,66.1 68.2,66.1 88.9,62.0 109.6,62.0 130.4,52.4 151.1,46.9 171.8,33.2 192.6,25.0 213.3,19.5 213.3,142.8 192.6,134.6 171.8,120.9 151.1,105.8 130.4,96.2 109.6,92.1 88.9,89.3 68.2,88.0 47.4,85.2 26.7,85.2" fill="#DCE6F5"/><path d="M26.7,77.0 L47.4,75.6 L68.2,77.0 L88.9,75.6 L109.6,77.0 L130.4,74.3 L151.1,78.4 L171.8,71.5 L192.6,82.5 L213.3,75.6" fill="none" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="26.7" cy="77.0" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="47.4" cy="75.6" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="68.2" cy="77.0" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="88.9" cy="75.6" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="109.6" cy="77.0" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="130.4" cy="74.3" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="151.1" cy="78.4" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="171.8" cy="71.5" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="192.6" cy="82.5" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><circle cx="213.3" cy="75.6" r="3.6" fill="#2E5AAC" stroke="#2E5AAC" stroke-width="1.8"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Band blows open on the right</h3><p>Too few excesses remain above high thresholds to pin down the parameters.</p><p class="sg-shape__do">Stop moving right; use the lowest stable threshold with enough claims.</p></div>
</div>
```

## How to draw it

```python
from superglm import plot_threshold_stability, threshold_stability

candidates = [
    2_000, 3_000, 4_000, 5_000, 6_000, 7_500, 10_000, 12_500,
    15_000, 17_500, 20_000, 25_000, 30_000, 35_000, 40_000, 50_000,
]
stability = threshold_stability(None, y, thresholds=candidates)
fig = plot_threshold_stability(stability)
```

## Say it like this

```{raw} html
<div class="sg-say">
  <p>&ldquo;We pick the lowest threshold where the tail shape stops drifting and stays inside its band.&rdquo;</p>
  <p>&ldquo;Below 20,000, body claims pull the shape right into the upper wall at 7,500; from 20,000 upward both shape and modified scale level off.&rdquo;</p>
  <p>&ldquo;Setting the threshold at 20,000 keeps 215 tail claims; pushing to 50,000 leaves 88 claims and doubles the uncertainty band for no bias gain.&rdquo;</p>
  <p>&ldquo;A hollow dot means the fit stopped at a boundary or did not converge — we never choose a threshold there.&rdquo;</p>
</div>
```

<details class="sg-deeper">
<summary>Deeper: how it is built</summary>

1. **Threshold stability property.** If excesses $Y - u_0 \mid Y > u_0$ follow $\mathrm{GPD}(\sigma_{u_0}, \xi)$, then for every higher threshold $u > u_0$ the excesses $Y - u \mid Y > u$ follow $\mathrm{GPD}(\sigma_u, \xi)$ with the *same* shape $\xi$ and linearly shifted scale $\sigma_u = \sigma_{u_0} + \xi (u - u_0)$. Therefore the modified scale $\sigma^* = \sigma_u - \xi u = \sigma_{u_0} - \xi u_0$ is invariant above $u_0$.
2. **Bias-variance trade-off.** Too low a threshold mixes the body into the excesses (bias); too high a threshold leaves too few claims (variance). `threshold_stability` drops candidates with fewer than `min_claims` complete claims above them (default 20).
3. **Covariate tails.** When you pass a `SuperLSS(GeneralizedParetoLSS(), ...)` with terms in `scale`, no single threshold-free modified scale exists, so `plot_threshold_stability` draws the shape panel alone.
4. **Sources.** Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*, §4.3.4, Springer; Scarrott, C., and MacDonald, A. (2012). A review of extreme value threshold estimation and uncertainty quantification. *REVSTAT–Statistical Journal*, 10(1), 33–60.
5. **Reproducing the numbers.** Run `docs/scripts/model_checks_figures.py` (Stage 1.2).

</details>

## Next steps

- [Read a return-level plot](read-return-levels.md)
- [Choosing a tail threshold (mean excess + stability)](fit-a-distributional-model.md#choosing-a-tail-threshold)
- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
