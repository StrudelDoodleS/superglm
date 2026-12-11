# Read the tail checks

A splice joins a body below a threshold `u` to a generalized Pareto tail above it, with the chance
of being above `u` in between. Four checks read that tail. Two help choose `u` and read the rows the
splice was fitted on: **Mean excess** and **Shape likelihood**. Two check the fitted splice on rows
held out from the fit: **Tail Q-Q plot** and **Chance above threshold**. Where a check has a band,
the band holds for the whole graph at once, so a right model leaves it with chance at most 5% however
many points the graph has.

**What these figures show (simulated rows).** 30,000 simulated rows of a positive amount with three
inputs. Above 10,000 the excess is generalized Pareto with shape 0.30 and a scale that moves with two
of the inputs; below it the amount is gamma; the chance above rises for the young and for later
groups. The same `Splice` is fitted twice on 24,000 rows, with `method="split"` (the chance above from
its own binary model) and `method="layer"` (the chance above from the body). The other 6,000 rows are
held out. Hover or click any note to highlight its ring.

## Mean excess

The data's mean excess at thresholds drawn from the splice's own law, the splice's own mean excess over
the same rows, and a band from 99 redraws of the rows from the splice. The split fit stays inside; the layer fit does not.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/tail-checks-mean-excess.png" width="1440" height="690" alt="Two panels of mean excess against threshold on 24,000 simulated training rows: the data, the splice's own mean excess and its whole-curve band for the split fit (left, 0 of 60 outside) and the layer fit (right, 32 of 60 outside).">
      <svg class="sg-marked__overlay" viewBox="0 0 1440 690" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="fine" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Split: the data follow the splice's curve</strong><span class="sg-marked__tag">fine</span></div><p>Above 10,000 the data's mean excess runs along the split fit's own curve and inside its band: 0 of 60 thresholds are outside on the 24,000 training rows.</p></div></li>
      <li class="sg-marked__item" data-kind="problem" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Layer: below the threshold the data sit above the band</strong><span class="sg-marked__tag">problem</span></div><p>With the chance above taken from the body, 32 of 60 thresholds are outside, every one from the lowest up to 8,344. The body puts too little mass above 10,000, so the splice's mean excess is too low there.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>The splice's curve is not one straight line</strong><span class="sg-marked__tag">note</span></div><p>The dashed line is one scale and one shape fitted above 10,000 (shape 0.289, slope 0.41). The splice's own curve bends away from it because each row's tail has its own scale. The band compares the data with the splice, not with the line, so it holds for a tail with inputs.</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Few values above the top thresholds</strong><span class="sg-marked__tag">ignore</span></div><p>From 56,085 fewer than 50 values lie above each threshold. The band opens wide there; the points in the shaded stretch say little either way.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1440,
  "height": 690,
  "rings": [
    {"id": 1, "kind": "fine", "cx": 338, "cy": 438, "rx": 114, "ry": 45, "r": 0, "bx": 338, "by": 505},
    {"id": 2, "kind": "problem", "cx": 850, "cy": 528, "rx": 63, "ry": 63, "r": 0, "bx": 937, "by": 528},
    {"id": 3, "kind": "note", "cx": 600, "cy": 332, "rx": 102, "ry": 54, "r": 0, "bx": 600, "by": 256},
    {"id": 4, "kind": "ignore", "cx": 729, "cy": 364, "rx": 28, "ry": 28, "r": 0, "bx": 729, "by": 414}
  ]
}
  </script>
</div>
```

## Tail Q-Q plot

Each value above `u` goes on its own row's tail scale, `-log(S(y) / S(u))`, which is standard
exponential when the tail is right whatever the row's inputs. The points are drawn against exponential
quantiles. These are the 6,000 held-out rows, so the band's level comes from 99 redraws of the tail's
coefficients from its posterior: 0.00116 per point, against 0.00161 for known parameters.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/tail-checks-tail-qq.png" width="1080" height="780" alt="Tail Q-Q plot of the 238 values above 10,000 in 6,000 simulated held-out rows, each on its own row's tail scale, against standard exponential quantiles with the band for the whole line; none outside.">
      <svg class="sg-marked__overlay" viewBox="0 0 1080 780" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="fine" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>On the line, inside the band</strong><span class="sg-marked__tag">fine</span></div><p>The 238 values above 10,000 in the 6,000 held-out rows follow the exponential quantiles: 0 of 238 lie outside the band.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>The band is tight at the bottom</strong><span class="sg-marked__tag">note</span></div><p>Many values share the bottom of the line, so the band is narrow there and a bend at this end is the first sign of a wrong shape.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>A run above the line can be luck</strong><span class="sg-marked__tag">note</span></div><p>From about the third exponential quantile the points sit above the dashed line but inside the band: with this few values that far out, a run like this is what a right tail draws now and then.</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>The last few points</strong><span class="sg-marked__tag">ignore</span></div><p>The largest value, 6.37 at the exponential quantile 5.84, has a band from 3.48 to 12.93. One or two points this far out cannot settle the tail.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1080,
  "height": 780,
  "rings": [
    {"id": 1, "kind": "fine", "cx": 379, "cy": 521, "rx": 117, "ry": 90, "r": 0, "bx": 379, "by": 633},
    {"id": 2, "kind": "note", "cx": 127, "cy": 685, "rx": 28, "ry": 28, "r": 0, "bx": 127, "by": 635},
    {"id": 3, "kind": "note", "cx": 584, "cy": 359, "rx": 91, "ry": 164, "r": 0, "bx": 469, "by": 359},
    {"id": 4, "kind": "ignore", "cx": 853, "cy": 172, "rx": 171, "ry": 99, "r": 0, "bx": 853, "by": 293}
  ]
}
  </script>
</div>
```

## Chance above threshold

The rows fall into 10 steps of equal rows by their predicted chance of being above `u`. Each step's
observed share is set against its mean chance, on log scales, with a band for all 10 steps at once.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/tail-checks-chance-above.png" width="1440" height="720" alt="Two panels of observed share above 10,000 against predicted chance in 10 steps on 6,000 simulated held-out rows: the split fit's exceedance model (left, 0 of 10 steps outside) and the layer fit's body (right, 8 of 10 outside).">
      <svg class="sg-marked__overlay" viewBox="0 0 1440 720" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="fine" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Split: steps on the diagonal</strong><span class="sg-marked__tag">fine</span></div><p>The exceedance model's step means run from 1.58% to 9.13%, and each step's observed share sits in its band: 0 of 10 steps outside, and 3.97% observed against 4.02% predicted overall.</p></div></li>
      <li class="sg-marked__item" data-kind="problem" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Layer: the body's chance is far too small</strong><span class="sg-marked__tag">problem</span></div><p>Taken from the body, the lowest step predicts 0.04% and sees 1.87%. 8 of 10 steps are outside, and overall the body says 1.69% against 3.97% observed.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>The top steps are inside</strong><span class="sg-marked__tag">note</span></div><p>The two highest steps sit in their bands (7.55% predicted, 8.72% observed at the top). A gap at the low end is enough to flag the check.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Bands that reach zero</strong><span class="sg-marked__tag">note</span></div><p>A step whose band reaches a share of zero is drawn down to the floor of the log axis. The band itself is unchanged.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1440,
  "height": 720,
  "rings": [
    {"id": 1, "kind": "fine", "cx": 581, "cy": 207, "rx": 87, "ry": 71, "r": 0, "bx": 581, "by": 114},
    {"id": 2, "kind": "problem", "cx": 1030, "cy": 226, "rx": 185, "ry": 43, "r": 0, "bx": 1030, "by": 161},
    {"id": 3, "kind": "note", "cx": 1276, "cy": 200, "rx": 41, "ry": 74, "r": 0, "bx": 1276, "by": 296},
    {"id": 4, "kind": "note", "cx": 983, "cy": 601, "rx": 136, "ry": 39, "r": 0, "bx": 1143, "by": 601}
  ]
}
  </script>
</div>
```

## Shape likelihood

How far the data let the tail shape move: one scale and one shape fitted to the values above `u`,
with the deviance over both (left) and the profile deviance of the shape (right). It is a reading,
never flagged.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/tail-checks-shape-likelihood.png" width="1440" height="690" alt="Left: deviance regions at 68%, 95% and 99% over tail shape and scale with the best scale at each shape. Right: profile deviance of the shape with its 95% cut, the profile and Wald intervals, and the splice's own tail shape with its band.">
      <svg class="sg-marked__overlay" viewBox="0 0 1440 690" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="note" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Shape and scale trade off</strong><span class="sg-marked__tag">note</span></div><p>The 68%, 95% and 99% regions lean: a larger shape goes with a smaller scale. The orange line is the best scale at each shape, the path the profile follows.</p></div></li>
      <li class="sg-marked__item" data-kind="fine" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>The profile interval</strong><span class="sg-marked__tag">fine</span></div><p>Fitted to the 970 training values above 10,000, the shape is 0.289, and the profile deviance stays under its 95% cut of 3.84 from 0.210 to 0.379.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>The Wald band agrees</strong><span class="sg-marked__tag">note</span></div><p>The library's own fit on its bounded link gives 0.212 to 0.380. With 970 values the two readings agree.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>The splice's own tail reads lower</strong><span class="sg-marked__tag">note</span></div><p>Refitted as the splice fits it, with a scale that moves by row, the shape is 0.223 (0.153 to 0.314): the scale's inputs take up part of what one scale reads as shape. Both stay below one half, where the variance would be infinite.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1440,
  "height": 690,
  "rings": [
    {"id": 1, "kind": "note", "cx": 409, "cy": 342, "rx": 195, "ry": 185, "r": 0, "bx": 409, "by": 549},
    {"id": 2, "kind": "fine", "cx": 1124, "cy": 465, "rx": 165, "ry": 81, "r": 0, "bx": 1124, "by": 362},
    {"id": 3, "kind": "note", "cx": 1128, "cy": 562, "rx": 161, "ry": 16, "r": 0, "bx": 943, "by": 562},
    {"id": 4, "kind": "note", "cx": 1013, "cy": 588, "rx": 155, "ry": 16, "r": 0, "bx": 834, "by": 588}
  ]
}
  </script>
</div>
```

## Six shapes you will see

```{raw} html
<div class="sg-shapes">
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Data along the splice's curve inside the band"><polygon points="20.0,118.0 40.0,108.0 60.0,98.0 80.0,88.0 100.0,78.0 120.0,68.0 140.0,58.0 160.0,48.0 180.0,38.0 200.0,28.0 220.0,18.0 220.0,70.0 200.0,76.8 180.0,83.6 160.0,90.4 140.0,97.2 120.0,104.0 100.0,110.8 80.0,117.6 60.0,124.4 40.0,131.2 20.0,138.0" fill="#DCE6F5"/><path d="M20.0,128.0 L40.0,119.6 L60.0,111.2 L80.0,102.8 L100.0,94.4 L120.0,86.0 L140.0,77.6 L160.0,69.2 L180.0,60.8 L200.0,52.4 L220.0,44.0" fill="none" stroke="#2E5AAC" stroke-width="2.0"/><circle cx="20.0" cy="125.0" r="3.2" fill="#15171C"/><circle cx="40.0" cy="122.6" r="3.2" fill="#15171C"/><circle cx="60.0" cy="108.2" r="3.2" fill="#15171C"/><circle cx="80.0" cy="105.8" r="3.2" fill="#15171C"/><circle cx="100.0" cy="91.4" r="3.2" fill="#15171C"/><circle cx="120.0" cy="89.0" r="3.2" fill="#15171C"/><circle cx="140.0" cy="74.6" r="3.2" fill="#15171C"/><circle cx="160.0" cy="72.2" r="3.2" fill="#15171C"/><circle cx="180.0" cy="57.8" r="3.2" fill="#15171C"/><circle cx="200.0" cy="55.4" r="3.2" fill="#15171C"/><circle cx="220.0" cy="41.0" r="3.2" fill="#15171C"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Mean excess: on the splice's curve, inside the band</h3><p>The data's mean excess runs along the splice's own curve at every threshold.</p><p class="sg-shape__do">No action for the tail. How often values get above the threshold is Chance above's question.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Data leaving the band just past the threshold"><polygon points="20.0,118.0 40.0,108.0 60.0,98.0 80.0,88.0 100.0,78.0 120.0,68.0 140.0,58.0 160.0,48.0 180.0,38.0 200.0,28.0 220.0,18.0 220.0,70.0 200.0,76.8 180.0,83.6 160.0,90.4 140.0,97.2 120.0,104.0 100.0,110.8 80.0,117.6 60.0,124.4 40.0,131.2 20.0,138.0" fill="#DCE6F5"/><path d="M20.0,128.0 L40.0,119.6 L60.0,111.2 L80.0,102.8 L100.0,94.4 L120.0,86.0 L140.0,77.6 L160.0,69.2 L180.0,60.8 L200.0,52.4 L220.0,44.0" fill="none" stroke="#2E5AAC" stroke-width="2.0"/><line x1="70" y1="14" x2="70" y2="151" stroke="#6B7280" stroke-dasharray="2 3"/><circle cx="20.0" cy="128.0" r="3.2" fill="#D6402B"/><circle cx="40.0" cy="119.6" r="3.2" fill="#D6402B"/><circle cx="60.0" cy="111.2" r="3.2" fill="#D6402B"/><circle cx="80.0" cy="75.8" r="3.2" fill="#D6402B"/><circle cx="100.0" cy="65.4" r="3.2" fill="#D6402B"/><circle cx="120.0" cy="55.0" r="3.2" fill="#D6402B"/><circle cx="140.0" cy="44.6" r="3.2" fill="#D6402B"/><circle cx="160.0" cy="34.2" r="3.2" fill="#D6402B"/><circle cx="180.0" cy="23.8" r="3.2" fill="#D6402B"/><circle cx="200.0" cy="13.4" r="3.2" fill="#D6402B"/><circle cx="220.0" cy="3.0" r="3.2" fill="#D6402B"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Mean excess: above the band past the threshold</h3><p>Past the threshold the data's mean excess rises above what the splice redraws: the fitted tail is too light.</p><p class="sg-shape__do">Check the tail's scale terms, and whether a lower threshold mixes body values into the tail.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Tail Q-Q points rising above the band at the top"><polygon points="20.0,141.0 40.0,128.5 60.0,115.1 80.0,100.7 100.0,85.3 120.0,69.0 140.0,51.7 160.0,33.5 180.0,14.3 200.0,-5.9 220.0,-27.0 220.0,77.0 200.0,79.9 180.0,83.7 160.0,88.5 140.0,94.3 120.0,101.0 100.0,108.7 80.0,117.3 60.0,126.9 40.0,137.5 20.0,149.0" fill="#DCE6F5"/><path d="M20.0,145.0 L220.0,25.0" fill="none" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 4"/><circle cx="20.0" cy="145.0" r="3.2" fill="#D6402B"/><circle cx="40.0" cy="133.0" r="3.2" fill="#D6402B"/><circle cx="60.0" cy="121.0" r="3.2" fill="#D6402B"/><circle cx="80.0" cy="109.0" r="3.2" fill="#D6402B"/><circle cx="100.0" cy="97.0" r="3.2" fill="#D6402B"/><circle cx="120.0" cy="85.0" r="3.2" fill="#D6402B"/><circle cx="140.0" cy="65.0" r="3.2" fill="#D6402B"/><circle cx="160.0" cy="51.4" r="3.2" fill="#D6402B"/><circle cx="180.0" cy="34.6" r="3.2" fill="#D6402B"/><circle cx="200.0" cy="14.6" r="3.2" fill="#D6402B"/><circle cx="220.0" cy="-8.6" r="3.2" fill="#D6402B"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Tail Q-Q: the top bends up</h3><p>The largest values sit further out on their own tail's scale than the exponential allows: the tail is heavier than fitted.</p><p class="sg-shape__do">Read Shape likelihood: the data may want a larger shape than the fit gave.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Tail Q-Q points falling below the band at the top"><polygon points="20.0,141.0 40.0,128.5 60.0,115.1 80.0,100.7 100.0,85.3 120.0,69.0 140.0,51.7 160.0,33.5 180.0,14.3 200.0,-5.9 220.0,-27.0 220.0,77.0 200.0,79.9 180.0,83.7 160.0,88.5 140.0,94.3 120.0,101.0 100.0,108.7 80.0,117.3 60.0,126.9 40.0,137.5 20.0,149.0" fill="#DCE6F5"/><path d="M20.0,145.0 L220.0,25.0" fill="none" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 4"/><circle cx="20.0" cy="145.0" r="3.2" fill="#D6402B"/><circle cx="40.0" cy="133.0" r="3.2" fill="#D6402B"/><circle cx="60.0" cy="121.0" r="3.2" fill="#D6402B"/><circle cx="80.0" cy="109.0" r="3.2" fill="#D6402B"/><circle cx="100.0" cy="97.0" r="3.2" fill="#D6402B"/><circle cx="120.0" cy="85.0" r="3.2" fill="#D6402B"/><circle cx="140.0" cy="81.0" r="3.2" fill="#D6402B"/><circle cx="160.0" cy="70.6" r="3.2" fill="#D6402B"/><circle cx="180.0" cy="63.4" r="3.2" fill="#D6402B"/><circle cx="200.0" cy="59.4" r="3.2" fill="#D6402B"/><circle cx="220.0" cy="58.6" r="3.2" fill="#D6402B"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Tail Q-Q: the top sags</h3><p>The largest values sit closer in than the exponential: the fitted tail is heavier than the data.</p><p class="sg-shape__do">Check for capped or settled values above the threshold before trusting a lighter tail.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Chance above: low steps far above the diagonal"><line x1="30" y1="128" x2="30" y2="152" stroke="#DCE6F5" stroke-width="7"/><line x1="50" y1="115" x2="50" y2="141" stroke="#DCE6F5" stroke-width="7"/><line x1="70" y1="102" x2="70" y2="130" stroke="#DCE6F5" stroke-width="7"/><line x1="90" y1="89" x2="90" y2="119" stroke="#DCE6F5" stroke-width="7"/><line x1="110" y1="76" x2="110" y2="108" stroke="#DCE6F5" stroke-width="7"/><line x1="130" y1="63" x2="130" y2="97" stroke="#DCE6F5" stroke-width="7"/><line x1="150" y1="50" x2="150" y2="86" stroke="#DCE6F5" stroke-width="7"/><line x1="170" y1="37" x2="170" y2="75" stroke="#DCE6F5" stroke-width="7"/><line x1="190" y1="24" x2="190" y2="64" stroke="#DCE6F5" stroke-width="7"/><line x1="210" y1="11" x2="210" y2="53" stroke="#DCE6F5" stroke-width="7"/><path d="M14.0,151.0 L226.0,21.0" fill="none" stroke="#6B7280" stroke-width="1.2" stroke-dasharray="4 4"/><circle cx="30.0" cy="100.0" r="3.2" fill="#D6402B"/><circle cx="50.0" cy="92.0" r="3.2" fill="#D6402B"/><circle cx="70.0" cy="84.0" r="3.2" fill="#D6402B"/><circle cx="90.0" cy="76.0" r="3.2" fill="#D6402B"/><circle cx="110.0" cy="68.0" r="3.2" fill="#D6402B"/><circle cx="130.0" cy="60.0" r="3.2" fill="#D6402B"/><circle cx="150.0" cy="52.0" r="3.2" fill="#D6402B"/><circle cx="170.0" cy="44.0" r="3.2" fill="#D6402B"/><circle cx="190.0" cy="44.0" r="3.2" fill="#15171C"/><circle cx="210.0" cy="32.0" r="3.2" fill="#15171C"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Chance above: low steps above the diagonal</h3><p>Rows the model gives a small chance above the threshold get there far more often, as the layer method shows here.</p><p class="sg-shape__do">Use the split method, or give the body the inputs that move its mass above the threshold.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Profile deviance flat into the lower wall"><line x1="20" y1="14" x2="20" y2="151" stroke="#6B7280" stroke-dasharray="4 4"/><line x1="14" y1="100" x2="226" y2="100" stroke="#6B7280" stroke-dasharray="2 3"/><path d="M20.0,147.0 L24.0,146.8 L28.0,146.2 L32.0,145.3 L36.0,143.9 L40.0,142.2 L44.0,140.1 L48.0,137.6 L52.0,134.7 L56.0,131.4 L60.0,127.8 L64.0,123.8 L68.0,119.4 L72.0,114.6 L76.0,109.4 L80.0,103.8 L84.0,97.8 L88.0,91.5 L92.0,84.8 L96.0,77.7 L100.0,70.2 L104.0,62.3 L108.0,54.1 L112.0,45.4 L116.0,36.4 L120.0,27.0 L124.0,17.2 L128.0,7.0 L132.0,-3.5 L136.0,-14.5 L140.0,-25.8 L144.0,-37.5 L148.0,-49.6 L152.0,-62.1 L156.0,-75.0 L160.0,-88.2 L164.0,-101.8 L168.0,-115.8 L172.0,-130.2 L176.0,-145.0 L180.0,-160.2 L184.0,-175.8 L188.0,-191.7 L192.0,-208.0 L196.0,-224.7 L200.0,-241.8 L204.0,-259.3 L208.0,-277.1 L212.0,-295.4 L216.0,-314.0 L220.0,-333.0" fill="none" stroke="#2E5AAC" stroke-width="2.0"/><line x1="20" y1="140" x2="88" y2="140" stroke="#2E5AAC" stroke-width="5"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Shape likelihood: the profile runs into a wall</h3><p>The deviance never rises through the cut before the wall at 0, so the interval is cut there and the page says so.</p><p class="sg-shape__do">Read it as an exponential tail being plausible, not as a failure; a profile pressing 1 is the warning.</p></div>
</div>
```

## How to draw it

```python
import superglm as sg

splice = sg.Splice(
    sg.GammaLS(), threshold=10_000, terms=[sg.s("age"), sg.cat("group")]
).fit_reml(X_train, y_train)

# Choosing the threshold: the rows the splice was fitted on.
excess = sg.splice_mean_excess(splice, X_train, y_train)
shape = sg.shape_likelihood(y_train, 10_000)

# Checking the fitted splice: held-out rows, with the fit's uncertainty in the band.
qq = sg.tail_qq(splice, X_valid, y_valid, parameter_uncertainty=True)
chance = sg.chance_above(splice, X_valid, y_valid, parameter_uncertainty=True)

excess.outside, qq.outside, chance.outside  # points outside each band
shape.interval                              # the profile interval of the shape
qq.to_json()                                # what an editor or a figure draws
```

Each payload carries what its figure draws and nothing else; `docs/scripts/tail_checks_figures.py`
draws the four figures above from them.

## Say it like this

```{raw} html
<div class="sg-say">
  <p>&ldquo;Above the threshold the data's mean excess follows the splice's own, so the tail agrees with the data; whether the chance of getting there does is for the Chance above check.&rdquo;</p>
  <p>&ldquo;Read from the body, the chance above 10,000 is 1.69% where 3.97% of rows got there, so the layer method misses these data; the split method's own model gets 4.02%.&rdquo;</p>
  <p>&ldquo;On each row's own tail scale the large values follow the exponential line, so the tail's shape and its scale by row hold on rows the model never saw.&rdquo;</p>
  <p>&ldquo;The data allow a shape from 0.210 to 0.379, well below one half, so the variance above the threshold is finite.&rdquo;</p>
</div>
```

<details class="sg-deeper">
<summary>Deeper: how it is built</summary>

1. **Mean excess of a splice.** A law's mean excess is $e(v) = \int_v^\infty S(t)\,dt / S(v)$
   (Ghosh and Resnick 2010, *Stoch. Proc. Appl.* 120(8), section 1). Over many rows the law is the
   mixture whose survival is the sum of the rows', so the splice's curve is
   $\sum_i w_i \int_v^\infty S_i / \sum_i w_i S_i(v)$, each row's integral read in closed form from one
   prediction of its law. Above a threshold where the tail is generalized Pareto with one scale,
   $e(v)$ is a straight line with slope $\xi / (1 - \xi)$ (Coles 2001, *An Introduction to
   Statistical Modeling of Extreme Values*, section 4.3.1); with a scale that moves by row it is not.
   Above $u$ each row's $S_i$ is its chance above $u$ times its tail's survival, so a chance shared
   by every row cancels from the ratio: this curve reads the tail, and Chance above reads the chance.
2. **Tail Q-Q.** For a generalized Pareto excess with row parameters $(\sigma_i, \xi_i)$,
   $\tilde y_i = \xi_i^{-1} \log(1 + \xi_i (y_i - u) / \sigma_i)$ is standard exponential (Coles 2001,
   section 6.2.3, for a tail whose parameters vary). The band is the equal local levels band of
   Aldor-Noiman, Brown, Buja, Rolke and Stine (2013), as the editor's Q-Q plot draws it.
3. **Chance above.** The reliability diagram of the binary event $Y > u$, in steps of equal rows,
   every tied chance in one step.
4. **Bands for the whole graph.** Mean excess and Chance above compare the data with redraws of the
   same rows from the model; the band is the directional quantile envelope of Myllymäki, Mrkvička,
   Grabarnik, Seijo and Hahn (2017, *JRSS B* 79(2)) at Barnard's Monte Carlo rank, the band of the
   editor's Mean reliability. On held-out rows each redraw first draws the piece's coefficients from
   the fit's posterior: the holdout predictive check of Moran, Blei and Ranganath (2024, *JRSS B*).
   The rank argument needs the data's curve and the redraws' to be exchangeable, so nothing that sets
   them apart comes from the data: the mean excess thresholds are drawn from the splice, and a
   threshold is in the band only where the data and every redraw have a value above it. Thresholds
   read off the data's own values flag a right splice more often than 5%.
5. **Shape likelihood.** The profile log-likelihood maximises over the scale at each shape; the
   profile interval is where the profile deviance is below the chi-square cut on one degree of
   freedom, and the regions on the left use two (Coles 2001, sections 2.6.5, 2.6.6 and 3.3.4). It
   assumes independent values from a generalized Pareto law with a shape inside the walls, 0 and 1,
   that superglm holds it in. Neither it nor threshold stability is flagged: no published rule turns
   them into a calibrated test (Belzile and Davison 2026, arXiv:2606.28540, section 3.2).
6. **Reproducing the numbers.** Run `docs/scripts/tail_checks_figures.py`; its output is recorded in
   `tests/fixtures/tail_checks_output.txt`.

</details>

## Next steps

- [Read a threshold stability plot](read-threshold-stability.md)
- [Read CRPS by threshold](read-crps-by-threshold.md)
- [Read an exceedance reliability diagram](read-exceedance-reliability.md)
- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
