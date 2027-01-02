# Read the offset check

An offset enters a model's linear predictor with its coefficient fixed at 1 — assuming, for example, that expected counts scale strictly in proportion to observation time or population size, or that a fixed log-scale baseline carries through unchanged into the predicted mean. The offset check tests that assumption on held-out rows by banding actual over expected across the offset and refitting its free slope.

One question decides what to do with the result: **do you know the offset when you predict?** If you do (such as a three-month contract sold as three months, or a measured area), try a curve beside the offset with `sg.offset_smooth()`. If you do not (such as cover that may end early when predicting for a full year), keep the plain offset even when its free slope is not 1. A slope other than 1 is information, not a fault: the bands show where predictions miss and by how much (see [First ask](#first-ask-is-the-offset-known-when-you-predict)).

**What this figure shows (`freMTPL2` recounted claims).** A banded Poisson `SuperGLM` (9 categorical features, offset log exposure) on the public `freMTPL2` book (`678,007` policies, `26,383` claims, `358,359` policy-years), fitted on `542,553` training policies (80%) and checked on `135,454` held-out policies (20%) with `SuperGLM.offset_check`, before (grey, orange rings) and after (blue) adding `sg.offset_smooth(k=10)`. Hover or click any note to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/offset-check/offset_check.png" width="1650" height="630" alt="Two-panel offset check figure on 135,454 held-out freMTPL2 policies: actual over expected across 9 equal-weight offset bands before (6 of 9 outside, free slope 0.67 ± 0.02) and after adding offset_smooth (0 of 9 outside, free slope 1.01 ± 0.02) on the left, and the locked offset line against the offset plus smooth curve on the right.">
      <svg class="sg-marked__overlay" viewBox="0 0 1650 630" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes">
      <li class="sg-marked__item" data-kind="note" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Short-exposure bands sit far above 1 with the offset alone</strong><span class="sg-marked__tag">note</span></div><p>Left panel: with the offset alone, 6 of 9 equal-weight held-out bands miss 1. The shortest band (0.03-0.84 months, 14,037 policies) has actual over expected 2.552 (whole-graph interval 1.941-3.286), followed by 1.576, 1.544 and 1.241. The dashed line is the free slope 0.67 ± 0.02, far below the assumed 1.</p></div></li>
      <li class="sg-marked__item" data-kind="fine" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Every band returns inside its interval with the smooth</strong><span class="sg-marked__tag">fine</span></div><p>Keeping the offset and adding sg.offset_smooth() takes held-out bands outside from 6 of 9 to 0 of 9. The shortest band moves to 0.957 (0.728-1.232), the free slope moves from 0.67 ± 0.02 to 1.01 ± 0.02, and held-out Poisson deviance changes by -0.0048 ± 0.0006 per policy-year. That applies to predictions that know the time on cover (see <a href="#first-ask-is-the-offset-known-when-you-predict">First ask: is the offset known when you predict?</a>).</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Tied full-year policies stay in one band</strong><span class="sg-marked__tag">note</span></div><p>Equal-weight binning keeps tied offsets whole: 33,791 held-out policies sit at 12.00-12.00 months, leaving 9 bands instead of 10. With the offset alone that tier sits below 1 at 0.830 (0.778-0.885), beside 10.44-11.88 months at 0.865 (0.751-0.991); with the smooth it moves to 0.967 (0.906-1.031).</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>The smooth bends away from the locked line</strong><span class="sg-marked__tag">note</span></div><p>Right panel: the black 45-degree line is the locked offset relative to a full year (0.008 at 0.1 months, 0.083 at 1.0 months, 0.250 at 3.0 months, 0.500 at 6.0 months). With sg.offset_smooth(), the combined factor stays nearly flat between 0.1 months (0.146) and 1.0 months (0.168), then climbs to 0.418 at 3.0 months and 0.702 at 6.0 months — a bend a single straight slope misses.</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="5"><span class="sg-marked__dot" aria-hidden="true">5</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Ignore: sparse left edge below 0.1 months</strong><span class="sg-marked__tag">ignore</span></div><p>Between 0.03 and 0.1 months — policies lasting only a few days — very few rows support the smooth, so the steep downward drop at the far left rests on thin data. Do not extrapolate or build rules around that edge.</p></div></li>
    </ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1650,
  "height": 630,
  "rings": [
    {"id": 1, "kind": "note", "cx": 309, "cy": 159, "rx": 28, "ry": 75, "r": 0, "bx": 251, "by": 159},
    {"id": 2, "kind": "fine", "cx": 475, "cy": 395, "rx": 188, "ry": 76, "r": 0, "bx": 417, "by": 291},
    {"id": 3, "kind": "note", "cx": 754, "cy": 413, "rx": 28, "ry": 52, "r": 0, "bx": 744, "by": 319},
    {"id": 4, "kind": "note", "cx": 1222, "cy": 212, "rx": 150, "ry": 31, "r": 0, "bx": 1234, "by": 153},
    {"id": 5, "kind": "ignore", "cx": 1003, "cy": 315, "rx": 45, "ry": 66, "r": 0, "bx": 1076, "by": 347}
  ]
}
  </script>
</div>
```

## Six shapes you will see

Each vertical bar is an interval where a model whose offset is right keeps every band at once, about 19 times in 20 (whole-graph Bonferroni over the bands). Dashed is actual over expected = 1; red bands exclude 1.

```{raw} html
<div class="sg-shapes">
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Flat at 1 with every interval covering the reference line"><line x1="14.0" y1="82.5" x2="226.0" y2="82.5" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><line x1="34.0" y1="67.0" x2="34.0" y2="103.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="34.0" cy="85.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="62.0" y1="62.0" x2="62.0" y2="98.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="62.0" cy="80.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="90.0" y1="66.0" x2="90.0" y2="102.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="90.0" cy="84.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="118.0" y1="63.0" x2="118.0" y2="99.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="118.0" cy="81.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="146.0" y1="65.0" x2="146.0" y2="101.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="146.0" cy="83.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="174.0" y1="61.0" x2="174.0" y2="97.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="174.0" cy="79.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="202.0" y1="66.0" x2="202.0" y2="102.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="202.0" cy="84.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Flat at 1</h3><p>Every band&#x27;s interval covers 1: the offset scales predictions as assumed.</p><p class="sg-shape__do">No band shows a clear departure.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Bands falling left to right with slope below 1"><line x1="14.0" y1="82.5" x2="226.0" y2="82.5" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><line x1="24.0" y1="28.0" x2="214.0" y2="135.0" stroke="#9CA3AF" stroke-width="1.5" stroke-dasharray="5 3"/><line x1="34.0" y1="20.0" x2="34.0" y2="48.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="34.0" cy="34.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="34.0" cy="34.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="62.0" y1="39.0" x2="62.0" y2="65.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="62.0" cy="52.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="62.0" cy="52.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="90.0" y1="53.0" x2="90.0" y2="83.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="90.0" cy="68.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="118.0" y1="69.0" x2="118.0" y2="97.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="118.0" cy="83.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="146.0" y1="81.0" x2="146.0" y2="109.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="146.0" cy="95.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="174.0" y1="99.0" x2="174.0" y2="125.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="174.0" cy="112.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="174.0" cy="112.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="202.0" y1="115.0" x2="202.0" y2="141.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="202.0" cy="128.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="202.0" cy="128.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Falling left to right (slope below 1)</h3><p>The response grows less than in proportion to the offset, as in ring 1 above.</p><p class="sg-shape__do">If the offset is known when you predict, try sg.offset_smooth(). Otherwise keep the plain offset (see <a href="#first-ask-is-the-offset-known-when-you-predict">First ask: is the offset known when you predict?</a>).</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Bands rising left to right with slope above 1"><line x1="14.0" y1="82.5" x2="226.0" y2="82.5" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><line x1="24.0" y1="135.0" x2="214.0" y2="28.0" stroke="#9CA3AF" stroke-width="1.5" stroke-dasharray="5 3"/><line x1="34.0" y1="114.0" x2="34.0" y2="142.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="34.0" cy="128.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="34.0" cy="128.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="62.0" y1="99.0" x2="62.0" y2="125.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="62.0" cy="112.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="62.0" cy="112.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="90.0" y1="80.0" x2="90.0" y2="110.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="90.0" cy="95.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="118.0" y1="69.0" x2="118.0" y2="97.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="118.0" cy="83.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="146.0" y1="54.0" x2="146.0" y2="82.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="146.0" cy="68.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="174.0" y1="39.0" x2="174.0" y2="65.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="174.0" cy="52.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="174.0" cy="52.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="202.0" y1="21.0" x2="202.0" y2="47.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="202.0" cy="34.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="202.0" cy="34.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Rising left to right (slope above 1)</h3><p>The response grows more than in proportion to the offset.</p><p class="sg-shape__do">If the offset is known when you predict, try sg.offset_smooth(). Otherwise keep the plain offset (see <a href="#first-ask-is-the-offset-known-when-you-predict">First ask: is the offset known when you predict?</a>).</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Only the smallest offset band sits outside while the rest stay flat at 1"><line x1="14.0" y1="82.5" x2="226.0" y2="82.5" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><line x1="34.0" y1="20.0" x2="34.0" y2="48.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="34.0" cy="34.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="34.0" cy="34.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="62.0" y1="67.0" x2="62.0" y2="101.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="62.0" cy="84.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="90.0" y1="64.0" x2="90.0" y2="98.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="90.0" cy="81.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="118.0" y1="67.0" x2="118.0" y2="99.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="118.0" cy="83.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="146.0" y1="64.0" x2="146.0" y2="96.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="146.0" cy="80.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="174.0" y1="68.0" x2="174.0" y2="100.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="174.0" cy="84.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="202.0" y1="66.0" x2="202.0" y2="98.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="202.0" cy="82.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>One end only</h3><p>Only the smallest, or largest, offsets miss, so a free slope can look fine while that end does not.</p><p class="sg-shape__do">If the offset is known when you predict, try sg.offset_smooth(): the smooth catches this, while a straight slope does not. Otherwise keep the plain offset (see <a href="#first-ask-is-the-offset-known-when-you-predict">First ask: is the offset known when you predict?</a>).</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Every band sits above 1 together, showing a level miss rather than an offset slope"><line x1="14.0" y1="82.5" x2="226.0" y2="82.5" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><line x1="34.0" y1="32.0" x2="34.0" y2="60.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="34.0" cy="46.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="34.0" cy="46.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="62.0" y1="30.0" x2="62.0" y2="58.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="62.0" cy="44.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="62.0" cy="44.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="90.0" y1="34.0" x2="90.0" y2="62.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="90.0" cy="48.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="90.0" cy="48.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="118.0" y1="31.0" x2="118.0" y2="59.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="118.0" cy="45.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="118.0" cy="45.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="146.0" y1="33.0" x2="146.0" y2="61.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="146.0" cy="47.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="146.0" cy="47.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="174.0" y1="29.0" x2="174.0" y2="57.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="174.0" cy="43.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="174.0" cy="43.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="202.0" y1="32.0" x2="202.0" y2="60.0" stroke="#D6402B" stroke-width="2.2"/><circle cx="202.0" cy="46.0" r="6.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="202.0" cy="46.0" r="3.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>All bands above or below together</h3><p>Every band misses in the same direction: that is a level miss, not the offset.</p><p class="sg-shape__do">Check overall calibration (plot_diagnostics or actual_expected) before touching the offset.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Only the rightmost tied band misses 1 while the rest stay flat"><line x1="14.0" y1="82.5" x2="226.0" y2="82.5" stroke="#6B7280" stroke-width="1.3" stroke-dasharray="4 4"/><line x1="34.0" y1="66.0" x2="34.0" y2="100.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="34.0" cy="83.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="62.0" y1="64.0" x2="62.0" y2="98.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="62.0" cy="81.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="90.0" y1="68.0" x2="90.0" y2="100.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="90.0" cy="84.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="118.0" y1="64.0" x2="118.0" y2="96.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="118.0" cy="80.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="146.0" y1="67.0" x2="146.0" y2="99.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="146.0" cy="83.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="174.0" y1="66.0" x2="174.0" y2="98.0" stroke="#2E5AAC" stroke-width="2.2"/><circle cx="174.0" cy="82.0" r="3.6" fill="#2E5AAC" stroke="#ffffff" stroke-width="1.0"/><line x1="202.0" y1="111.0" x2="202.0" y2="133.0" stroke="#D6402B" stroke-width="3.2"/><circle cx="202.0" cy="122.0" r="7.6" fill="none" stroke="#D6402B" stroke-width="1.3" opacity="0.65"/><circle cx="202.0" cy="122.0" r="4.6" fill="#D6402B" stroke="#ffffff" stroke-width="1.0"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>One tied band alone</h3><p>One offset value shared by many rows (such as full-year policies) misses on its own: those rows differ in a way the offset does not carry.</p><p class="sg-shape__do">Try: check actual over expected by your inputs within that band.</p></div>
</div>
```

This check says the offset's slope does not fit these data. It does not say why.

## How to run the check

Call `sg.offset_check(...)` or `model.offset_check(...)` on **held-out rows**:

```python
import numpy as np
import superglm as sg

check = model.offset_check(
    X_holdout,
    y_holdout,
    offset=np.log(exposure_holdout),
    offset_source="Exposure",
)
print(check.headline)     # "6 of 9 bands outside; free slope 0.67 ± 0.02 (fixed at 1)"
check.bands               # o_lo, o_hi, source_lo, source_hi, rows, weight, actual, expected, ratio, lower, upper, outside
```

- **Source units and explicit cuts.** Passing `offset_source="Exposure"` reports `source_lo` and `source_hi` in source units after checking the rating-table export's relation (`offset = log(c * Exposure)` on every row to `1e-10` relative, or one value per level up to 20 levels); otherwise it is refused, naming the column. Pass `edges=` for explicit right-closed cuts in source units (for example calendar cuts on `freMTPL2`: in sample, `4` of `6` calendar bands sit outside, from `1.856` (`1.706-2.016`) under 1 month down to `0.828` (`0.805-0.851`) at a full year, free slope `0.67 ± 0.01`, with `check.notes` reminding you that other terms have absorbed part of the gap in sample).
- **On a `SuperLSS`.** Call `lss.offset_check(X_holdout, y_holdout, parameter="CV")` (or omit `parameter=` when only one parameter has an offset; pass `offsets=` only for array-declared offsets, just as `predict` takes them). The bands always read the predicted Mean; the free slope is that parameter's own.
- **On a `Splice`.** Check `splice.tail_` (`SuperLSS`) and, with `method="split"`, `splice.exceedance_` (`SuperGLM`) on their own rows. Because the body is truncated or censored at the threshold, fit `sg.offset_smooth()` beside its offset instead, as described next. Calling `offset_check` on the whole `Splice` is refused with those part names.
- **On censored or truncated rows.** Censored or truncated rows have no complete actual total to compare, so `offset_check` refuses them on a `SuperLSS`. Refit with `sg.offset_smooth()` beside the offset so the model reads the bounds; a flat curve confirms the offset. Alternatively, average `lss.residuals(X, y, truncation=..., censored=...)` by offset band, where a well-fitting offset leaves averages near 0 in every band (`NegativeBinomialLS` and `TweedieLSS` do not support bounded residuals). Complete rows can still be checked after a bounded fit by passing `truncation=(None, None)`.

## First ask: is the offset known when you predict?

Before you add a smooth, ask one question: **is the offset known when you predict?**

- **Yes: add the smooth.** This covers a fixed factor from another model, the sum insured or another term agreed at the start, a fixed policy length agreed at the start (such as a three-month policy sold as a three-month policy), or cover that has already run (such as expected claims on last year's policies at the time they were actually on cover).
- **No: keep the plain offset**, whatever the slope. The usual case is time on cover that can end early, when you want a prediction for a full year ahead. The check is then describing the policies that end early rather than finding fault with the full-year prediction. Estimating time on cover in advance is a bad idea: it depends on the terms offered and on events during the year, and its errors carry straight into the prediction.
- **Held on purpose.** Keeping a term at a fixed slope for business or customer reasons is a deliberate choice. The check shows where predictions depart from it without requiring you to change it.

If you need full-year predictions and also want the shape of claims over a policy's life, that is a separate question for a separate model.

With the offset alone, the model predicts expected claims as time on cover multiplied by the yearly rate for the policy, where that rate is claims per year of cover averaged across all policies, however long they ran. With `sg.offset_smooth()`, it predicts expected claims for a policy *given that it ran that long*. Asked for a full year, the smooth answers for the policies that did run a full year: on `freMTPL2`, those are `33,791` of the `135,454` held-out policies (`24.9%`), and they have fewer claims per year of cover than the policies that ended early. At the start of a policy nobody knows whether it will end early, so its full-year prediction must add up to the claims of all policies, including the ones that end early: the offset alone does that, and the smooth does not.

To check this on the same split and models as the figure above, take each held-out policy's full-year prediction, multiply it by the time the policy was on cover, add up, and compare with actual claims:

| Actual claims over (full-year prediction times time on cover) | Offset only | Offset and a smooth of it | Time on cover as a factor (no offset) |
|---|---|---|---|
| Every held-out policy | `0.989 ± 0.014` | `1.205 ± 0.017` | `1.262 ± 0.018` |
| Policies that ran the full year | `0.830 ± 0.019` | `0.967 ± 0.022` | `1.004 ± 0.023` |

With the smooth, actual claims are `20.5%` higher than the full-year predictions allow for, and `26.2%` higher when six time-on-cover bands replace the offset as a factor; with the offset alone, the total is within about `1%`. Both the offset check (`0 of 9` bands outside against `6 of 9`) and held-out Poisson deviance (`-0.0048 ± 0.0006` per policy-year) prefer the smooth, because both judge predictions that are told the time on cover. Neither check can answer whether the offset will be known when you predict, so you have to decide that first.

## The same model without an offset

Modelling rates (counts divided by exposure) with exposure as `sample_weight` fits the same Poisson model as modelling counts with log exposure as an offset:

```python
# A count, with log exposure as its offset
count = sg.SuperGLM(family="poisson", terms=[sg.cat("age"), sg.cat("Region")])
count.fit(X_train, y_train, offset=np.log(exposure_train))

# A rate, with exposure as its weight
rate = sg.SuperGLM(family="poisson", terms=[sg.cat("age"), sg.cat("Region")])
rate.fit(X_train, y_train / exposure_train, sample_weight=exposure_train)

by_exposure = sg.actual_expected_table(
    rate, X_holdout, y_holdout / exposure_holdout, by=exposure_holdout, sample_weight=exposure_holdout
)
by_exposure.ratio         # one a group, with .actual, .expected, .lower and .upper
```

For the nine-feature model above, the two forms' yearly rates agree to 3 parts in a million on the held-out policies. The rate form has no offset for `offset_check` to read, yet it makes the same proportionality assumption, and `actual_expected_table(..., by=exposure)` shows the same pattern by exposure. Because its bins hold equal exposure whereas `offset_check` bands hold equal numbers of policies, the default edges differ; given the same edges, the band totals agree.

## Adding a smooth of the offset

When the offset is known at the moment of prediction, keep the offset and add a penalised smooth of it (`sg.offset_smooth()`), so the linear predictor becomes $\eta = X\beta + o + f(o)$:

```python
# SuperGLM: keep the offset and add sg.offset_smooth()
fixed = sg.SuperGLM(
    family="poisson",
    terms=[sg.cat("age"), sg.cat("Region"), sg.offset_smooth(k=10)],
)
# Equivalent with features=: features={..., sg.OFFSET: sg.Spline(k=10, select=True)}
fixed.fit_reml(X_train, y_train, offset=np.log(exposure_train))
pred = fixed.predict(X_holdout, offset=np.log(exposure_holdout))   # nothing else to pass
after = fixed.offset_check(X_holdout, y_holdout, offset=np.log(exposure_holdout))
```

On the `135,454` held-out `freMTPL2` policies (`542,553` training policies), the smooth takes equal-weight bands outside their interval from **6 of 9** to **0 of 9**, moves the shortest band (`0.03-0.84` months) from `2.552` (`1.941-3.286`) to `0.957` (`0.728-1.232`) and the full-year band (`12.00-12.00` months) from `0.830` (`0.778-0.885`) to `0.967` (`0.906-1.031`), shifts the free slope from **0.67 ± 0.02** to **1.01 ± 0.02**, and changes held-out Poisson deviance by **-0.0048 ± 0.0006** per policy-year.

On a **`SuperLSS`**, `sg.offset_smooth()` works when that predictor's offset is **one column of `X`** (for example `sg.offset("log_e")`, or `offset="log_e"` on a family helper):

```python
lss_fixed = sg.SuperLSS(
    sg.GammaLS(), mean=[sg.s("age"), sg.offset_smooth(k=8), sg.offset("log_e")]
).fit_reml(X_train, y_train)
```

In `SuperLSS`, the smooth resolves to a term on that predictor's offset column. If the predictor declares no offset, a row-array offset, or a sum of several offset sources, `SuperLSS` refuses `sg.offset_smooth()` with the reason and tells you to put the offset in `X` as one column. On any model, an offset taking fewer than 4 distinct values is refused for a smooth (use a categorical of the source column instead).

## Showing the offset in `plot()`

Every model fitted with an offset now draws it last as a **locked panel** in `model.plot()` and `model.plot_data()` (both Matplotlib and Plotly, for `SuperGLM` and `SuperLSS`):

```python
fig = model.plot(X=X_train)               # locked "(offset)" panel drawn last
offset_fig = model.plot(sg.OFFSET)        # or ask for the offset panel alone
```

- On the link scale the panel is the exact line $y = x$ — a factor $\exp(\text{offset})$ on a log axis — labelled `"fixed at 1, not estimated"`, with the fit rows' weight density strip underneath and no uncertainty band (nothing is estimated).
- On a `SuperLSS`, each parameter that has an offset gets its own locked panel last inside that parameter's grid (for example `"Mean · log_e"`), selectable with `plot_data("term", term=sg.OFFSET)`.
- Models fitted without an offset are unchanged. A clone created by the editor's "Refit offsets" also shows its held curves as locked panels (`"held at the edit, not estimated"`) alongside the caller's own offset; refitted again from that clone, it keeps the earlier held curves too.

## Say it like this

```{raw} html
<div class="sg-say">
  <p>&ldquo;In the held-out book, the shortest-exposure band (0.03-0.84 months) has 2.552 times the claims our predictions expected, and full-year policies have 0.830 times. A fixed slope of 1 is steeper than these data support: the free slope is 0.67 ± 0.02.&rdquo;</p>
  <p>&ldquo;When time on cover is known, keeping the offset and adding a smooth of it brings every band inside its interval (0 of 9 outside) and moves the free slope to 1.01 ± 0.02.&rdquo;</p>
  <p>&ldquo;For full-year predictions ahead of cover, we keep the plain offset: across every held-out policy, actual claims over full-year prediction times time on cover sit at 0.989 with the offset alone, against 1.205 with the smooth.&rdquo;</p>
  <p>&ldquo;On calendar cuts in sample, policies under 1 month show 1.856 times expected claims against 0.828 at a full year — and because other terms absorb part of the gap in sample, we repeat the check on held-out rows.&rdquo;</p>
  <p>&ldquo;This check says the offset&#x27;s slope does not fit these data. It does not say why.&rdquo;</p>
</div>
```

<details class="sg-deeper">
<summary>Deeper: how it is built</summary>

1. **Bands and whole-graph intervals.** By default rows are cut into `n_bins=10` equal-weight bands of the offset with tied offsets kept whole (`score_bins`). On `freMTPL2`, `33,791` held-out policies share an exposure of one full year (`12.00-12.00` months), so `9` bands fill. Each band reports actual $\sum w_i y_i$ over expected $\sum w_i \hat\mu_i$. To control the whole graph at level $\alpha$ (`0.05` by default), each of the $m$ filled bands uses Bonferroni level $\alpha / m$ (`0.00556` over 9 bands; `0.00833` over 6 calendar bands). A Poisson GLM and `PoissonLS` use exact Poisson (Garwood) limits (`superglm.stats.garwood_interval`); a binomial GLM uses exact binomial (Clopper and Pearson 1934) limits in low-variance bands; other non-negative `SuperLSS` families use a gamma approximation (Fay and Feuer 1997) so skewed small-count bands are not over-flagged; every other model uses $\text{ratio} \pm z\,\text{SE}$ with the standard error from the fitted law. Zero-weight rows form no band. Any band whose interval excludes 1 flags the check.
2. **The free slope (Cox recalibration with HC0 sandwich).** Holding each row's fitted linear predictor $\hat\eta_i$ fixed, `offset_check` fits the two-parameter recalibration $\eta_i = \hat\eta_i + a + \gamma o_i$ by the model's own family, link and weights (for a `SuperLSS`, on one parameter's $\eta_k$ with the other parameters held). It reports slope $1 + \hat\gamma$ with an HC0 sandwich standard error (robust to overdispersion), $z = \hat\gamma / \text{SE}$, and the level shift $a$. On held-out rows nothing else is estimated; on the fit's own rows other terms absorb part of the departure, pulling the slope toward 1 and making the test conservative (`rows_fitted=True` appends a note saying so). The slope is a note rather than the flag because a slope near 1 can still hide one end that misses.
3. **The smooth (`sg.offset_smooth()`).** `sg.OFFSET` (`"(offset)"`) exposes the model's own offset as a spline input with `select=True` (Marra and Wood 2011): one penalty on wiggle and one on the straight-line null space. REML can therefore shrink $f(o)$ back to zero (the fixed offset), to a straight line (a free slope), or keep a bend. The smooth is centred over the fit rows so its linear part is identified against the intercept. Under `discrete=True` the offset itself stays exact (never binned), while the smooth's input is binned like any numeric term. Because $f(o)$ is fitted against the row's offset, the model's prediction is conditional on that offset taking the value supplied at prediction time.
4. **Named source check (`offset_source=`).** Accepted only when `offset = log(c * source)` holds on every row to $10^{-10}$ relative (`"per_unit"`), or when the source has one offset value per level with at most 20 levels (`"discrete"`, giving one band per level).
5. **Sources.** Goldburd, M., Khare, A., Tevet, D., and Guller, D. (2025 rev.). *Generalized Linear Models for Insurance Rating*, CAS Monograph 5, 2nd ed., §2.6, §6.3.2 and §7.1; Cox, D. R. (1958). Two further applications of a model for binary regression. *Biometrika*, 45(3/4), 562–565; Boos, D. D. (1992). On generalized score tests. *The American Statistician*, 46(4), 327–333; Garwood, F. (1936). Fiducial limits for the Poisson distribution. *Biometrika*, 28(3/4), 437–442; Marra, G., and Wood, S. N. (2011). Practical variable selection for generalized additive models. *Computational Statistics & Data Analysis*, 55(7), 2372–2387.
6. **Reproducing the numbers.** Run `docs/scripts/offset_check_figures.py` against the recounted `freMTPL2` parquet files.

</details>

## Next steps

- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
- [Specify offsets in distributional predictors](specify-distributional-offsets.md)
- [Inspecting results and plotting effects](read-a-summary-and-plot-effects.md)
- [Checking and explaining a distributional fit](check-a-distributional-fit.md)
