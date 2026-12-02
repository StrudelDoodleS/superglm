# Read a return-level plot

How large a single claim should this book expect once a year, once in ten years, or once in a century? A return-level plot turns a fitted tail into those amounts and shows how fast uncertainty grows when you extrapolate.

**What this figure shows (`freMTPL2` recounted claims).** A book-level `Splice` at threshold 20,000 fitted to all 26,383 recounted claims (215 above 20,000, tail scale 23,266, tail shape 0.769). Return levels come from `Splice.predict_quantile` and the 90% band from `splice.tail_.posterior_bounds`. Hover or click any note to highlight its ring.

```{raw} html
<div class="sg-marked" data-marked-chart>
  <div class="sg-marked__layout">
    <div class="sg-marked__plate"><div class="sg-marked__shot">
      <img src="../_static/model-checks/return_levels.png" width="1440" height="870" alt="Return-level plot on log-log axes for 26,383 recounted freMTPL2 claims above threshold 20,000, showing the fitted return-level curve, its 90% tail posterior band from 1 day to 100 book-years, and 215 observed large claims as white dots.">
      <svg class="sg-marked__overlay" viewBox="0 0 1440 870" preserveAspectRatio="none" aria-hidden="true"></svg>
    </div></div>
    <ol class="sg-marked__notes"></ol>
  </div>
  <script type="application/json" class="sg-marked__data">
{
  "width": 1440,
  "height": 870,
  "rings": [
    {
      "id": 1,
      "kind": "fine",
      "cx": 457,
      "cy": 608,
      "rx": 118,
      "ry": 62,
      "r": -28,
      "bx": 317,
      "by": 572,
      "title": "Observed large claims track the fitted line",
      "body": "Between 1-week and 1-month return periods, the white dots follow the blue fitted curve inside its 90% band. The generalised Pareto tail describes the bulk of observed large claims well."
    },
    {
      "id": 2,
      "kind": "note",
      "cx": 1088,
      "cy": 331,
      "rx": 65,
      "ry": 90,
      "r": 0,
      "bx": 999,
      "by": 297,
      "title": "Reading the 1-year and 10-year return levels",
      "body": "At 1 book-year the fitted return level is 1.86m (90% band 0.77m to 3.10m, a 4x span). At 10 book-years it is 11.39m, with a 90% band from 2.72m to 25.88m — already a 10x span from bottom to top."
    },
    {
      "id": 3,
      "kind": "ignore",
      "cx": 828,
      "cy": 380,
      "rx": 49,
      "ry": 30,
      "r": 0,
      "bx": 753,
      "by": 370,
      "title": "Ignore: the single largest claim above the band",
      "body": "The biggest claim observed in the book (4.08m; second largest 1.40m) sits above the 90% band at its 1-year plotting position. The single rarest claim in a sample has the most uncertain empirical return period, so one dot above the band is not proof the tail is wrong."
    },
    {
      "id": 4,
      "kind": "note",
      "cx": 1310,
      "cy": 218,
      "rx": 53,
      "ry": 118,
      "r": 0,
      "bx": 1229,
      "by": 260,
      "title": "Extrapolating to 100 years widens the band to 23x",
      "body": "At 100 book-years the fitted level reaches 64.95m, while the 90% band runs from 8.92m to 201.63m (23x from bottom to top). With 215 claims above 20,000 and a heavy shape of 0.769, a point estimate alone misleads — always quote the band."
    },
    {
      "id": 5,
      "kind": "note",
      "cx": 237,
      "cy": 726,
      "rx": 71,
      "ry": 40,
      "r": 0,
      "bx": 336,
      "by": 738,
      "title": "Anchored to the threshold and exceedance rate",
      "body": "The curve starts at 20,000, exceeded 4.1 times a week across 26,383 claims per book-year. Note that splice.tail_.posterior_bounds carries tail scale and shape uncertainty, not exceedance-rate uncertainty."
    }
  ]
}
  </script>
  <noscript>
    <p class="sg-marked__noscript-note">JavaScript is off, so the numbered rings are not drawn on the chart. Each numbered note still describes the matching region of the figure above:</p>
    <ol class="sg-marked__notes sg-marked__notes--static">
      <li class="sg-marked__item" data-kind="fine" data-ring-id="1"><span class="sg-marked__dot" aria-hidden="true">1</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Observed large claims track the fitted line</strong><span class="sg-marked__tag">fine</span></div><p>Between 1-week and 1-month return periods, the white dots follow the blue fitted curve inside its 90% band. The generalised Pareto tail describes the bulk of observed large claims well.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="2"><span class="sg-marked__dot" aria-hidden="true">2</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Reading the 1-year and 10-year return levels</strong><span class="sg-marked__tag">note</span></div><p>At 1 book-year the fitted return level is 1.86m (90% band 0.77m to 3.10m, a 4x span). At 10 book-years it is 11.39m, with a 90% band from 2.72m to 25.88m — already a 10x span from bottom to top.</p></div></li>
      <li class="sg-marked__item" data-kind="ignore" data-ring-id="3"><span class="sg-marked__dot" aria-hidden="true">3</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Ignore: the single largest claim above the band</strong><span class="sg-marked__tag">ignore</span></div><p>The biggest claim observed in the book (4.08m; second largest 1.40m) sits above the 90% band at its 1-year plotting position. The single rarest claim in a sample has the most uncertain empirical return period, so one dot above the band is not proof the tail is wrong.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="4"><span class="sg-marked__dot" aria-hidden="true">4</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Extrapolating to 100 years widens the band to 23x</strong><span class="sg-marked__tag">note</span></div><p>At 100 book-years the fitted level reaches 64.95m, while the 90% band runs from 8.92m to 201.63m (23x from bottom to top). With 215 claims above 20,000 and a heavy shape of 0.769, a point estimate alone misleads — always quote the band.</p></div></li>
      <li class="sg-marked__item" data-kind="note" data-ring-id="5"><span class="sg-marked__dot" aria-hidden="true">5</span><div class="sg-marked__copy"><div class="sg-marked__head"><strong>Anchored to the threshold and exceedance rate</strong><span class="sg-marked__tag">note</span></div><p>The curve starts at 20,000, exceeded 4.1 times a week across 26,383 claims per book-year. Note that splice.tail_.posterior_bounds carries tail scale and shape uncertainty, not exceedance-rate uncertainty.</p></div></li>
    </ol>
  </noscript>
</div>
```

## Six shapes you will see

Return period runs left to right on a log axis; claim amount runs up on a log axis. Dots are observed claims above the threshold; the shaded ribbon is the tail's posterior band.

```{raw} html
<div class="sg-shapes">
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Dots track the curve inside the band"><polygon points="24.6,130.7 29.9,128.0 35.2,125.3 40.5,122.6 45.8,119.8 51.1,117.0 56.4,114.2 61.7,111.4 67.0,108.5 72.3,105.6 77.6,102.7 82.9,99.8 88.2,96.9 93.5,93.9 98.8,91.0 104.1,88.0 109.4,85.0 114.7,81.9 120.0,78.9 125.3,75.9 130.6,72.8 135.9,69.7 141.2,66.6 146.5,63.5 151.8,60.4 157.1,57.3 162.4,54.1 167.7,51.0 173.0,47.8 178.3,44.6 183.6,41.4 188.9,38.2 194.2,35.0 199.5,31.7 204.8,28.5 210.1,25.2 215.4,22.0 215.4,65.5 210.1,67.3 204.8,69.1 199.5,70.9 194.2,72.8 188.9,74.6 183.6,76.5 178.3,78.3 173.0,80.2 167.7,82.1 162.4,84.0 157.1,85.9 151.8,87.9 146.5,89.8 141.2,91.8 135.9,93.8 130.6,95.8 125.3,97.8 120.0,99.8 114.7,101.8 109.4,103.9 104.1,105.9 98.8,108.0 93.5,110.1 88.2,112.2 82.9,114.4 77.6,116.5 72.3,118.7 67.0,120.9 61.7,123.1 56.4,125.3 51.1,127.6 45.8,129.9 40.5,132.2 35.2,134.5 29.9,136.9 24.6,139.2" fill="#DCE6F5"/><path d="M24.6,135.0 L29.9,132.4 L35.2,129.9 L40.5,127.4 L45.8,124.8 L51.1,122.3 L56.4,119.8 L61.7,117.2 L67.0,114.7 L72.3,112.2 L77.6,109.6 L82.9,107.1 L88.2,104.6 L93.5,102.0 L98.8,99.5 L104.1,97.0 L109.4,94.4 L114.7,91.9 L120.0,89.4 L125.3,86.8 L130.6,84.3 L135.9,81.7 L141.2,79.2 L146.5,76.7 L151.8,74.1 L157.1,71.6 L162.4,69.1 L167.7,66.5 L173.0,64.0 L178.3,61.5 L183.6,58.9 L188.9,56.4 L194.2,53.9 L199.5,51.3 L204.8,48.8 L210.1,46.3 L215.4,43.7" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><circle cx="35.2" cy="135.9" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="50.0" cy="125.0" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="64.9" cy="120.9" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="79.7" cy="109.9" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="94.6" cy="105.8" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="109.4" cy="94.8" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="124.2" cy="90.7" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="139.1" cy="79.8" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Dots track the curve inside the band</h3><p>The fitted tail agrees with the large claims observed so far.</p><p class="sg-shape__do">Use the return levels and always report the band alongside the point estimate.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Steep upward bend for a heavy tail"><polygon points="24.6,135.0 29.9,134.1 35.2,133.0 40.5,131.6 45.8,130.1 51.1,128.4 56.4,126.5 61.7,124.5 67.0,122.3 72.3,119.9 77.6,117.4 82.9,114.8 88.2,112.0 93.5,109.1 98.8,106.0 104.1,102.9 109.4,99.5 114.7,96.1 120.0,92.5 125.3,88.8 130.6,85.0 135.9,81.1 141.2,77.1 146.5,72.9 151.8,68.6 157.1,64.2 162.4,59.7 167.7,55.1 173.0,50.4 178.3,45.6 183.6,40.7 188.9,35.6 194.2,30.5 199.5,25.3 204.8,19.9 210.1,14.5 215.4,14.0 215.4,57.1 210.1,60.8 204.8,64.4 199.5,68.0 194.2,71.5 188.9,74.9 183.6,78.2 178.3,81.5 173.0,84.8 167.7,87.9 162.4,91.0 157.1,94.1 151.8,97.0 146.5,99.9 141.2,102.8 135.9,105.5 130.6,108.2 125.3,110.8 120.0,113.3 114.7,115.8 109.4,118.2 104.1,120.5 98.8,122.7 93.5,124.8 88.2,126.9 82.9,128.8 77.6,130.7 72.3,132.5 67.0,134.1 61.7,135.7 56.4,137.2 51.1,138.5 45.8,139.8 40.5,140.9 35.2,141.9 29.9,142.7 24.6,143.4" fill="#DCE6F5"/><path d="M24.6,139.2 L29.9,138.4 L35.2,137.4 L40.5,136.3 L45.8,135.0 L51.1,133.5 L56.4,131.9 L61.7,130.1 L67.0,128.2 L72.3,126.2 L77.6,124.1 L82.9,121.8 L88.2,119.4 L93.5,117.0 L98.8,114.4 L104.1,111.7 L109.4,108.9 L114.7,105.9 L120.0,102.9 L125.3,99.8 L130.6,96.6 L135.9,93.3 L141.2,89.9 L146.5,86.4 L151.8,82.8 L157.1,79.2 L162.4,75.4 L167.7,71.5 L173.0,67.6 L178.3,63.6 L183.6,59.5 L188.9,55.3 L194.2,51.0 L199.5,46.6 L204.8,42.2 L210.1,37.6 L215.4,33.0" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><circle cx="35.2" cy="136.1" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="50.0" cy="132.4" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="64.9" cy="127.6" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="79.7" cy="121.8" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="94.6" cy="115.1" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="109.4" cy="107.5" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="124.2" cy="99.1" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Steep upward curve (heavy tail)</h3><p>Positive tail shape makes extreme quantiles grow rapidly with return period.</p><p class="sg-shape__do">Verify policy limits, excess layers and threshold stability before quoting.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Curve flattens for a bounded or capped tail"><polygon points="24.6,120.6 29.9,115.1 35.2,110.0 40.5,105.3 45.8,100.9 51.1,96.9 56.4,93.1 61.7,89.7 67.0,86.5 72.3,83.6 77.6,80.8 82.9,78.3 88.2,76.0 93.5,73.8 98.8,71.8 104.1,69.9 109.4,68.2 114.7,66.5 120.0,65.0 125.3,63.6 130.6,62.3 135.9,61.0 141.2,59.9 146.5,58.8 151.8,57.8 157.1,56.8 162.4,55.9 167.7,55.0 173.0,54.2 178.3,53.5 183.6,52.8 188.9,52.1 194.2,51.4 199.5,50.8 204.8,50.2 210.1,49.6 215.4,49.1 215.4,78.1 210.1,78.1 204.8,78.2 199.5,78.2 194.2,78.3 188.9,78.4 183.6,78.5 178.3,78.7 173.0,78.9 167.7,79.2 162.4,79.5 157.1,79.8 151.8,80.2 146.5,80.7 141.2,81.2 135.9,81.9 130.6,82.5 125.3,83.3 120.0,84.2 114.7,85.2 109.4,86.2 104.1,87.4 98.8,88.8 93.5,90.2 88.2,91.9 82.9,93.7 77.6,95.6 72.3,97.8 67.0,100.2 61.7,102.9 56.4,105.7 51.1,108.9 45.8,112.4 40.5,116.2 35.2,120.4 29.9,125.0 24.6,130.0" fill="#DCE6F5"/><path d="M24.6,125.3 L29.9,120.0 L35.2,115.2 L40.5,110.7 L45.8,106.7 L51.1,102.9 L56.4,99.4 L61.7,96.3 L67.0,93.4 L72.3,90.7 L77.6,88.2 L82.9,86.0 L88.2,83.9 L93.5,82.0 L98.8,80.3 L104.1,78.7 L109.4,77.2 L114.7,75.8 L120.0,74.6 L125.3,73.5 L130.6,72.4 L135.9,71.4 L141.2,70.6 L146.5,69.7 L151.8,69.0 L157.1,68.3 L162.4,67.7 L167.7,67.1 L173.0,66.6 L178.3,66.1 L183.6,65.6 L188.9,65.2 L194.2,64.8 L199.5,64.5 L204.8,64.2 L210.1,63.9 L215.4,63.6" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><circle cx="35.2" cy="115.2" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="50.0" cy="103.6" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="64.9" cy="94.5" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="79.7" cy="87.3" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="94.6" cy="81.7" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="109.4" cy="77.2" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="124.2" cy="73.7" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Curve flattens to a ceiling</h3><p>Tail shape is near zero or negative, implying a light or bounded upper tail.</p><p class="sg-shape__do">Check whether claims were capped at a limit and pass censored= if so.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Run of dots above the band"><polygon points="24.6,129.9 29.9,128.3 35.2,126.6 40.5,124.9 45.8,123.2 51.1,121.4 56.4,119.7 61.7,118.0 67.0,116.2 72.3,114.4 77.6,112.7 82.9,110.9 88.2,109.1 93.5,107.3 98.8,105.5 104.1,103.7 109.4,101.9 114.7,100.0 120.0,98.2 125.3,96.4 130.6,94.5 135.9,92.7 141.2,90.8 146.5,89.0 151.8,87.1 157.1,85.3 162.4,83.4 167.7,81.5 173.0,79.6 178.3,77.7 183.6,75.9 188.9,74.0 194.2,72.1 199.5,70.2 204.8,68.2 210.1,66.3 215.4,64.4 215.4,93.0 210.1,94.2 204.8,95.4 199.5,96.6 194.2,97.7 188.9,98.9 183.6,100.1 178.3,101.3 173.0,102.5 167.7,103.7 162.4,104.9 157.1,106.1 151.8,107.3 146.5,108.6 141.2,109.8 135.9,111.0 130.6,112.2 125.3,113.5 120.0,114.7 114.7,116.0 109.4,117.3 104.1,118.5 98.8,119.8 93.5,121.1 88.2,122.4 82.9,123.6 77.6,124.9 72.3,126.3 67.0,127.6 61.7,128.9 56.4,130.2 51.1,131.6 45.8,132.9 40.5,134.3 35.2,135.7 29.9,137.1 24.6,138.5" fill="#DCE6F5"/><path d="M24.6,134.2 L29.9,132.7 L35.2,131.1 L40.5,129.6 L45.8,128.1 L51.1,126.5 L56.4,125.0 L61.7,123.4 L67.0,121.9 L72.3,120.3 L77.6,118.8 L82.9,117.3 L88.2,115.7 L93.5,114.2 L98.8,112.6 L104.1,111.1 L109.4,109.6 L114.7,108.0 L120.0,106.5 L125.3,104.9 L130.6,103.4 L135.9,101.9 L141.2,100.3 L146.5,98.8 L151.8,97.2 L157.1,95.7 L162.4,94.1 L167.7,92.6 L173.0,91.1 L178.3,89.5 L183.6,88.0 L188.9,86.4 L194.2,84.9 L199.5,83.4 L204.8,81.8 L210.1,80.3 L215.4,78.7" fill="none" stroke="#D6402B" stroke-width="2.5"/><circle cx="39.4" cy="129.1" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="54.3" cy="118.1" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="69.1" cy="107.2" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="84.0" cy="92.1" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="98.8" cy="77.0" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="113.6" cy="62.0" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="128.5" cy="46.9" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Run of observed dots above the band</h3><p>Several of the largest claims sit systematically higher than the fitted tail predicts.</p><p class="sg-shape__do">Revisit the threshold choice or check whether the tail shape hit a wall.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Single largest dot above the band"><polygon points="24.6,131.1 29.9,128.6 35.2,126.1 40.5,123.6 45.8,121.0 51.1,118.4 56.4,115.8 61.7,113.2 67.0,110.6 72.3,107.9 77.6,105.3 82.9,102.6 88.2,99.9 93.5,97.2 98.8,94.5 104.1,91.8 109.4,89.0 114.7,86.3 120.0,83.5 125.3,80.8 130.6,78.0 135.9,75.2 141.2,72.4 146.5,69.6 151.8,66.8 157.1,63.9 162.4,61.1 167.7,58.2 173.0,55.4 178.3,52.5 183.6,49.6 188.9,46.8 194.2,43.9 199.5,41.0 204.8,38.0 210.1,35.1 215.4,32.2 215.4,70.9 210.1,72.6 204.8,74.3 199.5,76.1 194.2,77.8 188.9,79.6 183.6,81.4 178.3,83.2 173.0,85.0 167.7,86.8 162.4,88.6 157.1,90.4 151.8,92.2 146.5,94.0 141.2,95.9 135.9,97.8 130.6,99.6 125.3,101.5 120.0,103.4 114.7,105.3 109.4,107.2 104.1,109.1 98.8,111.0 93.5,113.0 88.2,114.9 82.9,116.9 77.6,118.9 72.3,120.9 67.0,122.9 61.7,124.9 56.4,127.0 51.1,129.1 45.8,131.1 40.5,133.2 35.2,135.4 29.9,137.5 24.6,139.7" fill="#DCE6F5"/><path d="M24.6,135.4 L29.9,133.1 L35.2,130.7 L40.5,128.4 L45.8,126.1 L51.1,123.7 L56.4,121.4 L61.7,119.1 L67.0,116.8 L72.3,114.4 L77.6,112.1 L82.9,109.8 L88.2,107.4 L93.5,105.1 L98.8,102.8 L104.1,100.4 L109.4,98.1 L114.7,95.8 L120.0,93.5 L125.3,91.1 L130.6,88.8 L135.9,86.5 L141.2,84.1 L146.5,81.8 L151.8,79.5 L157.1,77.2 L162.4,74.8 L167.7,72.5 L173.0,70.2 L178.3,67.8 L183.6,65.5 L188.9,63.2 L194.2,60.9 L199.5,58.5 L204.8,56.2 L210.1,53.9 L215.4,51.5" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><circle cx="35.2" cy="135.9" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="50.0" cy="125.0" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="64.9" cy="120.9" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="79.7" cy="109.9" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="94.6" cy="105.8" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="109.4" cy="94.8" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="124.2" cy="90.7" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="145.4" cy="56.5" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>One top dot sits above the band</h3><p>The largest observed claim has a noisy plotting position and could be a 5-year event in a 1-year sample.</p><p class="sg-shape__do">Do not refit on one outlier alone; check the rest of the curve and threshold stability.</p></div>
  <div class="sg-shape"><svg viewBox="0 0 240 165" role="img" aria-label="Band explodes at long return periods"><polygon points="24.6,130.4 29.9,128.2 35.2,126.0 40.5,123.8 45.8,121.5 51.1,119.1 56.4,116.7 61.7,114.2 67.0,111.7 72.3,109.1 77.6,106.4 82.9,103.7 88.2,100.9 93.5,98.0 98.8,95.1 104.1,92.1 109.4,89.1 114.7,85.9 120.0,82.7 125.3,79.5 130.6,76.1 135.9,72.7 141.2,69.2 146.5,65.6 151.8,62.0 157.1,58.3 162.4,54.5 167.7,50.7 173.0,46.7 178.3,42.7 183.6,38.6 188.9,34.4 194.2,30.2 199.5,25.9 204.8,21.5 210.1,17.0 215.4,14.0 215.4,106.0 210.1,105.6 204.8,105.2 199.5,104.9 194.2,104.7 188.9,104.5 183.6,104.5 178.3,104.5 173.0,104.6 167.7,104.8 162.4,105.0 157.1,105.3 151.8,105.7 146.5,106.2 141.2,106.8 135.9,107.4 130.6,108.1 125.3,108.8 120.0,109.7 114.7,110.6 109.4,111.6 104.1,112.6 98.8,113.7 93.5,114.9 88.2,116.2 82.9,117.5 77.6,118.9 72.3,120.3 67.0,121.8 61.7,123.4 56.4,125.0 51.1,126.7 45.8,128.5 40.5,130.3 35.2,132.1 29.9,134.0 24.6,136.0" fill="#DCE6F5"/><path d="M24.6,133.2 L29.9,131.1 L35.2,129.1 L40.5,127.0 L45.8,125.0 L51.1,122.9 L56.4,120.9 L61.7,118.8 L67.0,116.8 L72.3,114.7 L77.6,112.6 L82.9,110.6 L88.2,108.5 L93.5,106.5 L98.8,104.4 L104.1,102.4 L109.4,100.3 L114.7,98.3 L120.0,96.2 L125.3,94.1 L130.6,92.1 L135.9,90.0 L141.2,88.0 L146.5,85.9 L151.8,83.9 L157.1,81.8 L162.4,79.8 L167.7,77.7 L173.0,75.7 L178.3,73.6 L183.6,71.5 L188.9,69.5 L194.2,67.4 L199.5,65.4 L204.8,63.3 L210.1,61.3 L215.4,59.2" fill="none" stroke="#2E5AAC" stroke-width="2.5"/><circle cx="35.2" cy="135.9" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="50.0" cy="125.0" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="64.9" cy="120.9" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="79.7" cy="109.9" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="94.6" cy="105.8" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><circle cx="109.4" cy="94.8" r="3.2" fill="#ffffff" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="151" x2="226" y2="151" stroke="#15171C" stroke-width="1.2"/><line x1="14" y1="14" x2="14" y2="151" stroke="#15171C" stroke-width="1.2"/></svg><h3>Band spans orders of magnitude at long T</h3><p>Extrapolating far past the sample horizon with few large claims leaves huge shape uncertainty.</p><p class="sg-shape__do">Report the range honestly and avoid single-number claims at 100-year horizons.</p></div>
</div>
```

## How to draw it

```python
import numpy as np
import pandas as pd
from superglm import LogNormalLS, Splice

u = 20_000.0
splice = Splice(LogNormalLS(), threshold=u).fit(X, y)
row = X.iloc[:1]
n_year = len(y)
q = float(splice.predict_survival(row, u)[0])

T = np.geomspace(1.0 / (n_year * q) * 1.001, 100.0, 120)
levels = splice.predict_quantile(
    pd.concat([row] * len(T), ignore_index=True),
    1.0 - 1.0 / (T * n_year),
)
p_tail = 1.0 - 1.0 / (T * n_year * q)
bands = [
    splice.tail_.posterior_bounds(row, ("quantile", float(p)), n_draws=2000, level=0.9, seed=3).iloc[0]
    for p in p_tail
]
lower = u + np.array([b["lower"] for b in bands])
upper = u + np.array([b["upper"] for b in bands])
```

## Say it like this

```{raw} html
<div class="sg-say">
  <p>&ldquo;Every point along the bottom is a return period: how big a claim to expect once a month, once a year, once in ten years.&rdquo;</p>
  <p>&ldquo;Our 215 observed claims above 20,000 follow the fitted tail closely up to about a year.&rdquo;</p>
  <p>&ldquo;The 10-year return level is 11.39m, with a 90% band from 2.72m to 25.88m — quote the band, because 215 large claims cannot pin down a 10-year or 100-year claim to one number.&rdquo;</p>
  <p>&ldquo;Our single largest observed claim (4.08m) sits above the 1-year band because one book-year of data cannot tell whether that event was a 1-year claim or a 5-year claim.&rdquo;</p>
</div>
```

<details class="sg-deeper">
<summary>Deeper: how it is built</summary>

1. **Return level formula.** For a book generating $n_{\text{year}}$ claims per year with threshold exceedance probability $q = P(Y > u)$, the $T$-year return level is the claim amount $z_T$ exceeded once every $T$ years on average: $P(Y > z_T) = 1 / (T \cdot n_{\text{year}})$, giving $z_T = u + (\sigma / \xi)[(T \cdot n_{\text{year}} \cdot q)^\xi - 1]$ for $\xi \ne 0$. `Splice.predict_quantile(X, 1 - 1 / (T * n_year))` evaluates this directly, including the $\xi \to 0$ limit.
2. **Plotting positions.** The $m$ observed claims above $u$, sorted largest first ($y_{(1)} \ge \dots \ge y_{(m)}$), are plotted at Weibull empirical return periods $T_{(k)} = (n_{\text{year}} + 1) / (k \cdot n_{\text{year}})$.
3. **What the band includes.** `splice.tail_.posterior_bounds(row, ("quantile", p))` pushes posterior draws of the GPD scale and shape through the conditional tail quantile. It captures tail-parameter uncertainty; uncertainty in the exceedance rate $q$ is separate (roughly $\pm 1/\sqrt{m}$, about $\pm 7\%$ for $m = 215$).
4. **Source.** Coles, S. (2001). *An Introduction to Statistical Modeling of Extreme Values*, §4.3.3, Springer.
5. **Reproducing the numbers.** Run `docs/scripts/model_checks_figures.py` (Stage 1.3).

</details>

## Next steps

- [Read a threshold stability plot](read-threshold-stability.md)
- [Which chart answers which question](../explanation/which-chart-answers-which-question.md)
- [Seeing the fitted law of one row](fit-a-distributional-model.md#seeing-the-fitted-law-of-one-row)
