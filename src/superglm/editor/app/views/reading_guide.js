// @ts-check
/**
 * A check's reading guide: a side panel beside its plot, opened only by the Reading guide button
 * in the view's header or the link at the end of the check's Help, and closed by that button,
 * its own ×, Escape, or the view moving to another graph. It holds the band section, then each
 * shape as a small sketch with what it means and what to try, then the numbers and the readings
 * where the check has them, then notes and sources; the Q-Q
 * and PIT guides also offer a lineup, this plot hidden among eight drawn from a model that fits.
 *
 * Its lifecycle is `READING_GUIDE`, moved by `moveGuide`, and `bindReadingGuide` is the one
 * owner of the panel, its button and the guide's state.
 */

import { mapRole } from "../chart/check_plots.js";
import { normQuantile } from "../distribution/math.js";
import { escapeHTML } from "../format.js";
import { defineMachine } from "../state/machine.js";
import { GUIDES, fillParameter } from "./guide_content.js";

/** @typedef {import('../api/contracts.js').GraphKind|import('../api/contracts.js').FacetKind} GraphKind a graph's kind, or a facet's a mode draws */
/** @typedef {import('../api/contracts.js').CheckBody} CheckBody */
/** @typedef {import('./guide_content.js').Guide} Guide */
/** @typedef {import('./guide_content.js').Shape} Shape */
/** @typedef {import('./guide_content.js').GuideDirection} GuideDirection */
/** @typedef {import('./guide_content.js').SketchPlot} SketchPlot */
/** @typedef {'closed'|'open'|'lineup'|'revealed'} GuideState */
/** @typedef {'open'|'close'|'show'|'hide'|'reveal'|'renew'} GuideEvent */
/**
 * The guide: closed; open on graph `kind`; open with its lineup shown; and with the lineup's
 * own plot revealed, for the answer of model `revision` (null in every other state).
 * @typedef {{state: GuideState, kind: GraphKind|null, revision: number|null}} ReadingGuide
 */
/**
 * What the guide reads of the graph on screen: its kind, the model's second parameter and which
 * way it moves the spread, the edited model's answered body (null until there is one), and the
 * model revision that body answers, which seeds the lineup, so the body and its lineup always
 * belong to one model.
 * @typedef {{kind: GraphKind, param: string, direction: GuideDirection, body: CheckBody|null,
 *   revision: number}} GuideModel
 */

/**
 * The guide's lifecycle. `open` is its button or its Help link pressed while closed; `close` is
 * the button pressed again, its ×, Escape, or the view leaving the graph; `show` and `hide` the
 * lineup's button, and `reveal` marking this plot among the lineup's; `renew` a new model's
 * answer drawn after a reveal, whose lineup is shown again with nothing marked.
 */
export const READING_GUIDE = defineMachine({
  name: "reading guide",
  initial: "closed",
  moves: {
    closed: { open: "open" },
    open: { close: "closed", show: "lineup" },
    lineup: { close: "closed", hide: "open", reveal: "revealed" },
    revealed: { close: "closed", hide: "open", renew: "lineup" },
  },
});

/** @type {Readonly<ReadingGuide>} */
export const CLOSED_GUIDE = Object.freeze({ state: "closed", kind: null, revision: null });

/**
 * The guide after `event`, opening on `kind`, revealing the answer of model `revision`; the same
 * guide where its state does not take it.
 * @param {ReadingGuide} guide @param {GuideEvent} event @param {GraphKind|null} [kind]
 * @param {number|null} [revision]
 * @returns {ReadingGuide}
 */
export function moveGuide(guide, event, kind = guide.kind, revision = null) {
  const state = READING_GUIDE.next(guide.state, event);
  if (state === null || (event === "open" && kind === null)) return guide;
  if (state === "closed") return CLOSED_GUIDE;
  return Object.freeze({ state, kind: event === "open" ? kind : guide.kind, revision: state === "revealed" ? revision : null });
}

// A sketch's box and the part of it the plot takes.
const SKETCH = Object.freeze({ width: 104, height: 64, left: 8, right: 100, top: 4, bottom: 60 });
/** The 21 normal plotting positions the Q-Q and worm sketches are drawn at. */
export const Z21 = Object.freeze(Array.from({ length: 21 }, (_, i) => normQuantile((i + 0.5) / 21)));
// Quantile calibration's predicted quantiles, as its payload sends them.
const CALIBRATION_P = Object.freeze([0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]);

/** @param {number} v a coordinate, written to 0.1 px */
const n = (v) => String(Math.round(v * 10) / 10);
/** @param {number} v @param {number} lo @param {number} hi */
const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
/**
 * @param {number} d0 @param {number} d1 @param {number} r0 @param {number} r1
 * @returns {(v: number) => number} the map from [d0, d1] to [r0, r1]
 */
const linear = (d0, d1, r0, r1) => (v) => r0 + ((v - d0) * (r1 - r0)) / (d1 - d0);
/** @param {Array<[number, number]>} points */
const line = (points) => points.map(([x, y], i) => `${i ? "L" : "M"}${n(x)} ${n(y)}`).join("");
/** @param {Array<[number, number]>} points @param {number} r */
const dots = (points, r) => points.map(([x, y]) => `M${n(x - r)} ${n(y)}a${r} ${r} 0 1 0 ${2 * r} 0a${r} ${r} 0 1 0 ${-2 * r} 0`).join("");
/** @param {string} role @param {string} d */
const path = (role, d) => (d ? `<path class="check-${role}" d="${d}"></path>` : "");
/** @param {number} left @param {number} top @param {number} right @param {number} bottom */
const box = (left, top, right, bottom) => `M${n(left)} ${n(top)}H${n(right)}V${n(bottom)}H${n(left)}Z`;
/** @param {Array<[number, number]>} upper @param {Array<[number, number]>} lower */
const band = (upper, lower) => `${line([...upper, ...[...lower].reverse()])}Z`;
const AXES = `<path class="guide-sketch-axis" d="M${SKETCH.left} ${SKETCH.top}V${SKETCH.bottom}H${SKETCH.right}"></path>`;

/**
 * `count` slots across the sketch's plot, each with its middle and its two sides.
 * @param {number} count @returns {Array<{middle: number, left: number, right: number}>}
 */
function slots(count) {
  const width = (SKETCH.right - SKETCH.left) / count;
  return Array.from({ length: count }, (_, i) => ({
    middle: SKETCH.left + (i + 0.5) * width, left: SKETCH.left + i * width, right: SKETCH.left + (i + 1) * width,
  }));
}

/** @type {Readonly<Record<SketchPlot, (shape: Shape) => string>>} */
const SKETCHES = Object.freeze({
  qq(shape) {
    const sx = linear(-2.4, 2.4, SKETCH.left, SKETCH.right);
    const sy = (/** @type {number} */ v) => linear(2.9, -2.9, SKETCH.top, SKETCH.bottom)(clamp(v, -2.9, 2.9));
    const zs = Array.from({ length: 25 }, (_, i) => -2.4 + 0.2 * i);
    const half = (/** @type {number} */ z) => 0.22 + 0.09 * z * z;
    const ys = Z21.map((z) => shape.sketch(z, 0));
    const chord = shape.chord ? `<path class="guide-sketch-chord" d="${line([[sx(Z21[0]), sy(ys[0])], [sx(Z21[20]), sy(ys[20])]])}"></path>` : "";
    return path("band", band(zs.map((z) => [sx(z), sy(z + half(z))]), zs.map((z) => [sx(z), sy(z - half(z))])))
      + path("reference", line([[sx(-2.4), sy(-2.4)], [sx(2.4), sy(2.4)]])) + chord
      + path("edited", dots(Z21.map((z, i) => [sx(z), sy(ys[i])]), 1.9));
  },
  worm(shape) {
    const sx = linear(-2.4, 2.4, SKETCH.left, SKETCH.right);
    const sy = (/** @type {number} */ v) => linear(1.2, -1.2, SKETCH.top, SKETCH.bottom)(clamp(v, -1.2, 1.2));
    const zs = Array.from({ length: 25 }, (_, i) => -2.4 + 0.2 * i);
    const half = (/** @type {number} */ z) => 0.18 + 0.06 * z * z;
    return path("band", band(zs.map((z) => [sx(z), sy(half(z))]), zs.map((z) => [sx(z), sy(-half(z))])))
      + path("reference", line([[SKETCH.left, sy(0)], [SKETCH.right, sy(0)]]))
      + path("edited", dots(Z21.map((z) => [sx(z), sy(shape.sketch(z, 0))]), 1.9));
  },
  pit(shape) {
    const sy = linear(0, 2, SKETCH.bottom, SKETCH.top);
    const bars = slots(10).map(({ middle, left, right }) => box(left + 1, sy(Math.min(2, shape.sketch((middle - SKETCH.left) / (SKETCH.right - SKETCH.left), 0))), right - 1, SKETCH.bottom)).join("");
    return path("band", box(SKETCH.left, sy(1.25), SKETCH.right, sy(0.75))) + path("edited", bars)
      + path("reference", line([[SKETCH.left, sy(1)], [SKETCH.right, sy(1)]]));
  },
  ae(shape) {
    const sy = (/** @type {number} */ v) => linear(0.4, 1.6, SKETCH.bottom, SKETCH.top)(clamp(v, 0.4, 1.6));
    const groups = slots(8).map(({ middle }) => [middle, shape.sketch((middle - SKETCH.left) / (SKETCH.right - SKETCH.left), 0)]);
    return path("reference", line([[SKETCH.left, sy(1)], [SKETCH.right, sy(1)]]))
      + path("interval", groups.map(([x, v]) => `M${n(x)} ${n(sy(v - 0.13))}V${n(sy(v + 0.13))}`).join(""))
      + path("edited", dots(groups.map(([x, v]) => [x, sy(v)]), 1.9));
  },
  calibration(shape) {
    const floor = Math.log10(0.002);
    const sy = (/** @type {number} */ share) => linear(0, floor, SKETCH.top, SKETCH.bottom)(clamp(Math.log10(Math.max(share, 0.002)), floor, 0));
    const at = slots(CALIBRATION_P.length).map(({ middle }) => middle);
    const expected = CALIBRATION_P.map((p) => 1 - p);
    return path("band", band(at.map((x, i) => [x, sy(expected[i] * 1.6)]), at.map((x, i) => [x, sy(expected[i] / 1.6)])))
      + path("reference", line(at.map((x, i) => [x, sy(expected[i])])))
      + path("edited", dots(at.map((x, i) => [x, sy(shape.sketch(CALIBRATION_P[i], 0))]), 1.9));
  },
  residuals(shape) {
    const reference = shape.reference ?? 0;
    const sy = (/** @type {number} */ v) => linear(reference + 0.9, reference - 0.9, SKETCH.top, SKETCH.bottom)(clamp(v, reference - 0.9, reference + 0.9));
    const bins = slots(10).map(({ middle }) => [middle, shape.sketch((middle - SKETCH.left) / (SKETCH.right - SKETCH.left), 0)]);
    return path("band", box(SKETCH.left, sy(reference + 0.35), SKETCH.right, sy(reference - 0.35)))
      + path("reference", line([[SKETCH.left, sy(reference)], [SKETCH.right, sy(reference)]]))
      + path("edited", dots(bins.map(([x, v]) => [x, sy(v)]), 1.9));
  },
  map(shape) {
    const across = slots(6);
    const height = (SKETCH.bottom - SKETCH.top) / 6;
    /** @type {Map<string, string[]>} */
    const cells = new Map();
    for (const [i, column] of across.entries()) {
      for (let j = 0; j < 6; j++) {
        const role = mapRole(shape.sketch((i + 0.5) / 6, (j + 0.5) / 6), 1) ?? "map-zero";
        const top = SKETCH.bottom - (j + 1) * height;
        cells.set(role, [...(cells.get(role) ?? []), box(column.left + 0.5, top + 0.5, column.right - 0.5, top + height - 0.5)]);
      }
    }
    return [...cells].map(([role, d]) => path(role, d.join(""))).join("");
  },
  stair(shape) {
    // The plot stops above the foot, where a zero step's strip sits below a broken axis.
    const sx = linear(0, 1, SKETCH.left, SKETCH.right);
    const sy = (/** @type {number} */ v) => linear(-0.05, 1.05, SKETCH.bottom - 6, SKETCH.top)(clamp(v, -0.05, 1.05));
    const xs = Array.from({ length: 21 }, (_, i) => i / 20);
    const half = (/** @type {number} */ x) => 0.07 + 0.12 * Math.abs(x - 0.4);
    let d = "";
    let height = -Infinity;
    // Whether the next step joins the one before by a riser; the zero strip's step stands apart.
    let joined = false;
    for (const [k, { left, right }] of slots(8).entries()) {
      if (shape.zero && k === 0) {
        d += `M${n(left)} ${n(SKETCH.bottom - 2.5)}H${n(right)}`;
        continue;
      }
      // Steps only rise, as the rows' recalibration does.
      height = Math.max(height, shape.sketch((k + 0.5) / 8, 0));
      d += `${joined ? "V" : `M${n(left)} `}${n(sy(height))}H${n(right)}`;
      joined = true;
    }
    return path("band", band(xs.map((x) => [sx(x), sy(x + half(x))]), xs.map((x) => [sx(x), sy(x - half(x))])))
      + path("reference", line([[sx(0), sy(0)], [sx(1), sy(1)]])) + path("line", d);
  },
  gain(shape) {
    const sx = linear(0, 1, SKETCH.left, SKETCH.right);
    const sy = (/** @type {number} */ v) => linear(1, -1, SKETCH.top, SKETCH.bottom)(clamp(v, -1, 1));
    const xs = Array.from({ length: 41 }, (_, i) => i / 40);
    const width = shape.width ?? (() => 0.15);
    const at = (/** @type {number} */ x) => shape.sketch(x, 0);
    const inner = shape.inner;
    return path("band", band(xs.map((x) => [sx(x), sy(at(x) + width(x))]), xs.map((x) => [sx(x), sy(at(x) - width(x))])))
      + (inner ? path("band-inner", band(xs.map((x) => [sx(x), sy(at(x) + inner(x))]), xs.map((x) => [sx(x), sy(at(x) - inner(x))]))) : "")
      + path("reference", line([[SKETCH.left, sy(0)], [SKETCH.right, sy(0)]]))
      + path("line", line(xs.map((x) => [sx(x), sy(at(x))])));
  },
  luck(shape) {
    const sx = linear(0, 1, SKETCH.left, SKETCH.right);
    const sy = (/** @type {number} */ v) => linear(0, 1, SKETCH.bottom, SKETCH.top)(clamp(v, 0, 1));
    const luck = shape.luck ?? (() => 0);
    const along = (/** @type {number} */ x) => (x - SKETCH.left) / (SKETCH.right - SKETCH.left);
    if (shape.counts) {
      // A count model's bars, with the luck line a tick across each.
      const counts = slots(shape.counts);
      return path("edited", counts.map(({ middle, left, right }) => box(left + 2, sy(shape.sketch(along(middle), 0)), right - 2, SKETCH.bottom)).join(""))
        + path("reference", counts.map(({ middle, left, right }) => `M${n(left + 0.5)} ${n(sy(luck(along(middle))))}H${n(right - 0.5)}`).join(""));
    }
    // Fine enough to draw a spike at one value.
    const xs = Array.from({ length: 121 }, (_, i) => i / 120);
    return path("reference", line(xs.map((x) => [sx(x), sy(luck(x))])))
      + path("line", line(xs.map((x) => [sx(x), sy(shape.sketch(x, 0))])));
  },
});

/**
 * A shape's sketch, drawn as `plot` draws it in the plots' own roles.
 * @param {SketchPlot} plot @param {Shape} shape @returns {string}
 */
export function sketchMarkup(plot, shape) {
  return `<svg class="guide-sketch" viewBox="0 0 ${SKETCH.width} ${SKETCH.height}" width="${SKETCH.width}"`
    + ` height="${SKETCH.height}" aria-hidden="true">${SKETCHES[plot](shape)}${plot === "map" ? "" : AXES}</svg>`;
}

// The first section's heading: what the calm plot is read against, a band unless named here.
/** @type {Readonly<Partial<Record<import('./guide_content.js').Guide['plot'], string>>>} */
const BAND_HEADINGS = Object.freeze({ luck: "The luck line" });

/** @param {string[]} lines @returns {string} */
const list = (lines) => `<ul>${lines.map((text) => `<li>${escapeHTML(text)}</li>`).join("")}</ul>`;

/**
 * The guide to `kind`'s plot naming `param`, its advice turned the way `direction` says, with a
 * slot for the lineup where it has one: its heading and ×, the band section, the shapes, the
 * numbers and the readings where it has them, the notes and the sources.
 * @param {GraphKind} kind @param {string} param @param {GuideDirection} direction @returns {string}
 */
export function guideMarkup(kind, param, direction) {
  // The page opens a guide only on a kind that has one (`hasGuide`).
  const guide = /** @type {import('./guide_content.js').Guide} */ (GUIDES[kind]);
  const fill = (/** @type {string} */ text) => escapeHTML(fillParameter(text, param, direction));
  const calm = guide.shapes[0];
  const shapes = guide.shapes.map((shape) => `<div class="guide-shape">${sketchMarkup(guide.plot, shape)}<div>`
    + `<p class="guide-shape-name">${fill(shape.name)}</p><p class="guide-shape-means">${fill(shape.means)}</p>`
    + `<p class="guide-shape-try">Try: ${fill(shape.tryText)}</p></div></div>`).join("");
  const numbers = guide.numbers ? `<h4>The numbers</h4><p class="guide-numbers-lead">${fill(guide.numbers.lead)}</p>`
    + `<dl class="guide-numbers">${guide.numbers.rows.map(([name, text]) => `<dt>${escapeHTML(name)}</dt><dd>${fill(text)}</dd>`).join("")}</dl>` : "";
  const readings = guide.readings ? `<h4>Readings</h4>${list(guide.readings.map((t) => fillParameter(t, param, direction)))}` : "";
  return `<div class="reading-guide-head"><h3 id="readingGuideTitle" tabindex="-1">Reading guide</h3>`
    + `<span class="reading-guide-for">${escapeHTML(guide.title)}</span>`
    + `<button class="icon-button" type="button" data-guide-close aria-label="Close the reading guide">`
    + `<svg class="toolbar-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="M6 6l12 12M18 6 6 18"></path></svg></button></div>`
    + `<div class="reading-guide-body"><h4>${BAND_HEADINGS[guide.plot] ?? "The band"}</h4>`
    + `<div class="guide-shape">${sketchMarkup(guide.plot, calm)}${list(guide.band.slice(0, 2).map((t) => fillParameter(t, param, direction)))}</div>`
    + list(guide.band.slice(2).map((t) => fillParameter(t, param, direction)))
    + (guide.lineup ? `<div class="guide-lineup" data-lineup-slot></div>` : "")
    + `<h4>Shapes</h4>${shapes}${numbers}${readings}<h4>Notes</h4>${list(guide.also.map((t) => fillParameter(t, param, direction)))}`
    + `<h4>Sources</h4><div class="guide-sources">${guide.sources.map((s) => `<p>${escapeHTML(s)}</p>`).join("")}</div></div>`;
}

/** The lineup's plots: eight drawn from a model that fits, and this one. */
export const LINEUP_PANELS = 9;
/** The check's seed, `CHECK_SEED` in editor/checks.py, which the lineup's seed starts from. */
export const LINEUP_SEED = 42;

/**
 * The lineup's seed for `kind` on the model `token` names: FNV-1a over the check's seed, the
 * kind and the token, so a model's lineup is the same each time it is shown.
 * @param {GraphKind} kind @param {number|string} token @returns {number}
 */
export function lineupSeed(kind, token) {
  let hash = 0x811c9dc5;
  for (const char of `${LINEUP_SEED}:${kind}:${token}`) {
    hash ^= char.charCodeAt(0);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash;
}

/**
 * Uniforms in [0, 1) from a 32-bit seed: Mulberry32.
 * @param {number} seed @returns {() => number}
 */
function uniforms(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * The order statistics of `count` standard normal draws at 0-based `ranks`, by Rényi's
 * representation: the k-th of `count` sorted uniforms is S_k / S_{count+1}, S_k the sum of k
 * standard exponentials (Devroye 1986, chapter V, section 2), so no sort is needed.
 * @param {() => number} draw @param {number} count @param {readonly number[]} ranks
 * @returns {number[]}
 */
function normalOrderStatistics(draw, count, ranks) {
  const wanted = ranks.map((rank, i) => [rank, i]).sort((a, b) => a[0] - b[0]);
  const sums = new Array(ranks.length).fill(0);
  let total = 0;
  let next = 0;
  for (let k = 0; k <= count; k++) {
    total -= Math.log(1 - draw());
    while (next < wanted.length && wanted[next][0] === k) sums[wanted[next++][1]] = total;
  }
  return sums.map((sum) => normQuantile(sum / total));
}

/**
 * Counts in bins of `edges`' widths of `count` uniform draws: a multinomial under a model that
 * fits.
 * @param {() => number} draw @param {number} count @param {readonly number[]} edges @returns {number[]}
 */
function uniformCounts(draw, count, edges) {
  const [lo, hi] = [edges[0], edges[edges.length - 1]];
  const counts = new Array(edges.length - 1).fill(0);
  for (let i = 0; i < count; i++) {
    const u = lo + draw() * (hi - lo);
    let bin = 0;
    while (bin < counts.length - 1 && u >= edges[bin + 1]) bin++;
    counts[bin] += 1;
  }
  return counts;
}

/**
 * The lineup for `kind`'s plot of `body`, from `seed`: this plot's place among the nine, and
 * each panel's values. A Q-Q panel holds the observed residual at each point the plot draws, a
 * null panel the standard normal order statistic at the same rank; a PIT panel holds its bins'
 * counts, a null panel a multinomial over the same bins and rows. The nulls take the model's
 * parameters as exact.
 * @param {GraphKind} kind @param {CheckBody} body @param {number} seed
 * @returns {{real: number, panels: number[][]}}
 */
export function lineupPanels(kind, body, seed) {
  const draw = uniforms(seed);
  const real = Math.floor(draw() * LINEUP_PANELS);
  const stats = /** @type {any} */ (body);
  /** @type {() => number[]} */
  const nullPanel = kind === "check_qq"
    ? () => normalOrderStatistics(draw, stats.n, stats.index)
    : () => uniformCounts(draw, Math.round(stats.counts.reduce((/** @type {number} */ a, /** @type {number} */ b) => a + b, 0)), stats.edges);
  const own = kind === "check_qq" ? [...stats.observed] : [...stats.counts];
  const panels = Array.from({ length: LINEUP_PANELS }, (_, p) => (p === real ? own : nullPanel()));
  return { real, panels };
}

/**
 * The least and greatest of `values`, folded rather than spread, so a long array cannot exceed
 * the engine's argument limit.
 * @param {number[]} values @returns {[number, number]}
 */
const extent = (values) => values.reduce(
  (/** @type {[number, number]} */ [lo, hi], v) => [Math.min(lo, v), Math.max(hi, v)], /** @type {[number, number]} */ ([Infinity, -Infinity]));

/**
 * `range` as a scale's domain: a single value, such as one row's point, widened by half a unit
 * either side, and an empty one read as 0 to 1, so no coordinate divides by a zero width.
 * @param {[number, number]} range @returns {[number, number]}
 */
const widened = ([lo, hi]) => (!(hi >= lo) ? [0, 1] : hi === lo ? [lo - 0.5, hi + 0.5] : [lo, hi]);

// A lineup panel's box and the room inside its edge.
const PANEL = Object.freeze({ width: 104, height: 78, pad: 3 });

/**
 * Each lineup panel's plot, on one scale for all nine so none stands out by its axes.
 * @param {GraphKind} kind @param {CheckBody} body @param {number[][]} panels @returns {string[]}
 */
function panelPlots(kind, body, panels) {
  const stats = /** @type {any} */ (body);
  const [left, right, top, bottom] = [PANEL.pad, PANEL.width - PANEL.pad, PANEL.pad, PANEL.height - PANEL.pad];
  if (kind === "check_qq") {
    const xs = /** @type {number[]} */ (stats.theoretical);
    const values = [...xs, ...panels.flat()].filter(Number.isFinite);
    const [lo, hi] = widened(extent(values));
    const [x0, x1] = widened(extent(xs));
    const sx = linear(x0, x1, left, right);
    const sy = (/** @type {number} */ v) => linear(lo, hi, bottom, top)(clamp(v, lo, hi));
    const upper = xs.map((x, i) => /** @type {[number, number]} */ ([sx(x), stats.band_upper[i] === null ? top : sy(stats.band_upper[i])]));
    const lower = xs.map((x, i) => /** @type {[number, number]} */ ([sx(x), stats.band_lower[i] === null ? bottom : sy(stats.band_lower[i])]));
    const frame = path("band", band(upper, lower))
      + path("reference", line([[sx(Math.max(lo, x0)), sy(Math.max(lo, x0))], [sx(Math.min(hi, x1)), sy(Math.min(hi, x1))]]));
    return panels.map((ys) => frame + path("edited", dots(xs.map((x, i) => [sx(x), sy(ys[i])]), 1)));
  }
  const edges = /** @type {number[]} */ (stats.edges);
  const highest = panels.flat().reduce((most, v) => Math.max(most, v), Number.isFinite(stats.band_upper) ? stats.band_upper : 0) * 1.05 || 1;
  const sx = linear(edges[0], edges[edges.length - 1], left, right);
  const sy = linear(0, highest, bottom, top);
  const frame = Number.isFinite(stats.band_upper) && Number.isFinite(stats.band_lower)
    ? path("band", box(left, sy(stats.band_upper), right, sy(stats.band_lower))) : "";
  return panels.map((counts) => frame
    + path("edited", counts.map((count, i) => box(sx(edges[i]) + 0.5, sy(count), sx(edges[i + 1]) - 0.5, bottom)).join("")));
}

// The lineup's markup as last built, for the body, seed and state it was built from.
/** @type {{body: CheckBody|null, seed: number, kind: GraphKind|null, state: GuideState, markup: string}} */
let LINEUP_BUILT = { body: null, seed: 0, kind: null, state: "closed", markup: "" };

/**
 * The lineup's slot for `state`: the button that shows the plots or hides them, and once shown
 * the nine panels, Reveal, and the line that says the nulls take the parameters as exact; once
 * revealed, this plot is marked and named. Built again only when its body, seed or state change.
 * @param {GraphKind} kind @param {GuideState} state @param {CheckBody|null} body @param {number} seed
 * @returns {string}
 */
export function lineupMarkup(kind, state, body, seed) {
  const built = LINEUP_BUILT;
  if (built.body === body && built.seed === seed && built.kind === kind && built.state === state) return built.markup;
  const shown = state === "lineup" || state === "revealed";
  const toggle = `<button class="guide-lineup-toggle" type="button" data-guide-event="${shown ? "hide" : "show"}"`
    + ` aria-expanded="${shown}"${body === null ? " disabled" : ""}>${shown ? "Hide the plots" : "Show plots from a model that fits"}</button>`;
  let markup = toggle;
  if (shown && body !== null) {
    const { real, panels } = lineupPanels(kind, body, seed);
    const plots = panelPlots(kind, body, panels);
    const revealed = state === "revealed";
    const figures = plots.map((plot, p) => {
      const own = revealed && p === real;
      return `<figure class="guide-lineup-panel${own ? " is-revealed" : ""}"><figcaption>${p + 1}${own ? " · this plot" : ""}</figcaption>`
        + `<svg viewBox="0 0 ${PANEL.width} ${PANEL.height}" width="100%" aria-hidden="true">${plot}</svg></figure>`;
    }).join("");
    markup += `<div class="guide-lineup-grid">${figures}</div><div class="guide-lineup-foot">`
      + (revealed ? `<span class="guide-lineup-answer">Plot ${real + 1} is this one.</span>`
        : `<button class="guide-lineup-reveal" type="button" data-guide-event="reveal">Reveal</button>`)
      + `<span class="guide-sources">Eight plots are drawn from the model, its parameters taken as exact. One is this plot.</span></div>`;
  }
  LINEUP_BUILT = { body, seed, kind, state, markup };
  return markup;
}

/** @typedef {{button: HTMLElement, panel: HTMLElement}} GuideNodes */

/**
 * Own the reading guide: its state, the header's button and the side panel. The button and the
 * Help link open it (`open`), and the button again, its ×, Escape inside it or on the button
 * close it, giving focus back to the button. `sync` is the graph on screen drawn again: the
 * guide follows its body, shows a revealed lineup again unrevealed once another model's answer
 * is drawn, and closes when the view no longer shows the graph it opened on.
 * Nothing else opens it: no hover, selection or landing on a check.
 * @param {GuideNodes} nodes @param {{read: () => GuideModel|null}} options
 * @returns {{open(kind: GraphKind): void, close(): void, sync(): void, state(): ReadingGuide}}
 */
export function bindReadingGuide({ button, panel }, { read }) {
  /** @type {ReadingGuide} */
  let guide = CLOSED_GUIDE;
  // The guide drawn in the panel: its kind, parameter and direction.
  let drawnFor = "";

  /** @param {GuideEvent} event @param {GraphKind|null} [kind] @returns {boolean} whether it moved */
  function move(event, kind) {
    const next = moveGuide(guide, event, kind, read()?.revision ?? null);
    if (next === guide) return false;
    guide = next;
    draw();
    return true;
  }

  function draw() {
    const model = read();
    button.hidden = model === null;
    const open = guide.state !== "closed";
    if (button.getAttribute("aria-pressed") !== String(open)) button.setAttribute("aria-pressed", String(open));
    panel.hidden = !open;
    if (!open || model === null || guide.kind !== model.kind) return;
    const key = `${model.kind}|${model.param}|${model.direction}`;
    if (drawnFor !== key) {
      panel.innerHTML = guideMarkup(model.kind, model.param, model.direction);
      drawnFor = key;
    }
    const slot = panel.querySelector("[data-lineup-slot]");
    if (!slot) return;
    const markup = lineupMarkup(model.kind, guide.state, model.body, lineupSeed(model.kind, model.revision));
    if (slot.innerHTML === markup) return;
    // The lineup's buttons are written again; the one that had focus keeps it.
    const focused = slot.contains(panel.ownerDocument?.activeElement ?? null) ? "[data-guide-event]" : null;
    slot.innerHTML = markup;
    if (focused) /** @type {HTMLElement|null} */ (slot.querySelector(focused))?.focus();
  }

  /** @param {boolean} returnFocus */
  function close(returnFocus) {
    if (move("close") && returnFocus) button.focus();
  }

  button.addEventListener("click", () => {
    if (guide.state !== "closed") {
      close(false);
      return;
    }
    const model = read();
    if (model && move("open", model.kind)) /** @type {HTMLElement|null} */ (panel.querySelector("#readingGuideTitle"))?.focus();
  });
  button.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && guide.state !== "closed") close(false);
  });
  panel.addEventListener("click", (event) => {
    const target = event.target instanceof Element ? event.target : null;
    if (target?.closest("[data-guide-close]")) {
      close(true);
      return;
    }
    const control = target?.closest("[data-guide-event]");
    const name = control instanceof HTMLElement ? control.dataset.guideEvent : undefined;
    if (name === "show" || name === "hide" || name === "reveal") move(name);
  });
  panel.addEventListener("keydown", (event) => {
    if (event.key === "Escape") close(true);
  });

  return {
    open(kind) {
      if (guide.state !== "closed" && guide.kind === kind) return;
      if (guide.state !== "closed") move("close");
      if (move("open", kind)) /** @type {HTMLElement|null} */ (panel.querySelector("#readingGuideTitle"))?.focus();
    },
    close: () => close(false),
    sync() {
      const model = read();
      if (guide.state !== "closed" && (model === null || model.kind !== guide.kind)) move("close");
      else if (guide.state === "revealed" && model?.revision !== guide.revision) move("renew");
      else draw();
    },
    state: () => guide,
  };
}
