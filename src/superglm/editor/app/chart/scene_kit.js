// @ts-check
/**
 * What every check's scene is drawn with: its types, the painting order of its roles, the px of a
 * plot's frame, the clipping of lines, bars and polygons to a plot, the band's direct label, and
 * the axes' ticks. Each scene module (check_plots.js, mean_plots.js) builds on these alone, so the
 * modules stay acyclic.
 */

import { fmt } from "../format.js";
import { niceTicks } from "./fan.js";

/**
 * A residual map's cell takes the step of its z on the diverging scale (`MAP_STEPS`): `map-zero`
 * near zero, `map-n1` to `map-n4` below and `map-p1` to `map-p4` above, the fourth at the band
 * and beyond; with Highlight on, a cell outside its band is outlined in `outside-cell`. Edit against
 * fit's per-cut-off band is `band-inner`, drawn over the band that holds for every cut-off; the edit's
 * open lines (a staircase, a curve) are `line`, which `edited` would fill. A splice's threshold
 * is `threshold`, drawn apart from a `reference` line.
 * @typedef {'band'|'band-inner'|'reference'|'threshold'|'edited'|'line'|'original'|'original-interval'|'outside'|'interval'|'weight'|'grid'
 *   |'map-zero'|'map-n1'|'map-n2'|'map-n3'|'map-n4'|'map-p1'|'map-p2'|'map-p3'|'map-p4'|'outside-cell'} Role
 */
/** @typedef {{role: Role, d: string}} Layer one path per role; points are arcs inside the path */
/**
 * A hover target in px, its readout, and the readout's accessible text when the readout shortens
 * a name.
 * @typedef {{x:number, y:number, text:string, aria?:string}} Mark
 */
/**
 * A tick label, or with `axis` an axis or panel title.
 * @typedef {{x:number, y:number, text:string, anchor:'start'|'middle'|'end', axis?:boolean}} Label
 */
/** @typedef {{left:number, top:number, right:number, bottom:number}} Rect */
/**
 * The part of each axis a scene draws, in the axis's own values: the Q-Q's residuals, the PIT's
 * probability and count over expected, the quantile calibration's quantile index and log10
 * share, and A/E's ratio. `x` is null where the scene does not zoom across: A/E's groups.
 * @typedef {{x:[number, number]|null, y:[number, number]}} Domain
 */
/**
 * One plot of a scene, and the px its domain's ends sit at along each axis, low end first.
 * @typedef {{rect:Rect, x:[number, number]|null, y:[number, number]}} Plot
 */
/**
 * What a zoom reads from a scene: its whole domain, the one drawn, and its plots (one per A/E
 * panel, all at the one domain).
 * @typedef {{base:Domain, domain:Domain, plots:Plot[]}} ZoomFrame
 */
/**
 * A scene. Its marks are sorted by x, for the hover's search; `steps`, where the reading order
 * differs, lists their indices in it, as the keys step through them. With `columns` the hover
 * reads the mark whose column the pointer is over, by x alone, as a bar is read anywhere along
 * its height.
 * @typedef {{width:number, height:number, layers:Layer[], labels:Label[], marks:Mark[],
 *   zoom?:ZoomFrame|null, steps?:number[], columns?:boolean, band?:BandLabel}} Scene
 */
/**
 * The band's direct label on a large view: its text and the box it sits in, in px, the box's
 * top left corner first. A thumbnail has none.
 * @typedef {{x:number, y:number, width:number, height:number, text:string}} BandLabel
 */
/** @typedef {{width:number, height:number, thumb?:boolean}} Box */
/**
 * What a scene draws beside the edit: the fitted model when `compare`, and what lies outside its
 * band in its own role when `highlight`; and at `domain`, when given, the part of each axis drawn.
 * With `label` false, a plot that zooms leaves out its band's label, as a gesture's step does.
 * Edit against fit draws the diagram `mode` names (state/compare_view.js), the mean one without it;
 * Calibration by threshold reads MCB as `reading` says (chart/threshold_plots.js), against its
 * luck line without it.
 * @typedef {{compare:boolean, highlight:boolean, domain?:Domain|null, label?:boolean,
 *   mode?:import('../state/compare_view.js').CompareView|null,
 *   reading?:import('./threshold_plots.js').ThresholdReading|null}} SceneOptions
 */
/** @typedef {Record<Role, string[]>} Parts */

/** The order the layers are painted in: the ground first, the points over everything. */
export const ROLES = /** @type {const} */ ([
  "grid", "weight", "map-zero", "map-n1", "map-n2", "map-n3", "map-n4", "map-p1", "map-p2", "map-p3", "map-p4",
  "band", "band-inner", "reference", "threshold", "original-interval", "original", "interval", "line", "edited", "outside", "outside-cell"
]);

export const THUMB_PAD = 2;
// Room for the tick labels and the axis titles around a large view's plot.
export const MARGIN = { left: 52, right: 16, top: 32, bottom: 46 };

// The share of a value axis left beyond the outermost drawn value.
export const PAD_SHARE = 0.04;

/** @param {number} v a coordinate, written to 0.01 px */
export const n = (v) => String(Math.round(v * 100) / 100);

/** @param {Box} box */
export const radius = (box) => (box.thumb ? 1.3 : 3);

/** @param {number} v @param {number} lo @param {number} hi */
export const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/** @param {number} x @param {number} y @param {number} r a point, as two arcs */
export const dot = (x, y, r) => `M ${n(x)} ${n(y)} m ${-r} 0 a ${r} ${r} 0 1 0 ${2 * r} 0 a ${r} ${r} 0 1 0 ${-2 * r} 0`;

/** @param {number} left @param {number} right @param {number} base @param {number} top */
export const bar = (left, right, base, top) => `M ${n(left)} ${n(base)} V ${n(top)} H ${n(right)} V ${n(base)} Z`;

/** @param {number} left @param {number} right @param {number} y */
export const hline = (left, right, y) => `M ${n(left)} ${n(y)} H ${n(right)}`;

/** @param {number} x @param {number} from @param {number} to */
export const vline = (x, from, to) => `M ${n(x)} ${n(from)} V ${n(to)}`;

/** @param {Array<[number, number]>} points */
export const polyline = (points) => points.map(([x, y], i) => `${i ? "L" : "M"} ${n(x)} ${n(y)}`).join(" ");

/**
 * A polyline cut down to the points a drawing of it at `column` px per pixel column needs: of each
 * run of points in one column, its first, last, highest and lowest, in their order (M4; Jugel,
 * Jerzak, Hackenbroich and Markl, "M4: a visualization-oriented time series data aggregation",
 * Proc. VLDB Endow. 7(10), 2014, Theorem 1). Columns are read from x as `n` writes it, so a point
 * falls in the column it is drawn in.
 * @param {Array<[number, number]>} points @param {number} column @returns {Array<[number, number]>}
 */
export function m4(points, column) {
  if (points.length <= 4) return points;
  /** @type {Array<[number, number]>} */
  const out = [];
  const key = (/** @type {number} */ x) => Math.floor(Math.round(x * 100) / 100 / column);
  for (let start = 0, end = 0; start < points.length; start = end) {
    const k = key(points[start][0]);
    let [lo, hi] = [start, start];
    for (end = start + 1; end < points.length && key(points[end][0]) === k; end++) {
      if (points[end][1] < points[lo][1]) lo = end;
      if (points[end][1] > points[hi][1]) hi = end;
    }
    const last = end - 1;
    const [mid1, mid2] = lo < hi ? [lo, hi] : [hi, lo];
    for (const i of [start, mid1, mid2, last]) if (out[out.length - 1] !== points[i]) out.push(points[i]);
  }
  return out;
}

/**
 * The linear map sending `d0` to `r0` and `d1` to `r1`. Differences are taken at half scale, so a
 * finite domain wider than the largest float still maps each finite value to a finite px.
 * @param {number} d0 @param {number} d1 @param {number} r0 @param {number} r1
 * @returns {(v: number) => number}
 */
export function linear(d0, d1, r0, r1) {
  const k = (r1 - r0) / (d1 / 2 - d0 / 2);
  return (v) => r0 + (v / 2 - d0 / 2) * k;
}

/**
 * The range of the finite `values`, widened by `share` of itself on each side and kept within
 * the finite floats; the width is taken at half scale, so it never overflows.
 * @param {Iterable<number>} values @param {number} [share] @returns {[number, number]}
 */
export function span(values, share = PAD_SHARE) {
  let lo = Infinity;
  let hi = -Infinity;
  for (const v of values) {
    if (!Number.isFinite(v)) continue;
    lo = Math.min(lo, v);
    hi = Math.max(hi, v);
  }
  if (!(hi >= lo)) return [0, 1];
  if (hi === lo) return [lo - 0.5, hi + 0.5];
  const room = (hi / 2 - lo / 2) * (2 * share);
  return [Math.max(lo - room, -Number.MAX_VALUE), Math.min(hi + room, Number.MAX_VALUE)];
}

/** @param {Box} box @returns {Rect} */
export function plotRect(box) {
  const m = box.thumb ? { left: THUMB_PAD, right: THUMB_PAD, top: THUMB_PAD, bottom: THUMB_PAD } : MARGIN;
  return { left: m.left, top: m.top, right: Math.max(m.left + 1, box.width - m.right), bottom: Math.max(m.top + 1, box.height - m.bottom) };
}

/** @returns {Parts} */
export function emptyParts() {
  return /** @type {Parts} */ (/** @type {unknown} */ (Object.fromEntries(ROLES.map((role) => [role, []]))));
}

/**
 * The scene, its marks sorted by x; the sort is stable, so marks at one x keep the order made. A
 * scene makes the edit's marks before the fit's, so where a fitted point lies under an edited one
 * the hover reads the point drawn on top.
 * @param {Box} box @param {Parts} parts @param {Label[]} labels @param {Mark[]} marks
 * @param {ZoomFrame|null} zoom
 * @param {BandLabel|null} [band] the band's label; a thumbnail has none
 * @returns {Scene}
 */
export function finish(box, parts, labels, marks, zoom, band = null) {
  const layers = ROLES.filter((role) => parts[role].length > 0).map((role) => ({ role, d: parts[role].join(" ") }));
  marks.sort((a, b) => a.x - b.x);
  const scene = { width: box.width, height: box.height, layers, labels: box.thumb ? [] : labels, marks, zoom };
  return band ? { ...scene, band } : scene;
}

/** The band's label on a large view. */
export const BAND_TEXT = "95% band";
// The label's box: its height, the room beside its text, a character's width at the label's
// 12 px, its gap from the band's edge, and its inset from the band's end.
export const BAND_BOX = Object.freeze({ height: 18, pad: 6, char: 6.8, gap: 4, inset: 6 });

/** @param {string} text @returns {number} the width of the label box that holds `text` */
export const bandWidth = (text) => Math.round(text.length * BAND_BOX.char + 2 * BAND_BOX.pad);

/**
 * `text`'s label box with its top left corner at (x, y).
 * @param {number} x @param {number} y @param {string} [text] @returns {BandLabel}
 */
export const placedBand = (x, y, text = BAND_TEXT) => ({ x: Math.round(x * 10) / 10, y: Math.round(y * 10) / 10, width: bandWidth(text), height: BAND_BOX.height, text });

/**
 * The index of the first point of `edge` at or right of `x`, by a binary search; the length
 * where none is.
 * @param {Array<[number, number]>} edge sorted by x @param {number} x @returns {number}
 */
export function firstAt(edge, x) {
  let [lo, hi] = [0, edge.length];
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (edge[mid][0] < x) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

/**
 * An edge's y at `x`, by straight lines between its points and level past its ends.
 * @param {Array<[number, number]>} edge sorted by x @param {number} x @returns {number}
 */
export function edgeAt(edge, x) {
  const i = firstAt(edge, x);
  if (i === 0) return edge[0][1];
  if (i === edge.length) return edge[i - 1][1];
  const [[x0, y0], [x1, y1]] = [edge[i - 1], edge[i]];
  return x1 > x0 ? y0 + ((y1 - y0) * (x - x0)) / (x1 - x0) : y1;
}

/**
 * The band's label, beside it at the end of the plot where the visible band is widest: above
 * its upper edge or below its lower one at either end, whichever box covers the fewest marks
 * (ties in that order), and inside the band at its widest end where no box fits in the plot.
 * The edges are in px; the band is read as drawn, cut at the plot's sides, so a band out of
 * view, or too short for the box, has no label.
 * @param {Rect} rect @param {Array<[number, number]>} upper @param {Array<[number, number]>} lower
 * @param {Mark[]} marks @returns {BandLabel|null}
 */
export function bandLabel(rect, upper, lower, marks) {
  // The edge across the plot, sorted by x and cut where it runs past a side; its y is clamped
  // to the plot where read.
  /** @param {Array<[number, number]>} edge @returns {Array<[number, number]>} */
  const across = (edge) => {
    const sorted = edge.every(([x], i) => i === 0 || x >= edge[i - 1][0]) ? edge : [...edge].sort((a, b) => a[0] - b[0]);
    if (sorted.length === 0) return [];
    const [first, last] = [sorted[0][0], sorted[sorted.length - 1][0]];
    /** @type {(x: number) => Array<[number, number]>} */
    const cut = (x) => (first <= x && x <= last ? [[x, edgeAt(sorted, x)]] : []);
    return [...cut(rect.left), ...sorted.filter(([x]) => x > rect.left && x < rect.right), ...cut(rect.right)];
  };
  const [top, foot] = [across(upper), across(lower)];
  if (top.length === 0 || foot.length === 0) return null;
  if (clipPolygon([...top, ...[...foot].reverse()], rect).length === 0) return null;
  const { height, gap, inset } = BAND_BOX;
  const width = bandWidth(BAND_TEXT);
  /** @param {Array<[number, number]>} edge @param {number} x */
  const at = (edge, x) => clamp(edgeAt(edge, x), rect.top, rect.bottom);
  const from = Math.max(top[0][0], foot[0][0]);
  const to = Math.min(top[top.length - 1][0], foot[foot.length - 1][0]);
  if (to - from < width + 2 * inset) return null;
  const spread = (/** @type {number} */ x) => at(foot, x) - at(top, x);
  const starts = spread(to) > spread(from) ? [to - inset - width, from + inset] : [from + inset, to - inset - width];
  /**
   * The edge's highest (`sign` 1) or lowest (-1) y over the box at x, in px.
   * @param {Array<[number, number]>} edge @param {number} x @param {1|-1} sign
   */
  const extreme = (edge, x, sign) => {
    let most = sign * Math.min(sign * at(edge, x), sign * at(edge, x + width));
    for (let i = firstAt(edge, x); i < edge.length && edge[i][0] < x + width; i++) {
      most = sign * Math.min(sign * most, sign * clamp(edge[i][1], rect.top, rect.bottom));
    }
    return most;
  };
  const beside = starts.flatMap((x) => [{ x, y: extreme(top, x, 1) - gap - height }, { x, y: extreme(foot, x, -1) + gap }]);
  const middle = starts[0] + width / 2;
  const inside = { x: starts[0], y: clamp((at(top, middle) + at(foot, middle) - height) / 2, rect.top, rect.bottom - height) };
  /** @param {{x: number, y: number}} box @returns {number} the marks the box covers */
  const covered = (box) => {
    let count = 0;
    for (const mark of marks) {
      if (mark.x >= box.x - gap && mark.x <= box.x + width + gap && mark.y >= box.y - gap && mark.y <= box.y + height + gap) count++;
    }
    return count;
  };
  let best = inside;
  let fewest = Infinity;
  for (const box of beside) {
    if (box.y < rect.top || box.y + height > rect.bottom) continue;
    const count = covered(box);
    if (count < fewest) [best, fewest] = [box, count];
  }
  return placedBand(best.x, best.y);
}

/**
 * Labels for the two models Assess draws: `fitted` is the model the editor was opened with,
 * and `edited` is the model in force, whether changed by hand edits or by a Refit.
 */
export const MODEL_NAMES = Object.freeze({ fitted: "Original", edited: "Current" });

/**
 * A readout's text with the model it reads named, when the fit is drawn beside the edit: under
 * Compare every series a reader can point at says whose values it shows.
 * @param {boolean} compared @param {'fitted'|'edited'} model @param {string} text @returns {string}
 */
export const named = (compared, model, text) => (compared ? `${MODEL_NAMES[model]} · ${text}` : text);

/** @param {Rect} rect @param {number} x @param {number} y whether px (x, y) lies in `rect` */
export const within = (rect, x, y) => x >= rect.left - 1e-6 && x <= rect.right + 1e-6 && y >= rect.top - 1e-6 && y <= rect.bottom + 1e-6;

/**
 * Whether a value is in [lo, hi], to a billionth of its width; the width is taken at half scale,
 * so it is finite for any finite range.
 * @param {number} lo @param {number} hi @returns {(v: number) => boolean}
 */
export const between = (lo, hi) => {
  const room = 2e-9 * (hi / 2 - lo / 2);
  return (v) => v >= lo - room && v <= hi + room;
};

/**
 * The part of the segment from `a` to `b` inside `rect`, or null (Liang and Barsky, "A new
 * concept and method for line clipping", ACM Trans. Graph. 3(1), 1984).
 * @param {[number, number]} a @param {[number, number]} b @param {Rect} rect
 * @returns {[[number, number], [number, number]]|null}
 */
export function clipSegment(a, b, rect) {
  const [dx, dy] = [b[0] - a[0], b[1] - a[1]];
  let [t0, t1] = [0, 1];
  for (const [p, q] of [[-dx, a[0] - rect.left], [dx, rect.right - a[0]], [-dy, a[1] - rect.top], [dy, rect.bottom - a[1]]]) {
    if (p === 0) {
      if (q < 0) return null;
      continue;
    }
    const r = q / p;
    if (p < 0) t0 = Math.max(t0, r);
    else t1 = Math.min(t1, r);
    if (t0 > t1) return null;
  }
  return [[a[0] + t0 * dx, a[1] + t0 * dy], [a[0] + t1 * dx, a[1] + t1 * dy]];
}

/**
 * The parts of a polyline inside `rect`, as one path; empty when none is.
 * @param {Array<[number, number]>} points @param {Rect} rect @returns {string}
 */
export function clipPolyline(points, rect) {
  /** @type {string[]} */
  const out = [];
  /** @type {[number, number]|null} */
  let end = null;
  for (let i = 1; i < points.length; i++) {
    const piece = clipSegment(points[i - 1], points[i], rect);
    if (!piece) continue;
    const [from, to] = piece;
    if (!end || end[0] !== from[0] || end[1] !== from[1]) out.push(`M ${n(from[0])} ${n(from[1])}`);
    out.push(`L ${n(to[0])} ${n(to[1])}`);
    end = to;
  }
  return out.join(" ");
}

/**
 * A polyline as a path, with each level piece written as `H` and each upright one as `V`; with
 * `rect`, only its parts inside it, and empty when none is.
 * @param {Array<[number, number]>} points @param {Rect|null} [rect] @returns {string}
 */
export function levels(points, rect = null) {
  /** @type {string[]} */
  const out = [];
  // Each point as written, once, when first drawn: a piece that is not cut starts and ends at
  // points.
  /** @type {string[][]} */
  const known = [];
  /** @param {[number, number]} p @param {number} i the point `p` may be */
  const written = (p, i) => {
    if (p[0] !== points[i][0] || p[1] !== points[i][1]) return [n(p[0]), n(p[1])];
    return (known[i] ??= [n(p[0]), n(p[1])]);
  };
  // The pen's place as written; a piece that starts elsewhere moves the pen first.
  let [px, py] = ["", ""];
  for (let i = 1; i < points.length; i++) {
    const piece = rect ? clipSegment(points[i - 1], points[i], rect) : [points[i - 1], points[i]];
    if (!piece) continue;
    const [fx, fy] = written(piece[0], i - 1);
    const [tx, ty] = written(piece[1], i);
    if (fx !== px || fy !== py) out.push(`M ${fx} ${fy}`);
    out.push(fy === ty ? `H ${tx}` : fx === tx ? `V ${ty}` : `L ${tx} ${ty}`);
    [px, py] = [tx, ty];
  }
  return out.join(" ");
}

/**
 * A bar cut to `rect`, or null when none of it is in it; a bar with no height at the foot stays.
 * @param {number} left @param {number} right @param {number} base @param {number} top @param {Rect} rect
 * @returns {{left:number, right:number, base:number, top:number}|null}
 */
export function clipBar(left, right, base, top, rect) {
  const cut = { left: Math.max(left, rect.left), right: Math.min(right, rect.right), base: Math.min(base, rect.bottom), top: Math.max(top, rect.top) };
  return cut.right < cut.left || cut.top > cut.base ? null : cut;
}

/**
 * Tick texts for `values`: as `fmt` writes them, unless that writes two alike, when each keeps
 * the decimals the step between them needs.
 * @param {number[]} values @param {(v: number) => string} [write] @returns {string[]}
 */
export function tickTexts(values, write = fmt) {
  const texts = values.map(write);
  if (new Set(texts).size === texts.length || values.length < 2) return texts;
  const step = Math.min(...values.slice(1).map((v, i) => Math.abs(v - values[i])));
  const digits = Math.min(12, Math.max(0, Math.ceil(-Math.log10(step) + 1e-9)));
  return values.map((v) => v.toFixed(digits));
}

/**
 * A one-plot scene's zoom frame; `y` is the px its domain's y ends sit at, the plot's foot and
 * top unless a row at the foot is kept out of the domain.
 * @param {Rect} rect @param {Domain} base @param {Domain} domain @param {[number, number]} [y]
 * @returns {ZoomFrame}
 */
export const zoomFrame = (rect, base, domain, y = [rect.bottom, rect.top]) => ({
  base, domain, plots: [{ rect, x: [rect.left, rect.right], y }]
});

/**
 * A large view's grid lines, tick labels and axis titles around `rect`.
 * @param {Parts} parts @param {Label[]} labels @param {Rect} rect
 * @param {Array<[number, string]>} xs each x tick's px and text
 * @param {Array<[number, string]>} ys each y tick's px and text
 * @param {{x:string, y:string, xGrid:boolean}} titles
 */
export function frame(parts, labels, rect, xs, ys, titles) {
  for (const [y, text] of ys) {
    parts.grid.push(hline(rect.left, rect.right, y));
    labels.push({ x: rect.left - 6, y: y + 4, text, anchor: "end" });
  }
  for (const [x, text] of xs) {
    if (titles.xGrid) parts.grid.push(vline(x, rect.top, rect.bottom));
    labels.push({ x, y: rect.bottom + 16, text, anchor: "middle" });
  }
  labels.push({ x: (rect.left + rect.right) / 2, y: rect.bottom + 36, text: titles.x, anchor: "middle", axis: true });
  labels.push({ x: 8, y: rect.top - 14, text: titles.y, anchor: "start", axis: true });
}

/**
 * `count` of `items`, evenly spaced and keeping both ends; all of them when there are no more.
 * @param {number[]} items @param {number} count @returns {number[]}
 */
export function spaced(items, count) {
  if (count >= items.length) return items;
  if (count <= 0) return [];
  if (count === 1) return [items[0]];
  return Array.from({ length: count }, (_, j) => items[Math.round((j * (items.length - 1)) / (count - 1))]);
}

/**
 * The part of one side's half-plane, `inside(p) >= 0`, a closed polygon covers.
 * @param {Array<[number, number]>} points @param {(p: [number, number]) => number} inside
 * @returns {Array<[number, number]>}
 */
export function clipSide(points, inside) {
  /** @type {Array<[number, number]>} */
  const kept = [];
  for (const [j, b] of points.entries()) {
    const a = points[(j + points.length - 1) % points.length];
    const [fa, fb] = [inside(a), inside(b)];
    if ((fa >= 0) !== (fb >= 0)) {
      const t = fa / (fa - fb);
      kept.push([a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]);
    }
    if (fb >= 0) kept.push(b);
  }
  return kept;
}

/**
 * A closed polygon clipped to `rect`, one side at a time (Sutherland and Hodgman, "Reentrant
 * polygon clipping", Comm. ACM 17(1), 1974): exact for any polygon against a convex window.
 * @param {Array<[number, number]>} points @param {Rect} rect @returns {Array<[number, number]>}
 */
export function clipPolygon(points, rect) {
  /** @type {Array<(p: [number, number]) => number>} */
  const sides = [(p) => p[0] - rect.left, (p) => rect.right - p[0], (p) => p[1] - rect.top, (p) => rect.bottom - p[1]];
  return sides.reduce(clipSide, points);
}

/**
 * The ticks of a log10 share axis from `lo` to `hi`: its decades when it spans two, else round
 * shares inside it.
 * @param {number} lo @param {number} hi @returns {number[]} log10 shares
 */
export function logTicks(lo, hi) {
  /** @type {number[]} */
  const decades = [];
  for (let j = Math.ceil(lo); j <= Math.floor(hi); j++) decades.push(j);
  if (decades.length >= 2) return decades;
  return niceTicks(10 ** lo, 10 ** hi, 4).filter((v) => v > 0).map(Math.log10).filter(between(lo, hi));
}
