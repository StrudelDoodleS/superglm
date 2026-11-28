// @ts-check
/**
 * The four checks' plots as scenes: pure functions from one check payload to the paths, labels
 * and hover targets of an SVG. Each role is one path, so the stylesheet alone colours a scene
 * (`check-{role}`), and a card's thumbnail and the large view are drawn by the same code. What
 * lies outside its band takes the `outside` role only while Highlight outside the band is on;
 * off, it is drawn as the rest of the edit is, and the band shows where it lies. A large view
 * draws at a domain, the part of each axis on screen: zooming draws the scene again at a narrower
 * one, so its axes, ticks and band are drawn at the new range, and what lies outside it is
 * neither drawn nor read out.
 */

import { escapeHTML, fmt, fmtCount, fmtPercent } from "../format.js";
import { fitDomain } from "./check_zoom.js";
import { niceTicks } from "./fan.js";

/** @typedef {import('../api/contracts.js').CheckReport} CheckReport */
/** @typedef {import('../api/contracts.js').CheckPayload} CheckPayload */
/** @typedef {import('../api/contracts.js').CheckBody} CheckBody */
/**
 * @typedef {'band'|'reference'|'edited'|'original'|'original-interval'|'outside'|'interval'|'weight'|'grid'} Role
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
 * A scene, and whether it draws the fitted model beside the edit: `fitted` says the fit is
 * compared and has something to draw on the whole plot, whatever part of it a zoom shows. Its
 * marks are sorted by x, for the hover's search; `steps`, where the reading order differs, lists
 * their indices in it, as the keys step through them. With `columns` the hover reads the mark
 * whose column the pointer is over, by x alone, as a bar is read anywhere along its height.
 * @typedef {{width:number, height:number, layers:Layer[], labels:Label[], marks:Mark[],
 *   zoom?:ZoomFrame|null, fitted?:boolean, steps?:number[], columns?:boolean}} Scene
 */
/** @typedef {{width:number, height:number, thumb?:boolean}} Box */
/**
 * What a scene draws beside the edit: the fitted model when `compare`, and what lies outside its
 * band in its own role when `highlight`; and at `domain`, when given, the part of each axis drawn.
 * @typedef {{compare:boolean, highlight:boolean, domain?:Domain|null}} SceneOptions
 */
/** @typedef {Record<Role, string[]>} Parts */

/**
 * A band's edges as sent: JSON has no infinity, so an edge the band leaves open is null (see
 * `openBelow` and `openAbove`).
 * @typedef {{theoretical:number[], observed:number[], band_lower:Array<number|null>,
 *   band_upper:Array<number|null>, index:number[], n:number}} QQStats
 */
/**
 * @typedef {{counts:number[], edges:number[], expected:number, band_lower:number|null,
 *   band_upper:number|null}} PITStats
 */
/**
 * @typedef {{covariate:string, by:string, levels:string[]|null, ratio:number[], lower:number[],
 *   upper:number[], n:number[], weight:number[]}} AETable
 */
/** @typedef {{tables:AETable[]}} AEStats */
/**
 * @typedef {{quantiles:{p:number[], expected:number[], realised_exceedance:number[], n:number[]},
 *   band_lower:Array<number|null>, band_upper:Array<number|null>}} CalibrationStats
 */

/**
 * A band's lower edge, -Infinity where the band is open below: JSON has no infinity, so an
 * infinite edge arrives as null.
 * @param {number|null} v @returns {number}
 */
const openBelow = (v) => v ?? -Infinity;
/** A band's upper edge, +Infinity where the band is open above. @param {number|null} v @returns {number} */
const openAbove = (v) => v ?? Infinity;
/**
 * A band edge's readout: its value as `write` gives it, or the infinity of an open edge.
 * @param {number} v @param {(v: number) => string} [write] @returns {string}
 */
const edgeText = (v, write = fmt) => (Number.isFinite(v) ? write(v) : v < 0 ? "−∞" : "∞");

/** The order the layers are painted in: the ground first, the points over everything. */
const ROLES = /** @type {const} */ (
  ["grid", "weight", "band", "reference", "original-interval", "original", "interval", "edited", "outside"]
);

const THUMB_PAD = 2;
// Room for the tick labels and the axis titles around a large view's plot.
const MARGIN = { left: 52, right: 16, top: 32, bottom: 46 };
// A/E's panels: the gap between them, and the room for each one's title and tick labels.
const PANEL_GAP = { col: 24, row: 12 };
const PANEL_MARGIN = { left: 44, top: 20, bottom: 24 };
// The least height of an A/E panel's plot, and the room below the last row of panels.
const PANEL_PLOT_MIN = 120;
const AE_FOOT = 8;
// A Q-Q thumbnail's points, shared between the models when compared, a third of each model's
// share kept for the points outside its band.
const THUMB_QQ_POINTS = 60;
const THUMB_QQ_OUTSIDE_SHARE = 1 / 3;
// The share of a value axis left beyond the outermost drawn value; a Q-Q's beyond its points.
const PAD_SHARE = 0.04;
const QQ_PAD_SHARE = 0.05;
// The share of its bin a PIT bar fills, and of its group's slot a weight bar fills.
const BAR_SHARE = 0.84;
const WEIGHT_SHARE = 0.6;
// The part of a plot's height the tallest weight bar reaches.
const WEIGHT_HEIGHT = 1 / 5;
// How far the fitted model's point sits left of the edited one's in a group's slot, at most.
const COMPARE_SHIFT = 4;
// The px kept between quantile calibration's zero row and its least positive share.
const ZERO_ROW = { thumb: 8, view: 24 };

/** @param {number} v a coordinate, written to 0.01 px */
const n = (v) => String(Math.round(v * 100) / 100);

/** @param {Box} box */
const radius = (box) => (box.thumb ? 1.3 : 3);

/** @param {number} x @param {number} y @param {number} r a point, as two arcs */
const dot = (x, y, r) => `M ${n(x)} ${n(y)} m ${-r} 0 a ${r} ${r} 0 1 0 ${2 * r} 0 a ${r} ${r} 0 1 0 ${-2 * r} 0`;

/** @param {number} left @param {number} right @param {number} base @param {number} top */
const bar = (left, right, base, top) => `M ${n(left)} ${n(base)} V ${n(top)} H ${n(right)} V ${n(base)} Z`;

/** @param {number} left @param {number} right @param {number} y */
const hline = (left, right, y) => `M ${n(left)} ${n(y)} H ${n(right)}`;

/** @param {number} x @param {number} from @param {number} to */
const vline = (x, from, to) => `M ${n(x)} ${n(from)} V ${n(to)}`;

/** @param {Array<[number, number]>} points */
const polyline = (points) => points.map(([x, y], i) => `${i ? "L" : "M"} ${n(x)} ${n(y)}`).join(" ");

/**
 * The linear map sending `d0` to `r0` and `d1` to `r1`. Differences are taken at half scale, so a
 * finite domain wider than the largest float still maps each finite value to a finite px.
 * @param {number} d0 @param {number} d1 @param {number} r0 @param {number} r1
 * @returns {(v: number) => number}
 */
function linear(d0, d1, r0, r1) {
  const k = (r1 - r0) / (d1 / 2 - d0 / 2);
  return (v) => r0 + (v / 2 - d0 / 2) * k;
}

/**
 * The range of the finite `values`, widened by `share` of itself on each side and kept within
 * the finite floats; the width is taken at half scale, so it never overflows.
 * @param {Iterable<number>} values @param {number} [share] @returns {[number, number]}
 */
function span(values, share = PAD_SHARE) {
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
function plotRect(box) {
  const m = box.thumb ? { left: THUMB_PAD, right: THUMB_PAD, top: THUMB_PAD, bottom: THUMB_PAD } : MARGIN;
  return { left: m.left, top: m.top, right: Math.max(m.left + 1, box.width - m.right), bottom: Math.max(m.top + 1, box.height - m.bottom) };
}

/** @returns {Parts} */
function emptyParts() {
  return {
    grid: [], weight: [], band: [], reference: [], "original-interval": [], original: [], interval: [], edited: [], outside: []
  };
}

/**
 * The scene, its marks sorted by x; the sort is stable, so marks at one x keep the order made. A
 * scene makes the edit's marks before the fit's, so where a fitted point lies under an edited one
 * the hover reads the point drawn on top.
 * @param {Box} box @param {Parts} parts @param {Label[]} labels @param {Mark[]} marks
 * @param {ZoomFrame|null} zoom @param {boolean} fitted whether the fit has a series to draw
 * @returns {Scene}
 */
function finish(box, parts, labels, marks, zoom, fitted) {
  const layers = ROLES.filter((role) => parts[role].length > 0).map((role) => ({ role, d: parts[role].join(" ") }));
  marks.sort((a, b) => a.x - b.x);
  return { width: box.width, height: box.height, layers, labels: box.thumb ? [] : labels, marks, zoom, fitted };
}

/**
 * A readout's text with the model it reads named, when the fit is drawn beside the edit: under
 * Compare every series a reader can point at says whose values it shows.
 * @param {boolean} compared @param {'fitted'|'edited'} model @param {string} text @returns {string}
 */
const named = (compared, model, text) => (compared ? `${model === "fitted" ? "As fitted" : "As edited"} · ${text}` : text);

/** @param {Rect} rect @param {number} x @param {number} y whether px (x, y) lies in `rect` */
const within = (rect, x, y) => x >= rect.left - 1e-6 && x <= rect.right + 1e-6 && y >= rect.top - 1e-6 && y <= rect.bottom + 1e-6;

/**
 * Whether a value is in [lo, hi], to a billionth of its width; the width is taken at half scale,
 * so it is finite for any finite range.
 * @param {number} lo @param {number} hi @returns {(v: number) => boolean}
 */
const between = (lo, hi) => {
  const room = 2e-9 * (hi / 2 - lo / 2);
  return (v) => v >= lo - room && v <= hi + room;
};

/**
 * The part of the segment from `a` to `b` inside `rect`, or null (Liang and Barsky, "A new
 * concept and method for line clipping", ACM Trans. Graph. 3(1), 1984).
 * @param {[number, number]} a @param {[number, number]} b @param {Rect} rect
 * @returns {[[number, number], [number, number]]|null}
 */
function clipSegment(a, b, rect) {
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
function clipPolyline(points, rect) {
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
 * A bar cut to `rect`, or null when none of it is in it; a bar with no height at the foot stays.
 * @param {number} left @param {number} right @param {number} base @param {number} top @param {Rect} rect
 * @returns {{left:number, right:number, base:number, top:number}|null}
 */
function clipBar(left, right, base, top, rect) {
  const cut = { left: Math.max(left, rect.left), right: Math.min(right, rect.right), base: Math.min(base, rect.bottom), top: Math.max(top, rect.top) };
  return cut.right < cut.left || cut.top > cut.base ? null : cut;
}

/**
 * Tick texts for `values`: as `fmt` writes them, unless that writes two alike, when each keeps
 * the decimals the step between them needs.
 * @param {number[]} values @param {(v: number) => string} [write] @returns {string[]}
 */
function tickTexts(values, write = fmt) {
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
const zoomFrame = (rect, base, domain, y = [rect.bottom, rect.top]) => ({
  base, domain, plots: [{ rect, x: [rect.left, rect.right], y }]
});

/**
 * A large view's grid lines, tick labels and axis titles around `rect`.
 * @param {Parts} parts @param {Label[]} labels @param {Rect} rect
 * @param {Array<[number, string]>} xs each x tick's px and text
 * @param {Array<[number, string]>} ys each y tick's px and text
 * @param {{x:string, y:string, xGrid:boolean}} titles
 */
function frame(parts, labels, rect, xs, ys, titles) {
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
function spaced(items, count) {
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
function clipSide(points, inside) {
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
function clipPolygon(points, rect) {
  /** @type {Array<(p: [number, number]) => number>} */
  const sides = [(p) => p[0] - rect.left, (p) => rect.right - p[0], (p) => p[1] - rect.top, (p) => rect.bottom - p[1]];
  return sides.reduce(clipSide, points);
}

/** @param {QQStats} s @param {number} i */
const qqOutside = (s, i) => s.observed[i] < openBelow(s.band_lower[i]) || s.observed[i] > openAbove(s.band_upper[i]);

/**
 * The positions of a Q-Q body's points a scene draws: all of them, or for a thumbnail up to a
 * third of `budget` outside the band and evenly spaced others up to `budget` in all.
 * @param {QQStats} s @param {Box} box @param {number} budget @returns {number[]}
 */
function qqShown(s, box, budget) {
  const all = s.index.map((_, i) => i);
  if (!box.thumb) return all;
  const outside = spaced(all.filter((i) => qqOutside(s, i)), Math.round(budget * THUMB_QQ_OUTSIDE_SHARE));
  const inside = spaced(all.filter((i) => !qqOutside(s, i)), budget - outside.length);
  return [...outside, ...inside].sort((a, b) => a - b);
}

/**
 * What a scene function reads from its options: whether to colour what left the band, and the
 * domain asked for, which it fits inside its whole one.
 * @typedef {{highlight:boolean, domain:Domain|null}} Draw
 */

/**
 * @param {CheckBody} editedBody @param {CheckBody|null} originalBody @param {Box} box
 * @param {Draw} draw @returns {Scene}
 */
function qqScene(editedBody, originalBody, box, { highlight, domain: asked }) {
  const edited = /** @type {QQStats} */ (/** @type {unknown} */ (editedBody));
  const original = originalBody && /** @type {QQStats} */ (/** @type {unknown} */ (originalBody));
  const budget = original ? THUMB_QQ_POINTS / 2 : THUMB_QQ_POINTS;
  const shown = qqShown(edited, box, budget);
  const shownOriginal = original ? qqShown(original, box, budget) : [];
  /** @type {number[]} */
  const values = [];
  for (const i of shown) values.push(edited.theoretical[i], edited.observed[i]);
  if (original) for (const i of shownOriginal) values.push(original.theoretical[i], original.observed[i]);
  // One range for both axes, so y = x is the plot's diagonal; the points fill it, and the
  // band's flared ends are clipped to it. A zoom may give the two axes different ranges, and
  // y = x is then drawn at the angle they give it.
  const [lo, hi] = span(values, QQ_PAD_SHARE);
  const rect = plotRect(box);
  /** @type {Domain} */
  const base = { x: [lo, hi], y: [lo, hi] };
  const domain = fitDomain(asked, base);
  const [x0, x1] = /** @type {[number, number]} */ (domain.x);
  const sx = linear(x0, x1, rect.left, rect.right);
  const sy = linear(domain.y[0], domain.y[1], rect.bottom, rect.top);
  const r = radius(box);
  const parts = emptyParts();
  /** @type {Mark[]} */
  const marks = [];
  // An open edge is drawn at the plot's boundary, so the band reaches the edge of the view.
  const edgeY = (/** @type {number} */ v) => (v === Infinity ? rect.top : v === -Infinity ? rect.bottom : sy(v));
  /** @type {(bound: Array<number|null>, open: (v: number|null) => number) => (i: number) => [number, number]} */
  const along = (bound, open) => (i) => [sx(edited.theoretical[i]), edgeY(open(bound[i]))];
  const band = clipPolygon([
    ...shown.map(along(edited.band_upper, openAbove)),
    ...[...shown].reverse().map(along(edited.band_lower, openBelow))
  ], rect);
  if (band.length > 0) parts.band.push(`${polyline(band)} Z`);
  const diagonal = clipPolyline([[sx(lo), sy(lo)], [sx(hi), sy(hi)]], rect);
  if (diagonal) parts.reference.push(diagonal);
  /** @param {QQStats} s @param {number} i @param {'fitted'|'edited'} model */
  const readout = (s, i, model) => named(original !== null, model,
    `Rank ${fmtCount(s.index[i] + 1)} of ${fmtCount(s.n)} · expected ${fmt(s.theoretical[i])}`
      + ` · observed ${fmt(s.observed[i])} · band ${edgeText(openBelow(s.band_lower[i]))}`
      + ` to ${edgeText(openAbove(s.band_upper[i]))}`);
  for (const i of shown) {
    const x = sx(edited.theoretical[i]);
    const y = sy(edited.observed[i]);
    if (!within(rect, x, y)) continue;
    parts[highlight && qqOutside(edited, i) ? "outside" : "edited"].push(dot(x, y, r));
    marks.push({ x, y, text: readout(edited, i, "edited") });
  }
  if (original) {
    for (const i of shownOriginal) {
      const [x, y] = [sx(original.theoretical[i]), sy(original.observed[i])];
      if (!within(rect, x, y)) continue;
      parts.original.push(dot(x, y, r));
      marks.push({ x, y, text: readout(original, i, "fitted") });
    }
  }
  /** @type {Label[]} */
  const labels = [];
  if (!box.thumb) {
    const xs = niceTicks(x0, x1, 6);
    const ys = niceTicks(domain.y[0], domain.y[1], 6);
    const [xText, yText] = [tickTexts(xs), tickTexts(ys)];
    frame(parts, labels, rect, xs.map((v, i) => [sx(v), xText[i]]), ys.map((v, i) => [sy(v), yText[i]]),
      { x: "Expected residual", y: "Observed residual", xGrid: true });
  }
  return finish(box, parts, labels, marks, zoomFrame(rect, base, domain), shownOriginal.length > 0);
}

/**
 * @param {CheckBody} editedBody @param {CheckBody|null} originalBody @param {Box} box
 * @param {Draw} draw @returns {Scene}
 */
function pitScene(editedBody, originalBody, box, { highlight, domain: asked }) {
  const edited = /** @type {PITStats} */ (/** @type {unknown} */ (editedBody));
  const original = originalBody && /** @type {PITStats} */ (/** @type {unknown} */ (originalBody));
  const share = (/** @type {PITStats} */ s, /** @type {number} */ i) => s.counts[i] / s.expected;
  const [bandLower, bandUpper] = [openBelow(edited.band_lower), openAbove(edited.band_upper)];
  const lower = bandLower / edited.expected;
  const upper = bandUpper / edited.expected;
  const heights = [...edited.counts.keys()].map((i) => share(edited, i));
  if (original) heights.push(...original.counts.map((_, i) => share(original, i)));
  const [, top] = span([0, 1, upper, ...heights]);
  const rect = plotRect(box);
  const { edges } = edited;
  /** @type {Domain} */
  const base = { x: [edges[0], edges[edges.length - 1]], y: [0, top] };
  const domain = fitDomain(asked, base);
  const [x0, x1] = /** @type {[number, number]} */ (domain.x);
  const sx = linear(x0, x1, rect.left, rect.right);
  const sy = linear(domain.y[0], domain.y[1], rect.bottom, rect.top);
  const parts = emptyParts();
  /** @type {Mark[]} */
  const marks = [];
  const [bandTop, bandFoot] = [Math.max(rect.top, sy(upper)), Math.min(rect.bottom, sy(lower))];
  if (bandTop <= bandFoot) parts.band.push(`M ${n(rect.left)} ${n(bandTop)} H ${n(rect.right)} V ${n(bandFoot)} H ${n(rect.left)} Z`);
  if (between(...domain.y)(1)) parts.reference.push(hline(rect.left, rect.right, sy(1)));
  /** @param {Role} role @param {number} left @param {number} right @param {number} height */
  const draw = (role, left, right, height) => {
    const cut = clipBar(left, right, sy(0), sy(height), rect);
    if (cut) parts[role].push(bar(cut.left, cut.right, cut.base, cut.top));
    return cut;
  };
  /**
   * A bar is read out at the middle of the part of its slot in view, at its top or the plot's:
   * its bin, or under Compare its half of it.
   * @param {ReturnType<typeof clipBar>} cut @param {number} from @param {number} to
   * @param {PITStats} s @param {number} i @param {'fitted'|'edited'} model
   */
  const readout = (cut, from, to, s, i, model) => {
    const [inLeft, inRight] = [Math.max(from, rect.left), Math.min(to, rect.right)];
    if (!cut || inRight < inLeft) return;
    const [lo, hi] = [openBelow(s.band_lower), openAbove(s.band_upper)];
    marks.push({
      x: (inLeft + inRight) / 2,
      y: cut.top,
      text: named(original !== null, model, `${fmt(s.edges[i])} to ${fmt(s.edges[i + 1])} · ${fmtCount(s.counts[i])} values`
        + ` · band ${edgeText(lo, fmtCount)} to ${edgeText(hi, fmtCount)}`)
    });
  };
  for (const [i, count] of edited.counts.entries()) {
    const left = sx(edges[i]);
    const right = sx(edges[i + 1]);
    const gap = ((right - left) * (1 - BAR_SHARE)) / 2;
    let [start, from] = [left + gap, left];
    // The fitted model's bar takes the left half of its bin's.
    if (original) {
      const middle = (left + right) / 2;
      readout(draw("original", start, middle, share(original, i)), left, middle, original, i, "fitted");
      [start, from] = [middle, middle];
    }
    const outside = count < bandLower || count > bandUpper;
    readout(draw(highlight && outside ? "outside" : "edited", start, right - gap, share(edited, i)), from, right, edited, i, "edited");
  }
  /** @type {Label[]} */
  const labels = [];
  if (!box.thumb) {
    const xs = niceTicks(x0, x1, 4);
    const ys = niceTicks(domain.y[0], domain.y[1], 4);
    const [xText, yText] = [tickTexts(xs), tickTexts(ys)];
    frame(parts, labels, rect, xs.map((v, i) => [sx(v), xText[i]]), ys.map((v, i) => [sy(v), yText[i]]),
      { x: "Cumulative probability", y: "Count over expected", xGrid: false });
  }
  return { ...finish(box, parts, labels, marks, zoomFrame(rect, base, domain), original !== null && original.counts.length > 0), columns: true };
}

/** @param {AETable} table @param {number} i */
const aeGroup = (table, i) => (table.levels ? String(table.levels[i]) : `band ${i + 1}`);

// A readout names a group by at most this many characters (code points, so none is split), the
// last of them an ellipsis, so it is a few lines at most and fits the smallest frame; the panel's
// label keeps the whole name.
const READOUT_NAME = 40;

/** @param {string} name @returns {string} */
const readoutName = (name) => {
  const chars = Array.from(name);
  return chars.length > READOUT_NAME ? `${chars.slice(0, READOUT_NAME - 1).join("")}…` : name;
};

/** @param {AETable} table @param {number} i */
const aeDrawn = (table, i) => [table.ratio[i], table.lower[i], table.upper[i]].every(Number.isFinite);

/**
 * One A/E panel: the reference at 1, the weight bars along its foot, and each group's ratio
 * with its interval; the fitted model's beside it when compared. A ratio outside `domain` is not
 * drawn, and an interval is cut to the panel. Its marks are added left to right.
 * @param {Parts} parts @param {Label[]} labels @param {Mark[]} marks @param {Rect} rect
 * @param {[number, number]} domain @param {AETable} table @param {AETable|null} original @param {Box} box
 * @param {boolean} highlight
 */
function aePanel(parts, labels, marks, rect, domain, table, original, box, highlight) {
  const sy = linear(domain[0], domain[1], rect.bottom, rect.top);
  const inDomain = between(...domain);
  /** @param {number} x @param {number} lower @param {number} upper @returns {string|null} an interval cut to the panel */
  const interval = (x, lower, upper) => {
    const [foot, head] = [sy(lower), sy(upper)];
    return foot < rect.top || head > rect.bottom ? null : vline(x, Math.min(foot, rect.bottom), Math.max(head, rect.top));
  };
  const k = table.ratio.length;
  const slot = (rect.right - rect.left) / k;
  // Each model bins its own predicted Mean, so each series sits at its own groups' ordinals.
  const at = (/** @type {AETable} */ t, /** @type {number} */ i) => rect.left + ((i + 0.5) * (rect.right - rect.left)) / t.ratio.length;
  const shift = (/** @type {AETable} */ t) => (original ? Math.min(COMPARE_SHIFT, ((rect.right - rect.left) / t.ratio.length) * 0.15) : 0);
  // A table can hold more groups than a call takes arguments, so its maxima are folded.
  const heaviest = table.weight.reduce((most, w) => (Number.isFinite(w) && w > most ? w : most), 0);
  const r = radius(box);
  /** @type {Mark[]} */
  const own = [];
  /** @param {AETable} t @param {number} i @param {number} x @param {'fitted'|'edited'} model */
  const readout = (t, i, x, model) => {
    const group = aeGroup(t, i);
    const values = ` · ${fmt(t.ratio[i])} · interval ${fmt(t.lower[i])} to ${fmt(t.upper[i])}`
      + ` · ${fmtCount(t.n[i])} rows`;
    const shown = readoutName(group);
    const mark = { x, y: sy(t.ratio[i]), text: named(original !== null, model, `${t.covariate} ${shown}${values}`) };
    own.push(shown === group ? mark : { ...mark, aria: named(original !== null, model, `${t.covariate} ${group}${values}`) });
  };
  if (inDomain(1)) parts.reference.push(hline(rect.left, rect.right, sy(1)));
  if (original) {
    for (const i of original.ratio.keys()) {
      if (!aeDrawn(original, i)) continue;
      const x = at(original, i) - shift(original);
      const line = interval(x, original.lower[i], original.upper[i]);
      if (line) parts["original-interval"].push(line);
      if (!inDomain(original.ratio[i])) continue;
      parts.original.push(dot(x, sy(original.ratio[i]), r));
      readout(original, i, x, "fitted");
    }
  }
  for (let i = 0; i < k; i++) {
    const centre = at(table, i);
    if (heaviest > 0 && table.weight[i] > 0) {
      const h = (rect.bottom - rect.top) * WEIGHT_HEIGHT * (table.weight[i] / heaviest);
      parts.weight.push(bar(centre - (slot * WEIGHT_SHARE) / 2, centre + (slot * WEIGHT_SHARE) / 2, rect.bottom, rect.bottom - h));
    }
    if (!aeDrawn(table, i)) continue;
    const x = centre + shift(table);
    const y = sy(table.ratio[i]);
    const outside = table.lower[i] > 1 || table.upper[i] < 1;
    const line = interval(x, table.lower[i], table.upper[i]);
    if (line) parts.interval.push(line);
    if (!inDomain(table.ratio[i])) continue;
    parts[highlight && outside ? "outside" : "edited"].push(dot(x, y, r));
    readout(table, i, x, "edited");
  }
  // Both models' groups, left to right, so the keys read a panel's groups in the order drawn.
  // A table can hold more marks than a call takes arguments, so they are added one by one.
  for (const mark of own.sort((a, b) => a.x - b.x)) marks.push(mark);
  if (box.thumb) return;
  const ticks = niceTicks(domain[0], domain[1], 4);
  for (const [i, text] of tickTexts(ticks).entries()) {
    parts.grid.push(hline(rect.left, rect.right, sy(ticks[i])));
    labels.push({ x: rect.left - 6, y: sy(ticks[i]) + 4, text, anchor: "end" });
  }
  const names = Array.from({ length: k }, (_, i) => (table.levels ? String(table.levels[i]) : String(i + 1)));
  // Every `every`-th group is named, so the names do not run into each other.
  const longest = names.reduce((most, name) => Math.max(most, name.length), 0);
  const every = Math.max(1, Math.ceil((longest * 6.5 + 8) / slot));
  for (const [i, name] of names.entries()) {
    if (i % every === 0) labels.push({ x: rect.left + (i + 0.5) * slot, y: rect.bottom + 16, text: name, anchor: "middle" });
  }
  const title = table.by === "band" ? table.covariate.charAt(0).toUpperCase() + table.covariate.slice(1) : table.covariate;
  labels.push({ x: rect.left, y: rect.top - 8, text: title, anchor: "start", axis: true });
}

/**
 * @param {CheckBody} editedBody @param {CheckBody|null} originalBody @param {Box} box
 * @param {Draw} draw @returns {Scene}
 */
function aeScene(editedBody, originalBody, box, { highlight, domain: asked }) {
  const edited = /** @type {AEStats} */ (/** @type {unknown} */ (editedBody));
  const original = originalBody && /** @type {AEStats} */ (/** @type {unknown} */ (originalBody));
  // A thumbnail draws the predicted-Mean bands alone.
  const tables = box.thumb ? [edited.tables.find((t) => t.by === "band") ?? edited.tables[0]] : edited.tables;
  const pairs = tables.map((table) => ({ table, original: original?.tables[edited.tables.indexOf(table)] ?? null }));
  /** @type {number[]} */
  const values = [1];
  for (const t of pairs.flatMap((pair) => (pair.original ? [pair.table, pair.original] : [pair.table]))) {
    for (const i of t.ratio.keys()) if (aeDrawn(t, i)) values.push(t.ratio[i], t.lower[i], t.upper[i]);
  }
  // One scale for every panel, so their ratios read alike; a zoom moves it in every panel at once.
  /** @type {Domain} */
  const base = { x: null, y: span(values) };
  const domain = fitDomain(asked, base);
  const cols = box.thumb ? 1 : Math.min(2, tables.length);
  const rows = Math.ceil(tables.length / cols);
  const outer = box.thumb
    ? plotRect(box)
    : { left: 8, top: MARGIN.top, right: box.width - MARGIN.right, bottom: box.height - AE_FOOT };
  const cellW = (outer.right - outer.left - PANEL_GAP.col * (cols - 1)) / cols;
  const fill = (outer.bottom - outer.top - PANEL_GAP.row * (rows - 1)) / rows;
  // A large view's panels keep a readable plot; when the box cannot hold them, the view grows.
  const cellH = box.thumb ? fill : Math.max(fill, PANEL_PLOT_MIN + PANEL_MARGIN.top + PANEL_MARGIN.bottom);
  const height = box.thumb ? box.height : Math.max(box.height, outer.top + rows * cellH + PANEL_GAP.row * (rows - 1) + AE_FOOT);
  const parts = emptyParts();
  /** @type {Label[]} */
  const labels = [];
  /** @type {Mark[]} */
  const marks = [];
  /** @type {Plot[]} */
  const plots = [];
  for (const [k, { table, original: fitted }] of pairs.entries()) {
    const left = outer.left + (k % cols) * (cellW + PANEL_GAP.col);
    const top = outer.top + Math.floor(k / cols) * (cellH + PANEL_GAP.row);
    const rect = box.thumb
      ? outer
      : { left: left + PANEL_MARGIN.left, top: top + PANEL_MARGIN.top, right: left + cellW, bottom: top + cellH - PANEL_MARGIN.bottom };
    aePanel(parts, labels, marks, rect, domain.y, table, fitted, box, highlight);
    plots.push({ rect, x: null, y: [rect.bottom, rect.top] });
  }
  labels.push({ x: 8, y: MARGIN.top - 14, text: "Actual over expected", anchor: "start", axis: true });
  // The marks were made panel by panel, each panel's groups left to right: the order read.
  const read = new Map(marks.map((mark, i) => [mark, i]));
  marks.sort((a, b) => a.x - b.x);
  const steps = new Array(marks.length);
  for (const [i, mark] of marks.entries()) steps[/** @type {number} */ (read.get(mark))] = i;
  const fitted = pairs.some(({ original: t }) => t !== null && t.ratio.some((_, i) => aeDrawn(t, i)));
  return { ...finish({ ...box, height }, parts, labels, marks, { base, domain, plots }, fitted), steps };
}

/**
 * The ticks of a log10 share axis from `lo` to `hi`: its decades when it spans two, else round
 * shares inside it.
 * @param {number} lo @param {number} hi @returns {number[]} log10 shares
 */
function logTicks(lo, hi) {
  /** @type {number[]} */
  const decades = [];
  for (let j = Math.ceil(lo); j <= Math.floor(hi); j++) decades.push(j);
  if (decades.length >= 2) return decades;
  return niceTicks(10 ** lo, 10 ** hi, 4).filter((v) => v > 0).map(Math.log10).filter(between(lo, hi));
}

/**
 * @param {CheckBody} editedBody @param {CheckBody|null} originalBody @param {Box} box
 * @param {Draw} draw @returns {Scene}
 */
function calibrationScene(editedBody, originalBody, box, { highlight, domain: asked }) {
  const edited = /** @type {CalibrationStats} */ (/** @type {unknown} */ (editedBody));
  const original = originalBody && /** @type {CalibrationStats} */ (/** @type {unknown} */ (originalBody));
  const q = edited.quantiles;
  const bandLower = edited.band_lower.map(openBelow);
  const bandUpper = edited.band_upper.map(openAbove);
  const shares = [...bandLower, ...bandUpper, ...q.realised_exceedance, ...q.expected];
  if (original) shares.push(...original.quantiles.realised_exceedance);
  const [lo, hi] = span(shares.filter((v) => v > 0).map(Math.log10));
  const rect = plotRect(box);
  // x is the quantile's index, each in a slot of its own; y the log10 share.
  /** @type {Domain} */
  const base = { x: [-0.5, q.p.length - 0.5], y: [lo, hi] };
  const domain = fitDomain(asked, base);
  const [x0, x1] = /** @type {[number, number]} */ (domain.x);
  // A share of zero has no log: it gets its own row at the foot, below the least positive share,
  // and keeps it at any zoom.
  const zero = shares.includes(0);
  const shareFoot = rect.bottom - (zero ? ZERO_ROW[box.thumb ? "thumb" : "view"] : 0);
  const sy = linear(domain.y[0], domain.y[1], shareFoot, rect.top);
  const y = (/** @type {number} */ v) => (v === 0 ? rect.bottom : sy(Math.log10(v)));
  const xAt = linear(x0, x1, rect.left, rect.right);
  const r = radius(box);
  /** @param {number} x @param {number} v whether a share's point at x is in view */
  const inView = (x, v) => x >= rect.left - 1e-6 && x <= rect.right + 1e-6
    && (v === 0 || (y(v) >= rect.top - 1e-6 && y(v) <= shareFoot + 1e-6));
  const parts = emptyParts();
  /** @type {Mark[]} */
  const marks = [];
  const indices = [...q.p.keys()];
  // An open edge is drawn at the plot's boundary: above at the top, below at the foot.
  const edgeY = (/** @type {number} */ v) => (v === Infinity ? rect.top : y(Math.max(v, 0)));
  const band = clipPolygon([
    ...indices.map((i) => /** @type {[number, number]} */ ([xAt(i), edgeY(bandUpper[i])])),
    ...[...indices].reverse().map((i) => /** @type {[number, number]} */ ([xAt(i), edgeY(bandLower[i])]))
  ], rect);
  if (band.length > 0) parts.band.push(`${polyline(band)} Z`);
  // The shares' own part of the plot, above the zero row: the reference and a zoom's gestures
  // read it, so neither reaches into the row.
  const shareRect = { ...rect, bottom: shareFoot };
  const reference = clipPolyline(indices.map((i) => [xAt(i), y(q.expected[i])]), shareRect);
  if (reference) parts.reference.push(reference);
  /** @param {CalibrationStats} s @param {number} i @param {'fitted'|'edited'} model */
  const readout = (s, i, model) => {
    const realised = s.quantiles.realised_exceedance[i];
    marks.push({
      x: xAt(i),
      y: y(realised),
      text: named(original !== null, model, `Quantile ${fmtPercent(s.quantiles.p[i])} · exceeded by ${fmtPercent(realised)}`
        + ` · band ${edgeText(openBelow(s.band_lower[i]), fmtPercent)} to ${edgeText(openAbove(s.band_upper[i]), fmtPercent)}`)
    });
  };
  for (const i of indices) {
    const realised = q.realised_exceedance[i];
    const outside = realised < bandLower[i] || realised > bandUpper[i];
    const x = xAt(i);
    if (!inView(x, realised)) continue;
    parts[highlight && outside ? "outside" : "edited"].push(dot(x, y(realised), r));
    readout(edited, i, "edited");
  }
  // Both models' points sit at their quantile; the style alone tells them apart.
  if (original) {
    for (const i of indices) {
      const v = original.quantiles.realised_exceedance[i];
      if (!inView(xAt(i), v)) continue;
      parts.original.push(dot(xAt(i), y(v), r));
      readout(original, i, "fitted");
    }
  }
  /** @type {Label[]} */
  const labels = [];
  if (!box.thumb) {
    const ticks = logTicks(domain.y[0], domain.y[1]);
    /** @type {Array<[number, string]>} */
    const rows = tickTexts(ticks.map((t) => 10 ** t), fmtPercent).map((text, i) => [sy(ticks[i]), text]);
    if (zero) rows.push([rect.bottom, "0"]);
    const columns = indices.filter((i) => xAt(i) >= rect.left - 1e-6 && xAt(i) <= rect.right + 1e-6);
    frame(parts, labels, rect, columns.map((i) => [xAt(i), fmtPercent(q.p[i])]), rows,
      { x: "Predicted quantile", y: "Share of rows above", xGrid: false });
  }
  const fitted = original !== null && original.quantiles.realised_exceedance.some((v) => v >= 0);
  return finish(box, parts, labels, marks, zoomFrame(rect, base, domain, [shareFoot, rect.top]), fitted);
}

/** @type {Record<CheckReport, (edited: CheckBody, original: CheckBody|null, box: Box, draw: Draw) => Scene>} */
const SCENES = { check_qq: qqScene, check_pit: pitScene, check_ae: aeScene, check_calibration: calibrationScene };

/**
 * A check's plot as a scene in `box`: the edited model, with `compare` the fitted model when the
 * payload carries it, and with `highlight` what lies outside its band in the `outside` role, at
 * `domain` when one is given and else whole. An unavailable check is an empty scene with no zoom.
 * A thumbnail has no labels.
 * @param {CheckReport} report @param {CheckPayload} payload @param {Box} box
 * @param {SceneOptions} options
 * @returns {Scene}
 */
export function checkScene(report, payload, box, options) {
  const { edited, original } = payload.models;
  if (!payload.available || !edited.available) return finish(box, emptyParts(), [], [], null, false);
  return SCENES[report](edited, options.compare && original?.available ? original : null, box,
    { highlight: options.highlight, domain: options.domain ?? null });
}

/**
 * A scene as SVG markup: a path per layer, its labels, and an empty, hidden readout group the
 * view writes into on hover.
 * @param {Scene} scene @returns {string}
 */
export function sceneMarkup(scene) {
  const paths = scene.layers.map((layer) => `<path class="check-${layer.role}" d="${layer.d}"></path>`).join("");
  const texts = scene.labels.map((label) => `<text class="${label.axis ? "check-title" : "check-tick"}" x="${n(label.x)}"`
    + ` y="${n(label.y)}" text-anchor="${label.anchor}">${escapeHTML(label.text)}</text>`).join("");
  const w = n(scene.width);
  const h = n(scene.height);
  return `<svg class="check-plot" viewBox="0 0 ${w} ${h}" width="${w}" height="${h}">${paths}${texts}`
    + `<g class="check-readout" hidden></g></svg>`;
}

const SVG_NS = "http://www.w3.org/2000/svg";

/** @param {Element} node @param {string} name @param {string} value set only when it changes */
const setAttr = (node, name, value) => {
  if (node.getAttribute(name) !== value) node.setAttribute(name, value);
};

/**
 * Write `scene` into `svg`, an svg `sceneMarkup` drew, in place: the svg's size, each layer's
 * role and `d`, and each label's place, anchor and text, reusing the nodes there and adding or
 * removing only as the counts differ, so the browser parses no markup. The readout group and what
 * follows it are left as they are. What it leaves reads as `sceneMarkup(scene)` does.
 * @param {Element} svg @param {Scene} scene
 */
export function patchScene(svg, scene) {
  const [w, h] = [n(scene.width), n(scene.height)];
  setAttr(svg, "viewBox", `0 0 ${w} ${h}`);
  setAttr(svg, "width", w);
  setAttr(svg, "height", h);
  const nodes = Array.from(svg.children);
  const paths = nodes.filter((node) => node.localName === "path");
  const texts = nodes.filter((node) => node.localName === "text");
  const readout = nodes.find((node) => node.localName === "g") ?? null;
  const doc = svg.ownerDocument;
  for (const [i, layer] of scene.layers.entries()) {
    const path = paths[i] ?? svg.insertBefore(doc.createElementNS(SVG_NS, "path"), texts[0] ?? readout);
    setAttr(path, "class", `check-${layer.role}`);
    setAttr(path, "d", layer.d);
  }
  for (const path of paths.slice(scene.layers.length)) path.remove();
  for (const [i, label] of scene.labels.entries()) {
    const text = texts[i] ?? svg.insertBefore(doc.createElementNS(SVG_NS, "text"), readout);
    setAttr(text, "class", label.axis ? "check-title" : "check-tick");
    setAttr(text, "x", n(label.x));
    setAttr(text, "y", n(label.y));
    setAttr(text, "text-anchor", label.anchor);
    if (text.textContent !== label.text) text.textContent = label.text;
  }
  for (const text of texts.slice(scene.labels.length)) text.remove();
}

/**
 * The index of the mark nearest `x`, by a binary search of `marks` sorted by x; with `y`, the
 * nearest in the plane, swept out from there. Of marks equally near, the first is read. -1 when
 * there are no marks.
 * @param {Mark[]} marks sorted by x @param {number} x px @param {number} [y] px
 * @returns {number}
 */
export function nearestMark(marks, x, y) {
  if (marks.length === 0) return -1;
  let lo = 0;
  let hi = marks.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (marks[mid].x < x) lo = mid + 1;
    else hi = mid;
  }
  if (y === undefined) return lo > 0 && x - marks[lo - 1].x <= marks[lo].x - x ? lo - 1 : lo;
  let best = lo;
  let bestSq = (marks[lo].x - x) ** 2 + (marks[lo].y - y) ** 2;
  // Marks further than the best so far along x alone cannot be nearer in the plane; to the left,
  // one as far along x may tie it, and is earlier.
  for (let i = lo - 1; i >= 0 && (marks[i].x - x) ** 2 <= bestSq; i--) {
    const sq = (marks[i].x - x) ** 2 + (marks[i].y - y) ** 2;
    if (sq <= bestSq) [best, bestSq] = [i, sq];
  }
  for (let i = lo + 1; i < marks.length && (marks[i].x - x) ** 2 < bestSq; i++) {
    const sq = (marks[i].x - x) ** 2 + (marks[i].y - y) ** 2;
    if (sq < bestSq) [best, bestSq] = [i, sq];
  }
  return best;
}
