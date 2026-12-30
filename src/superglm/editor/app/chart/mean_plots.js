// @ts-check
/**
 * The mean cards' plots as scenes, drawn as check_plots.js draws the other checks: pure functions
 * from a body to one path per role, labels and hover targets.
 *
 * Mean reliability and Exceedance reliability draw a staircase: each step's average outcome
 * against its predictions (Gneiting and Resin 2023), the band that holds for the whole staircase,
 * the diagonal and a strip of weight by prediction. Mean reliability draws on log axes when every
 * prediction and every height above zero is positive; a step with no events then sits in a strip
 * of its own below a broken axis. The axes cover every prediction and the height of every step
 * with at least 1% of the weight; a light end step beyond them is drawn at the plot's edge and
 * still read out. Exceedance reliability draws chances on linear axes, in percent.
 *
 * Edit against fit draws a Murphy diagram (Ehm et al. 2016): the edit's and the fit's mean
 * elementary scores at each cut-off above, and below the fit's minus the edit's, so above zero
 * these rows prefer the edit, with the band for every cut-off at once (`band`) and each cut-off's
 * own (`band-inner`). It is a cost on these rows, never a verdict: nothing in it is `outside`.
 */

import { fmt, fmtCount, fmtPercent } from "../format.js";
import { fitDomain } from "./check_zoom.js";
import { niceTicks } from "./fan.js";
import {
  bandLabel, bar, clipBar, clipPolygon, clipPolyline, emptyParts, finish, frame, hline, levels, linear, logTicks, m4, n, named,
  plotRect, polyline, span, tickTexts, vline, zoomFrame,
} from "./scene_kit.js";

/** @typedef {import('../api/contracts.js').CheckBody} CheckBody */
/** @typedef {import('../api/contracts.js').MeanStats} MeanStats */
/** @typedef {import('../api/contracts.js').ExceedanceStats} ExceedanceStats */
/** @typedef {import('../api/contracts.js').CompareStats} CompareStats */
/** @typedef {import('../api/contracts.js').MurphyJSON} MurphyJSON */
/** @typedef {import('../api/contracts.js').ReliabilityJSON} ReliabilityJSON */
/** @typedef {import('../api/contracts.js').WeightStrip} WeightStrip */
/** @typedef {import('../state/compare_view.js').CompareView} CompareView */
/** @typedef {import('./scene_kit.js').Box} Box */
/** @typedef {import('./scene_kit.js').Scene} Scene */
/** @typedef {import('./scene_kit.js').Mark} Mark */
/** @typedef {import('./scene_kit.js').Label} Label */
/** @typedef {import('./scene_kit.js').Rect} Rect */
/** @typedef {import('./scene_kit.js').Domain} Domain */
/** @typedef {import('./scene_kit.js').Parts} Parts */
/**
 * What a scene reads from its options: whether to colour the steps outside, the domain asked for,
 * whether to place the band's label, and Edit against fit's mode.
 * @typedef {{highlight:boolean, domain:Domain|null, label:boolean, mode?:CompareView|null,
 *   reading?:import('./threshold_plots.js').ThresholdReading|null}} MeanDraw
 */
/**
 * A staircase's steps as drawn: each step's prediction range, height, rows, weight, expected,
 * whether it holds no event, its band and whether it left it; null fields are no number.
 * @typedef {{lo:number, hi:number, end:number, height:number, rows:number, weight:number,
 *   expected:number, zero:boolean, lower:number|null, upper:number|null, flagged:boolean}} Step
 */

// The px of the weight strip under a large view's staircase, and of the zero strip, with the gap
// above each.
const STRIP = 20;
const ZERO_STRIP = { view: 16, thumb: 5 };
const STRIP_GAP = { view: 8, thumb: 2 };
// A step carrying at least this share of the weight is kept on the axes.
const HEAVY_SHARE = 0.01;
// The px of an edge mark's side, where a light end step lies beyond the axes.
const EDGE_MARK = { view: 4, thumb: 2 };
// The share of a large Edit against fit given to its top panel, and the gap between the panels.
const TOP_SHARE = 0.48;
const PANEL_GAP = 40;
// The per-cut-off band's critical value: a two-sided 95% normal interval.
const POINTWISE_Z = 1.959963984540054;

/** @param {unknown} v @returns {v is number} */
const finite = (v) => typeof v === "number" && Number.isFinite(v);

/**
 * The steps of a staircase, in increasing prediction, each running to the next step's start so
 * the staircase is joined; a step without a finite range or height is left out.
 * @param {ReliabilityJSON} rel @returns {Step[]}
 */
export function staircaseSteps(rel) {
  const b = rel.blocks;
  /** @type {Step[]} */
  const steps = [];
  for (let i = 0; i < b.recalibrated.length; i++) {
    const [lo, hi, height] = [b.x_lo[i], b.x_hi[i], b.recalibrated[i]];
    if (!finite(lo) || !finite(hi) || !finite(height)) continue;
    steps.push({
      lo, hi, end: hi, height, rows: Number(b.rows[i] ?? 0), weight: Number(b.weight[i] ?? 0),
      expected: Number(b.expected[i] ?? NaN), zero: Boolean(b.zero[i]),
      lower: b.lower?.[i] ?? null, upper: b.upper?.[i] ?? null, flagged: Boolean(b.flagged?.[i]),
    });
  }
  for (let i = 0; i + 1 < steps.length; i++) steps[i].end = Math.max(steps[i].hi, steps[i + 1].lo);
  return steps;
}

/**
 * Whether a staircase draws on log axes: every prediction positive, and every height above zero
 * (a step of no events sits in the zero strip).
 * @param {Step[][]} stairs
 */
const logAxes = (stairs) => stairs.every((steps) => steps.every((s) => s.lo > 0 && s.height >= 0));

/**
 * A staircase scene: `percent` writes chances, `log` allows log axes, `zoom` gives the scene its
 * zoom frame, `count` names a count's steps in events, and `titles` heads the axes.
 * @typedef {{percent:boolean, log:boolean, zoom:boolean, count:boolean, titles:{x:string, y:string}}} StairSpec
 */
/**
 * One model's staircase as every view draws it: its steps, each step's start and end on the drawn
 * axis (`lo`, `end`), the furthest end so far (`reach`, for the search), and each step's readout.
 * @typedef {{steps:Step[], lo:Float64Array, end:Float64Array, reach:Float64Array, texts:string[]}} Stair
 */
/**
 * What a staircase scene draws that no view changes: the edit's and the fit's staircases, whether
 * the axes are log, the whole domain, whether a step has no events on log axes, and whether the
 * edit has a band.
 * @typedef {{line:Stair, original:Stair|null, log:boolean, base:Domain, zero:boolean, banded:boolean}} Stairs
 */

// The px of a pixel column the staircase is drawn in: half a CSS px, a device pixel on a screen of
// two device pixels to the px, so a drawing kept to each column's four extremes (`m4`) lights the
// pixels the whole staircase does there and on a screen of one.
export const COLUMN = 0.5;
// The px a flagged step is drawn across at least, so one narrower than a pixel still shows.
const FLAG_WIDTH = 1;
// The px a level piece of the staircase is drawn across at least, about its middle, with its band:
// a staircase whose rows share one prediction (an intercept-only model) is one step at one point.
const DOT = { view: 6, thumb: 3 };

/**
 * Each answer's staircases, by the edited body and then the fitted one (null when not compared).
 * Owned here, they live as long as the body: an answer is never changed once received, and new
 * evidence is a new body, so an entry never goes stale. A view's move reads them and draws only
 * the steps in view.
 * @type {WeakMap<object, Map<object|null, Stairs>>}
 */
const STAIRS = new WeakMap();

/**
 * The staircases of `edited`, and of `original` beside it, built once per pair of answers.
 * @param {{reliability: ReliabilityJSON, response?: {kind:string}|null}} edited
 * @param {{reliability: ReliabilityJSON}|null} original @param {StairSpec} spec @returns {Stairs}
 */
function stairsOf(edited, original, spec) {
  const byFit = STAIRS.get(edited) ?? new Map();
  STAIRS.set(edited, byFit);
  const known = byFit.get(original);
  if (known) return known;
  const steps = staircaseSteps(edited.reliability);
  const fitted = original ? staircaseSteps(original.reliability) : [];
  const log = spec.log && logAxes(original ? [steps, fitted] : [steps]);
  const tf = log ? Math.log10 : (/** @type {number} */ v) => v;
  const write = spec.percent ? fmtPercent : fmtCount;
  /** @param {Step} s @param {'line'|'original'} role @returns {string} */
  const readout = (s, role) => {
    const range = `Predicted ${write(s.lo)} to ${write(s.hi)}`;
    if (s.height === 0 && spec.count) {
      return named(original !== null, role === "original" ? "fitted" : "edited",
        `${range} · 0 events · weight ${fmtCount(s.weight)} · expected ${fmt(s.expected)}`);
    }
    const band = s.lower === null && s.upper === null ? ""
      : ` · band ${s.lower === null ? "−∞" : write(s.lower)} to ${s.upper === null ? "∞" : write(s.upper)}${s.flagged ? " · outside" : ""}`;
    return named(original !== null, role === "original" ? "fitted" : "edited",
      `${range} · actual ${write(s.height)} · ${fmtCount(s.rows)} rows${role === "line" ? band : ""}`);
  };
  /** @param {Step[]} stair @param {'line'|'original'} role @returns {Stair} */
  const stairOf = (stair, role) => {
    const lo = Float64Array.from(stair, (s) => tf(s.lo));
    const end = Float64Array.from(stair, (s) => tf(s.end));
    const reach = end.slice();
    for (let i = 1; i < reach.length; i++) reach[i] = Math.max(reach[i - 1], reach[i]);
    return { steps: stair, lo, end, reach, texts: stair.map((s) => readout(s, role)) };
  };
  // The axes: every prediction, and each heavy step's height (on a log axis, those above zero).
  const both = [...steps, ...fitted];
  const total = steps.reduce((sum, s) => sum + Math.max(0, s.weight), 0);
  const xs = both.flatMap((s) => [tf(s.lo), tf(s.end)]);
  const heavy = both.filter((s) => s.weight >= HEAVY_SHARE * total && !(log && s.height <= 0));
  const stairs = {
    line: stairOf(steps, "line"), original: original ? stairOf(fitted, "original") : null, log,
    base: { x: span(xs), y: span([...xs, ...heavy.map((s) => tf(s.height))]) },
    zero: log && both.some((s) => s.height === 0), banded: steps.some((s) => s.lower !== null || s.upper !== null),
  };
  byFit.set(original, stairs);
  return stairs;
}

/**
 * Add (x, y) to a polyline of level and upright pieces, leaving out a point that adds nothing: a
 * repeat of the last, or the last when it lies between its neighbours on one level or one upright.
 * @param {Array<[number, number]>} points @param {number} x @param {number} y
 */
function extend(points, x, y) {
  const k = points.length;
  const last = points[k - 1];
  if (k > 0 && last[0] === x && last[1] === y) return;
  if (k > 1) {
    const before = points[k - 2];
    if ((before[1] === last[1] && last[1] === y && between(before[0], last[0], x))
      || (before[0] === last[0] && last[0] === x && between(before[1], last[1], y))) {
      points[k - 1] = [x, y];
      return;
    }
  }
  points.push([x, y]);
}

/**
 * A level piece narrower than `width` px as one `width` across about its middle, kept inside the
 * plot's sides; a piece with an upright join, or at least that wide, as it is.
 * @param {Array<[number, number]>} points @param {number} width @param {Rect} plot
 * @returns {Array<[number, number]>}
 */
function dotWide(points, width, plot) {
  if (points.length === 0 || points.some((p) => p[1] !== points[0][1])) return points;
  const [l, r] = [points[0][0], points[points.length - 1][0]];
  if (r - l >= width) return points;
  const mid = (l + r) / 2;
  const y = points[0][1];
  return [[Math.max(plot.left, mid - width / 2), y], [Math.min(plot.right, mid + width / 2), y]];
}

/** @param {number} p @param {number} q @param {number} r whether q lies between p and r */
const between = (p, q, r) => (p - q) * (r - q) <= 0;

/**
 * The steps of `stair` from `x0` to `x1` on the drawn axis, as [first, past the last], by binary
 * searches; the ends are widened by a millionth of the view, and each step is read again in px.
 * @param {Stair} stair @param {number} x0 @param {number} x1 @returns {[number, number]}
 */
function inView(stair, x0, x1) {
  const room = 1e-6 * (x1 / 2 - x0 / 2);
  /** @param {Float64Array} values @param {(v: number) => boolean} past */
  const first = (values, past) => {
    let [lo, hi] = [0, values.length];
    while (lo < hi) {
      const mid = (lo + hi) >> 1;
      if (past(values[mid])) hi = mid;
      else lo = mid + 1;
    }
    return lo;
  };
  return [first(stair.reach, (v) => v >= x0 - room), first(stair.lo, (v) => v > x1 + room)];
}

/**
 * @param {{reliability: ReliabilityJSON, strip?: WeightStrip|null, response?: {kind:string}|null}} edited
 * @param {{reliability: ReliabilityJSON}|null} original @param {Box} box @param {MeanDraw} draw
 * @param {StairSpec} spec @returns {Scene}
 */
function staircaseScene(edited, original, box, { highlight, domain: asked, label: placed }, spec) {
  const stairs = stairsOf(edited, original, spec);
  const { log, base } = stairs;
  const tf = log ? Math.log10 : (/** @type {number} */ v) => v;
  const write = spec.percent ? fmtPercent : fmtCount;
  const domain = fitDomain(asked, base);
  const thumb = Boolean(box.thumb);
  const rect = plotRect(box);
  const zeroH = stairs.zero ? ZERO_STRIP[thumb ? "thumb" : "view"] : 0;
  const stripH = !thumb && edited.strip && edited.strip.weight.length > 0 ? STRIP : 0;
  const gap = STRIP_GAP[thumb ? "thumb" : "view"];
  const plot = { ...rect, bottom: rect.bottom - (stripH ? stripH + gap : 0) - (zeroH ? zeroH + gap : 0) };
  const dot = DOT[thumb ? "thumb" : "view"];
  // The plot a zoom reads: the staircase's own part and the zero strip under it.
  const framed = { ...plot, bottom: plot.bottom + (zeroH ? zeroH + gap : 0) };
  const zeroY = plot.bottom + gap + zeroH / 2;
  const [x0, x1] = /** @type {[number, number]} */ (domain.x);
  const sx = linear(x0, x1, plot.left, plot.right);
  const sy = linear(domain.y[0], domain.y[1], plot.bottom, plot.top);
  // A band edge at or below zero on a log axis runs to the axis floor; one off the plot, to its edge.
  /** @param {number|null} v @param {number} open where an edge with no number runs */
  const edgeY = (v, open) => (v === null ? open : log && v <= 0 ? plot.bottom : Math.max(plot.top - 2, Math.min(plot.bottom + 2, sy(tf(v)))));
  const parts = emptyParts();
  /** @type {Mark[]} */
  const marks = [];
  // The plot's pixel columns: a run of more points than these is kept to their extremes (`m4`).
  const columns = (plot.right - plot.left) / COLUMN;
  /** @param {Array<[number, number]>} points */
  const thin = (points) => (points.length > columns ? m4(points, COLUMN) : points);
  // The band: a step-shaped polygon over the edit's steps in view, each edge kept to its columns'
  // extremes. Its edges are level between upright joins, one above the other, so holding each
  // vertex to the plot cuts it as clipping the polygon to the plot would.
  /** @type {Array<[number, number]>} */
  let upper = [];
  /** @type {Array<[number, number]>} */
  let lower = [];
  if (stairs.banded) {
    const { steps, lo, end } = stairs.line;
    const [from, to] = inView(stairs.line, x0, x1);
    const held = (/** @type {number} */ y) => Math.max(plot.top, Math.min(plot.bottom, y));
    for (let i = from; i < to; i++) {
      const a = sx(lo[i]);
      const b = sx(end[i]);
      if (b < plot.left || a > plot.right) continue;
      const l = Math.max(a, plot.left);
      const r = Math.min(b, plot.right);
      const yu = held(edgeY(steps[i].upper, plot.top));
      const yl = held(edgeY(steps[i].lower, plot.bottom));
      extend(upper, l, yu);
      extend(upper, r, yu);
      extend(lower, l, yl);
      extend(lower, r, yl);
    }
    [upper, lower] = [thin(dotWide(upper, dot, plot)), thin(dotWide(lower, dot, plot))];
    if (upper.length > 1) parts.band.push(`${levels([...upper, ...[...lower].reverse()])} Z`);
  }
  const diagonal = clipPolyline([[sx(x0), sy(x0)], [sx(x1), sy(x1)]], plot);
  if (diagonal) parts.reference.push(diagonal);
  const side = EDGE_MARK[thumb ? "thumb" : "view"];
  /**
   * One model's staircase in view: its joined steps in `role`, kept to each column's extremes; the
   * flagged ones over them in `outside`, each at least `FLAG_WIDTH` across; the steps of no events
   * in the zero strip; and each step's mark.
   * @param {Stair} stair @param {'line'|'original'} role
   */
  const draw = (stair, role) => {
    /** @type {Array<[number, number]>} */
    let run = [];
    const flush = () => {
      const piece = dotWide(run, dot, plot);
      const d = piece.length > 1 ? levels(thin(piece), plot) : "";
      if (d) parts[role].push(d);
      run = [];
    };
    // The open piece of the zero strip, the flagged piece and the run of edge marks: a step that
    // continues one at its height extends it, and edge marks on one edge no more than a column
    // apart are drawn as the one shape they make together.
    /** @type {{role: 'line'|'original'|'outside', from: number, to: number}|null} */
    let zero = null;
    /** @type {{from: number, to: number, y: number}|null} */
    let flag = null;
    /** @type {{role: 'line'|'original'|'outside', edge: number, from: number, to: number}|null} */
    let marked = null;
    const endMarks = () => {
      if (!marked) return;
      const { role: shown, edge, from: l, to: r } = marked;
      const base = edge === plot.top ? edge + side : edge - side;
      parts[shown].push(l === r ? `M ${n(l - side)} ${n(base)} L ${n(r + side)} ${n(base)} L ${n(l)} ${n(edge)} Z`
        : `M ${n(l - side)} ${n(base)} L ${n(r + side)} ${n(base)} L ${n(r)} ${n(edge)} L ${n(l)} ${n(edge)} Z`);
      marked = null;
    };
    const endZero = () => {
      if (zero) {
        const [[l], [r]] = dotWide([[zero.from, zeroY], [zero.to, zeroY]], dot, plot);
        parts[zero.role].push(hline(l, r, zeroY));
      }
      zero = null;
    };
    const endFlag = () => {
      if (!flag) return;
      const half = Math.max(flag.to - flag.from, flag.to === flag.from ? dot : FLAG_WIDTH) / 2;
      const mid = (flag.from + flag.to) / 2;
      const piece = clipPolyline([[mid - half, flag.y], [mid + half, flag.y]], plot);
      if (piece) parts.outside.push(piece);
      flag = null;
    };
    const [from, to] = inView(stair, x0, x1);
    for (let i = from; i < to; i++) {
      const s = stair.steps[i];
      const a = sx(stair.lo[i]);
      const b = sx(stair.end[i]);
      if (b < plot.left - 1e-6 || a > plot.right + 1e-6) {
        flush();
        continue;
      }
      const shown = highlight && role === "line" && s.flagged ? "outside" : role;
      const mid = (Math.max(a, plot.left) + Math.min(b, plot.right)) / 2;
      if (log && s.height === 0) {
        flush();
        const [l, rr] = [Math.max(a, plot.left), Math.min(b, plot.right)];
        if (zero && zero.role === shown && l <= zero.to) zero.to = Math.max(zero.to, rr);
        else {
          endZero();
          zero = { role: shown, from: l, to: rr };
        }
        marks.push({ x: mid, y: zeroY, text: stair.texts[i] });
        continue;
      }
      const y = sy(tf(s.height));
      if (run.length > 0) extend(run, a, run[run.length - 1][1]);
      extend(run, a, y);
      extend(run, b, y);
      if (shown === "outside") {
        if (flag && flag.y === y && a <= flag.to) flag.to = Math.max(flag.to, b);
        else {
          endFlag();
          flag = { from: a, to: b, y };
        }
      }
      // A light step beyond the axes is drawn at the plot's edge, a triangle pointing out of it,
      // and still read out.
      const edge = y < plot.top ? plot.top : y > plot.bottom ? plot.bottom : null;
      if (edge !== null) {
        if (marked && marked.role === shown && marked.edge === edge && mid - marked.to <= COLUMN) marked.to = mid;
        else {
          endMarks();
          marked = { role: shown, edge, from: mid, to: mid };
        }
      }
      marks.push({ x: mid, y: edge ?? y, text: stair.texts[i] });
    }
    flush();
    endZero();
    endFlag();
    endMarks();
  };
  draw(stairs.line, "line");
  if (stairs.original) draw(stairs.original, "original");
  if (zeroH) {
    // The broken axis: two short slashes between the plot's foot and the zero strip.
    const yb = plot.bottom + gap / 2;
    parts.grid.push(`M ${n(plot.left)} ${n(yb + 2)} L ${n(plot.left + 8)} ${n(yb - 2)}`);
  }
  if (stripH && edited.strip) {
    const { edges, weight } = edited.strip;
    const most = Math.max(...weight.filter(finite), 0);
    const foot = rect.bottom;
    for (let i = 0; i < weight.length && most > 0; i++) {
      const [lo, hi] = [edges[i], edges[i + 1]];
      if (!finite(lo) || !finite(hi) || !finite(weight[i]) || (log && lo <= 0)) continue;
      const cut = clipBar(sx(tf(lo)), sx(tf(hi)), foot, foot - (stripH * weight[i]) / most, { ...plot, top: foot - stripH, bottom: foot });
      if (cut) parts.weight.push(bar(cut.left, cut.right, cut.base, cut.top));
    }
  }
  /** @type {Label[]} */
  const labels = [];
  if (!thumb) {
    const ticks = (/** @type {number} */ lo, /** @type {number} */ hi) => (log ? logTicks(lo, hi) : niceTicks(lo, hi, 6));
    const value = (/** @type {number} */ t) => (log ? 10 ** t : t);
    const [xt, yt] = [ticks(x0, x1), ticks(domain.y[0], domain.y[1])];
    const [xText, yText] = [tickTexts(xt.map(value), write), tickTexts(yt.map(value), write)];
    /** @type {Array<[number, string]>} */
    const rows = yt.map((t, i) => [sy(t), yText[i]]);
    if (zeroH) rows.push([zeroY, "0"]);
    const before = labels.length;
    frame(parts, labels, framed, xt.map((t, i) => [sx(t), xText[i]]), rows, { ...spec.titles, xGrid: true });
    // The x ticks and title go under the weight strip, which the grid does not cross.
    for (const tick of labels.slice(before)) if (tick.anchor === "middle") tick.y += rect.bottom - framed.bottom;
  }
  const label = thumb || !placed || !stairs.banded ? null : bandLabel(plot, upper, lower, marks);
  return finish(box, parts, labels, marks, spec.zoom ? zoomFrame(framed, base, domain, [plot.bottom, plot.top]) : null, label);
}

/**
 * Mean reliability: the edit's staircase, its band, the diagonal, the weight strip and the zero
 * strip; with the fit's staircase beside it when compared.
 * @param {CheckBody} editedBody @param {CheckBody|null} originalBody @param {Box} box @param {MeanDraw} draw
 * @returns {Scene}
 */
export function meanScene(editedBody, originalBody, box, draw) {
  const edited = /** @type {MeanStats} */ (/** @type {unknown} */ (editedBody));
  const original = originalBody && /** @type {MeanStats} */ (/** @type {unknown} */ (originalBody));
  return staircaseScene(edited, original, box, draw, {
    percent: false, log: true, zoom: true, count: edited.response?.kind === "count",
    titles: { x: "Predicted Mean", y: "Average outcome" },
  });
}

/**
 * Exceedance reliability: the staircase of the event's share against its predicted chance, on
 * linear axes in percent, with no zero strip.
 * @param {CheckBody} editedBody @param {CheckBody|null} originalBody @param {Box} box @param {MeanDraw} draw
 * @returns {Scene}
 */
export function exceedanceScene(editedBody, originalBody, box, draw) {
  const edited = /** @type {ExceedanceStats} */ (/** @type {unknown} */ (editedBody));
  const original = originalBody && /** @type {ExceedanceStats} */ (/** @type {unknown} */ (originalBody));
  return staircaseScene(edited, original, box, { ...draw, domain: null }, {
    percent: true, log: false, zoom: false, count: false,
    titles: { x: "Predicted chance", y: `Share ${edited.event_label ?? "at least the threshold"}` },
  });
}

/**
 * The diagram Edit against fit draws in `mode`: the mean diagram, or the quantile diagram at its
 * level; falls back to the mean diagram when that level is absent, or to the quantile diagram
 * (defaulting to the median) when the body has no mean diagram.
 * @param {CompareStats} body @param {CompareView|null|undefined} mode @returns {MurphyJSON}
 */
export function compareDiagram(body, mode) {
  const curves = body.quantile?.curves ?? {};
  const drawn = mode?.state === "quantile" || !body.mean ? curves[String(mode?.level ?? 0.5)] : undefined;
  return /** @type {MurphyJSON} */ (drawn ?? body.mean);
}

/** The side labels of Edit against fit's difference panel, above zero and below. */
export const PREFERS = Object.freeze({ edit: "these rows prefer the current model", fit: "these rows prefer the original" });

/**
 * Edit against fit: above, the edit's (`edited`) and the fit's (`original`) score at each cut-off;
 * below, the fit's minus the edit's with the band for every cut-off at once and each cut-off's own,
 * the zero line and the side each prefers. A thumbnail draws the difference panel alone. Nothing
 * is ever `outside`.
 * @param {CheckBody} editedBody @param {CheckBody|null} _original @param {Box} box @param {MeanDraw} draw
 * @returns {Scene}
 */
export function compareScene(editedBody, _original, box, { label: placed, mode }) {
  const body = /** @type {CompareStats} */ (/** @type {unknown} */ (editedBody));
  const curve = compareDiagram(body, mode);
  const thumb = Boolean(box.thumb);
  const index = curve.thresholds.flatMap((t, i) => (finite(t) ? [i] : []));
  const log = index.length > 0 && index.every((i) => /** @type {number} */ (curve.thresholds[i]) > 0);
  const tf = log ? Math.log10 : (/** @type {number} */ v) => v;
  const cut = (/** @type {number} */ i) => /** @type {number} */ (curve.thresholds[i]);
  const xDomain = span(index.map((i) => tf(cut(i))), 0);
  const rect = plotRect(box);
  const topH = thumb ? 0 : (rect.bottom - rect.top - PANEL_GAP) * TOP_SHARE;
  const top = { ...rect, bottom: rect.top + topH };
  const bottom = thumb ? rect : { ...rect, top: top.bottom + PANEL_GAP };
  const sx = linear(xDomain[0], xDomain[1], rect.left, rect.right);
  const parts = emptyParts();
  /** @type {Mark[]} */
  const marks = [];
  /** @type {Label[]} */
  const labels = [];
  // The difference the panel draws: the fit's minus the edit's, so above zero the edit scores less.
  const diff = (/** @type {number} */ i) => {
    const d = curve.difference[i];
    return finite(d) ? -d : null;
  };
  const se = (/** @type {number} */ i) => curve.difference_se[i];
  const supT = finite(curve.sup_t) ? curve.sup_t : null;
  /** @param {number} z @returns {Array<[number, number]>} */
  const reach = (z) => index.flatMap((i) => {
    const [d, s] = [diff(i), se(i)];
    return d !== null && finite(s) ? [/** @type {[number, number]} */ ([d - z * s, d + z * s])] : [];
  });
  const yDiff = span([0, ...reach(supT ?? POINTWISE_Z).flat(), ...index.map(diff).filter(finite)]);
  const sd = linear(yDiff[0], yDiff[1], bottom.bottom, bottom.top);
  /** @param {number} z @returns {{upper: Array<[number, number]>, lower: Array<[number, number]>}} */
  const edges = (z) => {
    /** @type {{upper: Array<[number, number]>, lower: Array<[number, number]>}} */
    const out = { upper: [], lower: [] };
    for (const i of index) {
      const [d, s] = [diff(i), se(i)];
      if (d === null || !finite(s)) continue;
      out.upper.push([sx(tf(cut(i))), sd(d + z * s)]);
      out.lower.push([sx(tf(cut(i))), sd(d - z * s)]);
    }
    return out;
  };
  const whole = supT === null ? null : edges(supT);
  for (const [role, band] of /** @type {const} */ ([["band", whole], ["band-inner", edges(POINTWISE_Z)]])) {
    if (!band || band.upper.length < 2) continue;
    const polygon = clipPolygon([...band.upper, ...[...band.lower].reverse()], bottom);
    if (polygon.length > 0) parts[role].push(`${polyline(polygon)} Z`);
  }
  parts.reference.push(hline(bottom.left, bottom.right, sd(0)));
  /** @param {(i: number) => number|null} value @param {(v: number) => number} sy @param {Rect} panel */
  const line = (value, sy, panel) => {
    /** @type {Array<[number, number]>} */
    let run = [];
    /** @type {string[]} */
    const out = [];
    const flush = () => {
      const d = run.length > 1 ? clipPolyline(run, panel) : "";
      if (d) out.push(d);
      run = [];
    };
    for (const i of index) {
      const v = value(i);
      if (v === null) flush();
      else run.push([sx(tf(cut(i))), sy(v)]);
    }
    flush();
    return out.join(" ");
  };
  const differenceLine = line(diff, sd, bottom);
  if (differenceLine) parts.line.push(differenceLine);
  const word = log ? fmtCount : fmt;
  for (const i of index) {
    const d = diff(i);
    if (d === null) continue;
    const s = se(i);
    marks.push({
      x: sx(tf(cut(i))), y: sd(d),
      text: `Cut-off ${word(cut(i))} · original minus current ${signed(d)}${finite(s) ? ` ± ${fmt(s)}` : ""} · ${d > 0 ? PREFERS.edit : d < 0 ? PREFERS.fit : "no difference"}`,
    });
  }
  if (!thumb) {
    const scores = index.flatMap((i) => [curve.a[i], curve.b[i]]).filter(finite);
    const yTop = span([0, ...scores]);
    const st = linear(yTop[0], yTop[1], top.bottom, top.top);
    /** @param {Array<number|null>} values */
    const of = (values) => (/** @type {number} */ i) => (finite(values[i]) ? /** @type {number} */ (values[i]) : null);
    for (const [role, values, model] of /** @type {const} */ ([["line", curve.a, "edited"], ["original", curve.b, "fitted"]])) {
      const d = line(of(values), st, top);
      if (d) parts[role].push(d);
      for (const i of index) {
        const v = values[i];
        if (finite(v)) marks.push({ x: sx(tf(cut(i))), y: st(v), text: named(true, model, `Cut-off ${word(cut(i))} · score ${fmt(v)}`) });
      }
    }
    const ticks = log ? logTicks(xDomain[0], xDomain[1]) : niceTicks(xDomain[0], xDomain[1], 6);
    const texts = tickTexts(ticks.map((t) => (log ? 10 ** t : t)), word);
    for (const [k, t] of ticks.entries()) {
      parts.grid.push(vline(sx(t), top.top, top.bottom), vline(sx(t), bottom.top, bottom.bottom));
      labels.push({ x: sx(t), y: bottom.bottom + 16, text: texts[k], anchor: "middle" });
    }
    for (const [panel, scale, range] of /** @type {const} */ ([[top, st, yTop], [bottom, sd, yDiff]])) {
      const values = niceTicks(range[0], range[1], 4);
      const text = tickTexts(values);
      for (const [k, v] of values.entries()) {
        parts.grid.push(hline(panel.left, panel.right, scale(v)));
        labels.push({ x: panel.left - 6, y: scale(v) + 4, text: text[k], anchor: "end" });
      }
    }
    labels.push({ x: (rect.left + rect.right) / 2, y: bottom.bottom + 36, text: curve.functional === "quantile" ? "Cut-off (quantile)" : "Cut-off", anchor: "middle", axis: true });
    labels.push({ x: 8, y: top.top - 14, text: "Score at each cut-off", anchor: "start", axis: true });
    labels.push({ x: 8, y: bottom.top - 14, text: "Original minus current", anchor: "start", axis: true });
    labels.push({ x: bottom.left + 6, y: bottom.top + 14, text: PREFERS.edit, anchor: "start" });
    labels.push({ x: bottom.left + 6, y: bottom.bottom - 6, text: PREFERS.fit, anchor: "start" });
  }
  const label = thumb || !placed || !whole ? null : bandLabel(bottom, whole.upper, whole.lower, marks);
  return finish(box, parts, labels, marks, null, label);
}

/** @param {number} v a difference, signed: "+0.003", "−0.002" */
const signed = (v) => (v > 0 ? `+${fmt(v)}` : v < 0 ? `−${fmt(-v)}` : "0");
