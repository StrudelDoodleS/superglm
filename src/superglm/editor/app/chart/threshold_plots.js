// @ts-check
/**
 * CRPS by threshold's plots as scenes, drawn as check_plots.js draws the other checks: pure
 * functions from a body to one path per role, labels and hover targets.
 *
 * The CRPS is the Brier score of "the outcome is at most z" integrated over every threshold z
 * (Gneiting and Ranjan 2011, JBES 29(3); Arnold, Walz, Ziegel and Gneiting 2024, EJS 18(2)), so
 * each curve is drawn where its area approximates the quantity it splits, as far as the thresholds
 * resolve it. Counts are whole numbers: a bar
 * per count from 0 to K, each curve a step of width 1; a count read at a grid of thresholds that
 * are not whole numbers is a line on a log axis of 1 + count, each curve times 1 + count, which
 * keeps the zero threshold. Amounts on [0, ∞) are drawn against a log
 * axis of the value with each curve times the value, z·f(z), so equal areas still mean equal
 * parts of the score (∫ f dz = ∫ z f d log z). Their threshold at 0 is left out only where it
 * carries nothing, every Brier score and the UNC there exactly 0, as for a law on (0, ∞) with no
 * outcome at 0; otherwise the axis is the log of s + value, s the first positive threshold, with
 * each curve times s + value, as counts' is the log of 1 + count. A law on the whole line is drawn
 * against the value itself.
 *
 * Calibration by threshold draws the model in force's miscalibration (MCB, the CORP split of the
 * Brier score at each threshold; Dimitriadis, Gneiting and Jordan 2021) against its luck line, the
 * most MCB a model whose distribution is right reaches by chance for the whole curve at once
 * (Gneiting and Resin 2023, App. B, at Barnard's rank). It reads it two ways (`ThresholdReading`):
 * `luck`, MCB as a multiple of its luck line on a log axis, the line at 1, so a threshold where
 * the luck line is small counts as much as one where it is large, as a scaled envelope reads each
 * point of a curve on its own spread (Myllymäki et al. 2017, JRSS B 79(2)); and `score`, MCB times
 * the threshold, whose area is the score's MCB, so the height shows where the score is lost. With
 * Highlight, the thresholds whose MCB is above the line are `outside`, exactly the library's
 * `outside`, a luck line of 0 among them: no redraw rose there, and the `luck` reading draws MCB
 * above it at the top of its axis.
 *
 * Edit against fit's By threshold mode draws each model's Brier score above, and below the fit's
 * minus the edit's with the band for every threshold at once (`band`, sup-t; Montiel Olea and
 * Plagborg-Møller 2019) and each threshold's own (`band-inner`): above zero these rows prefer the
 * edit. It is a cost on these rows, never a verdict, so nothing in it is `outside`.
 *
 * A splice's body names its threshold (`threshold_mark`), where its body and its tail join, and
 * both views mark it: a dash-dot line across each panel at its value, labelled with it, its x
 * range taking it in where the thresholds stop short of it.
 */

import { fmt, fmtCount, fmtFigures, fmtSignificant } from "../format.js";
import { niceTicks } from "./fan.js";
import {
  bandLabel, bar, clipPolygon, clipPolyline, dot, emptyParts, finish, frame, hline, linear, logTicks, named, plotRect,
  polyline, radius, tickTexts, vline,
} from "./scene_kit.js";
import { PREFERS } from "./mean_plots.js";

/** @typedef {import('../api/contracts.js').CheckBody} CheckBody */
/** @typedef {import('../api/contracts.js').ThresholdScoresJSON} ThresholdScoresJSON */
/** @typedef {import('../api/contracts.js').ThresholdCalibrationStats} ThresholdCalibrationStats */
/** @typedef {import('../api/contracts.js').ThresholdCompareStats} ThresholdCompareStats */
/** @typedef {import('./scene_kit.js').Box} Box */
/** @typedef {import('./scene_kit.js').Scene} Scene */
/** @typedef {import('./scene_kit.js').Mark} Mark */
/** @typedef {import('./scene_kit.js').Label} Label */
/** @typedef {import('./scene_kit.js').Rect} Rect */
/** @typedef {import('./scene_kit.js').Parts} Parts */
/** @typedef {import('./mean_plots.js').MeanDraw} Draw */
/**
 * The thresholds a scene draws and how. The axis follows the response: `count` from 0, `log` an
 * amount on a log axis, `linear` the values as they are. The marks follow the grid: `bars` over
 * whole numbers 0 … `reach` where the thresholds are the counts, else lines. A line on a log axis
 * sits at log(`shift` + value), each curve times `shift` + value: `shift` is 0 for an amount's
 * positive values, the first positive threshold for an amount whose zero threshold carries
 * something, 1 for a count, and null off a log axis. `index` lists the thresholds drawn, in
 * order; `weight(i)` is what a curve is multiplied by.
 * @typedef {{kind: 'count'|'log'|'linear', bars: boolean, shift: number|null, index: number[],
 *   weight: (i: number) => number, at: (i: number) => number, reach: number|null}} ThresholdAxis
 */
/**
 * How Calibration by threshold reads MCB: as a multiple of its luck line (`luck`), or times the
 * threshold, where the score is lost (`score`).
 * @typedef {'luck'|'score'} ThresholdReading
 */

/** The reading Calibration by threshold opens in. */
export const DEFAULT_READING = /** @type {ThresholdReading} */ ("luck");
// The decades below the luck line a `luck` reading's axis reaches at most: a multiple under
// 0.01 is well below the line, and its curve leaves the plot at the foot.
const RATIO_DECADES_BELOW = 2;
// The decades above it the axis reaches at most: a multiple past a million, or MCB over a luck
// line of 0, is drawn at the top, so a miss is never left off the plot.
const RATIO_DECADES_ABOVE = 6;

/** @param {unknown} v @returns {v is number} */
const finite = (v) => typeof v === "number" && Number.isFinite(v);

/** A curve's share of its panel's largest value below which a count past every other is left out. */
export const COUNT_TAIL_SHARE = 1e-3;
// A bar's half width, in counts; the paired bars of By threshold each take one half.
const HALF_BAR = 0.4;
// The share of a large By threshold scene given to its top panel, and the gap between the panels.
const TOP_SHARE = 0.48;
const PANEL_GAP = 40;
// The per-threshold band's critical value: a two-sided 95% normal interval.
const POINTWISE_Z = 1.959963984540054;

/**
 * The largest count the outcomes reach, where the body tells it: past the largest observed count
 * every event "at most z" holds, so UNC(z), the events' own Brier score, is 0 there and above 0
 * just below. A body with no UNC may name it (`largest_count`); else null.
 * @param {ThresholdScoresJSON} scores @param {{largest_count?: number|null}} body @returns {number|null}
 */
function largestObserved(scores, body) {
  if (finite(body.largest_count)) return body.largest_count;
  const unc = scores.unc;
  if (!unc) return null;
  let last = -1;
  for (const [i, v] of unc.entries()) if (finite(v) && v > 0) last = i;
  const next = scores.z[last + 1];
  return last >= 0 && finite(next) ? next : null;
}

/**
 * The last count drawn: the largest of the largest observed count, every count in `kept`, and the
 * last count at which any curve of `panels` is at least `COUNT_TAIL_SHARE` of its panel's largest
 * magnitude; past it, no curve holds that share. Null where no count has a finite value.
 * @param {ThresholdScoresJSON} scores @param {{largest_count?: number|null}} body
 * @param {ReadonlyArray<ReadonlyArray<ReadonlyArray<number|null>|null|undefined>>} panels each panel's curves
 * @param {readonly number[]} [kept] the indices of thresholds that are always drawn
 * @returns {number|null}
 */
export function countReach(scores, body, panels, kept = []) {
  let reach = largestObserved(scores, body);
  for (const z of kept.map((i) => scores.z[i])) if (finite(z) && (reach === null || z > reach)) reach = z;
  for (const curves of panels) {
    const values = curves.flatMap((curve) => (curve ?? []).map((v, i) => [i, finite(v) ? Math.abs(v) : 0]));
    const largest = Math.max(0, ...values.map(([, v]) => v));
    if (!(largest > 0)) continue;
    for (const [i, v] of values) {
      const z = scores.z[i];
      if (v >= COUNT_TAIL_SHARE * largest && finite(z) && (reach === null || z > reach)) reach = z;
    }
  }
  return reach;
}

/**
 * Whether threshold `i` carries part of a score: some model's Brier score or the UNC the body
 * sends there is not exactly 0. Where every row's law gives no chance at or below the threshold,
 * each Brier score is 0 exactly when no outcome is there, and so is the UNC.
 * @param {ThresholdScoresJSON} scores @param {number} i @returns {boolean}
 */
const carries = (scores, i) => [scores.brier_a, scores.brier_b, scores.unc].some((values) => values && values[i] !== 0);

/**
 * Lines on a log axis of `shift` + value through the thresholds `index`.
 * @param {'count'|'log'} kind @param {number} shift @param {number[]} index @param {(i: number) => number} at
 * @returns {ThresholdAxis}
 */
const logAxis = (kind, shift, index, at) => ({ kind, bars: false, shift, index, weight: (i) => shift + at(i), at, reach: null });

/**
 * How a body's thresholds are drawn (`ThresholdAxis`): counts read at each count as bars to their
 * reach, which takes in `kept`, and counts read at other thresholds as lines through every one of
 * them, 0 among them, on a log axis of 1 + count; amounts, when every threshold is at or above 0,
 * on a log axis of their positive values, or of s + value from 0 where the zero threshold carries
 * something (`carries`), s the first positive threshold; else the values.
 * @param {ThresholdScoresJSON} scores @param {{largest_count?: number|null, kind?: string}} body
 * @param {ReadonlyArray<ReadonlyArray<ReadonlyArray<number|null>|null|undefined>>} panels
 * @param {readonly number[]} [kept] the indices of thresholds that are always drawn
 * @returns {ThresholdAxis}
 */
export function thresholdAxis(scores, body, panels, kept = []) {
  const z = scores.z;
  const all = z.flatMap((v, i) => (finite(v) ? [i] : []));
  const at = (/** @type {number} */ i) => /** @type {number} */ (z[i]);
  if (scores.lattice) {
    const reach = countReach(scores, body, panels, kept);
    const index = reach === null ? all : all.filter((i) => at(i) <= reach);
    return { kind: "count", bars: true, shift: null, index, weight: () => 1, at, reach };
  }
  if (body.kind === "count") return logAxis("count", 1, all, at);
  if (all.every((i) => at(i) >= 0)) {
    const positive = all.filter((i) => at(i) > 0);
    if (!all.some((i) => at(i) === 0 && carries(scores, i))) return logAxis("log", 0, positive, at);
    return logAxis("log", positive.length ? Math.min(...positive.map(at)) : 1, all, at);
  }
  return { kind: "linear", bars: false, shift: null, index: all, weight: () => 1, at, reach: null };
}

/**
 * The counts a body leaves out past its reach, as one sentence; null where it draws every count.
 * @param {ThresholdAxis} axis @param {ThresholdScoresJSON} scores @returns {string|null}
 */
export function countTailNote(axis, scores) {
  if (!axis.bars || axis.reach === null) return null;
  const last = scores.z.reduce((/** @type {number} */ most, v) => (finite(v) ? Math.max(most, v) : most), -Infinity);
  return last > axis.reach ? `Counts above ${fmtCount(axis.reach)} are left out: every curve there is under 0.1% of its largest.` : null;
}

/** @param {number} v a small score, to two significant figures */
const small = (v) => (v === 0 ? "0" : fmtSignificant(v, 2));

/** The most significant figures a readout gives a threshold to tell it from its neighbours. */
export const MOST_FIGURES = 12;

/**
 * How `axis`'s readouts write a threshold, chosen once per grid: on a count axis the whole count
 * the threshold scores, its floor, since "at most z events" is "at most floor(z)"; else the
 * axis's own format where every two neighbouring drawn thresholds read differently in it, and
 * otherwise the fewest significant figures, from 3 up to `MOST_FIGURES`, that tell every two
 * neighbours apart.
 * @param {ThresholdAxis} axis @returns {(v: number) => string}
 */
export function thresholdText(axis) {
  if (axis.kind === "count") return (v) => fmtCount(Math.floor(v));
  const own = axis.kind === "log" ? fmtCount : fmt;
  const values = axis.index.map(axis.at);
  const apart = (/** @type {(v: number) => string} */ write) => values.every((v, k) => k === 0 || write(v) !== write(values[k - 1]));
  if (apart(own)) return own;
  for (let figures = 3; figures < MOST_FIGURES; figures++) {
    const write = (/** @type {number} */ v) => fmtFigures(v, figures);
    if (apart(write)) return write;
  }
  return (v) => fmtFigures(v, MOST_FIGURES);
}

/**
 * A threshold as its readout opens.
 * @param {ThresholdAxis} axis @param {number} i @param {(v: number) => string} write `thresholdText(axis)`
 * @returns {string}
 */
const atMost = (axis, i, write) => {
  const z = axis.at(i);
  if (axis.kind !== "count") return `At most ${write(z)}`;
  return `At most ${write(z)} ${Math.floor(z) === 1 ? "event" : "events"}`;
};

/**
 * The position on `axis` of a threshold's value: the log of `shift` + the value on a log axis,
 * else the value.
 * @param {ThresholdAxis} axis @returns {(v: number) => number}
 */
const placed = ({ shift }) => (shift === null ? (v) => v : (v) => Math.log10(shift + v));

/**
 * The x scale of `axis` across `rect`: whole counts with half a bar of room at each end, the log
 * of `shift` + the value, or the values. The range takes in `mark`, a splice's threshold, where
 * the axis can place it, so its line is drawn even where the grid stops short of it.
 * @param {ThresholdAxis} axis @param {Rect} rect @param {number|null} [mark]
 * @returns {{sx: (v: number) => number, domain: [number, number], xOf: (i: number) => number}}
 */
function xScale(axis, rect, mark = null) {
  const tf = placed(axis);
  const values = axis.index.map(axis.at);
  if (finite(mark) && finite(tf(mark))) values.push(mark);
  const lo = values.length ? tf(Math.min(...values)) : 0;
  const hi = values.length ? tf(Math.max(...values)) : 1;
  const pad = axis.bars ? 0.5 : 0;
  /** @type {[number, number]} */
  const domain = hi > lo || pad > 0 ? [lo - pad, hi + pad] : [lo - 0.5, hi + 0.5];
  const sx = linear(domain[0], domain[1], rect.left, rect.right);
  return { sx, domain, xOf: (i) => sx(tf(axis.at(i))) };
}

/**
 * The x axis's ticks and texts: whole counts; on a log axis of `shift` + value, 0 then 1, 2 and 5
 * times each power of ten from `shift` up (powers of ten alone past six ticks), so no tick is
 * nearer the 0 than a factor of 2; a log axis's decades or round values; or round values.
 * @param {ThresholdAxis} axis @param {[number, number]} domain @param {(v: number) => number} sx
 * @returns {Array<[number, string]>}
 */
function xTicks(axis, domain, sx) {
  const { shift } = axis;
  if (shift) {
    const top = 10 ** domain[1] - shift;
    const steps = [0];
    for (let k = Math.floor(Math.log10(shift)); 10 ** k <= top; k++) {
      steps.push(...[1, 2, 5].map((m) => m * 10 ** k).filter((v) => v >= shift && v <= top));
    }
    const ticks = steps.length > 6 ? steps.filter((v) => v === 0 || Number.isInteger(Math.log10(v))) : steps;
    const texts = tickTexts(ticks, fmtCount);
    return ticks.map((v, k) => [sx(Math.log10(shift + v)), texts[k]]);
  }
  if (axis.kind === "log") {
    const ticks = logTicks(domain[0], domain[1]);
    const texts = tickTexts(ticks.map((t) => 10 ** t), fmtCount);
    return ticks.map((t, k) => [sx(t), texts[k]]);
  }
  const ticks = niceTicks(domain[0], domain[1], 6).filter((t) => t >= domain[0] && t <= domain[1]
    && (axis.kind !== "count" || Number.isInteger(t)));
  const texts = tickTexts(ticks, axis.kind === "count" ? fmtCount : fmt);
  return ticks.map((t, k) => [sx(t), texts[k]]);
}

/**
 * The y axis's ticks and texts on a panel.
 * @param {[number, number]} range @param {(v: number) => number} sy @returns {Array<[number, string]>}
 */
function yTicks(range, sy) {
  const values = niceTicks(range[0], range[1], 4);
  const texts = tickTexts(values, small);
  return values.map((v, k) => [sy(v), texts[k]]);
}

/**
 * A value range from 0 to the largest of `values`, with room above; a range of 0 to 1 where
 * nothing is above 0.
 * @param {number[]} values @returns {[number, number]}
 */
function fromZero(values) {
  const most = Math.max(0, ...values.filter(finite));
  return [0, most > 0 ? most * 1.04 : 1];
}

/**
 * A curve's polyline over `index`, broken where its value is null, clipped to `rect`.
 * @param {number[]} index @param {(i: number) => number} xOf @param {(i: number) => number|null} value
 * @param {(v: number) => number} sy @param {Rect} rect @returns {string}
 */
function curvePath(index, xOf, value, sy, rect) {
  /** @type {string[]} */
  const out = [];
  /** @type {Array<[number, number]>} */
  let run = [];
  const flush = () => {
    const d = run.length > 1 ? clipPolyline(run, rect) : "";
    if (d) out.push(d);
    run = [];
  };
  for (const i of index) {
    const v = value(i);
    if (v === null) flush();
    else run.push([xOf(i), sy(v)]);
  }
  flush();
  return out.join(" ");
}

/** @param {ReadonlyArray<number|null>|null|undefined} values @param {(i: number) => number} weight */
const weighted = (values, weight) => (/** @type {number} */ i) => {
  const v = values?.[i];
  return finite(v) ? v * weight(i) : null;
};

// Room the threshold's label takes beside its line, and the gap between them.
const MARK_LABEL = { width: 110, gap: 4, drop: 12 };

/**
 * A splice's threshold on a threshold view: a line at its value across each of `panels`, in the
 * `threshold` role, drawn apart from the dashed luck line, and its label at the top of the first,
 * on the side with room. The x scale takes the value in (`xScale`), so nothing is drawn only for a
 * body that names none or a value the axis cannot place.
 * @param {{threshold_mark?: number|null}} body @param {ThresholdAxis} axis
 * @param {(v: number) => number} sx @param {[number, number]} domain @param {Rect[]} panels
 * @param {Parts} parts @param {Label[]} labels
 */
function markThreshold(body, axis, sx, domain, panels, parts, labels) {
  const u = body.threshold_mark;
  if (!finite(u)) return;
  const at = placed(axis)(u);
  if (!(at >= domain[0] && at <= domain[1])) return;
  const x = sx(at);
  for (const panel of panels) parts.threshold.push(vline(x, panel.top, panel.bottom));
  const room = x + MARK_LABEL.gap + MARK_LABEL.width <= panels[0].right;
  labels.push({
    x: room ? x + MARK_LABEL.gap : x - MARK_LABEL.gap,
    y: panels[0].top + MARK_LABEL.drop,
    text: `threshold ${fmtFigures(u, MOST_FIGURES)}`,
    anchor: room ? "start" : "end",
  });
}

/**
 * Whether the model in force's MCB at threshold `i` is above its luck line.
 * @param {ThresholdScoresJSON} scores @param {number} i @returns {boolean}
 */
const aboveLuck = (scores, i) => {
  const [m, l] = [scores.mcb_a?.[i], scores.luck_a?.[i]];
  return finite(m) && finite(l) && m > l;
};

/**
 * Calibration by threshold's axis: its MCB and luck line to their reach, and every threshold above
 * the luck line, so the counts its card counts are the bars its view draws.
 * @param {ThresholdScoresJSON} scores @param {{largest_count?: number|null}} body @returns {ThresholdAxis}
 */
export function calibrationAxis(scores, body) {
  const above = scores.z.flatMap((_z, i) => (aboveLuck(scores, i) ? [i] : []));
  return thresholdAxis(scores, body, [[scores.mcb_a, scores.luck_a]], above);
}

/** The x titles of each way of drawing the thresholds. */
const X_TITLES = Object.freeze({ count: "Threshold (count)", log: "Threshold (log scale)", linear: "Threshold" });

/** @param {ThresholdAxis} axis @returns {string} what a log axis with a shift takes the log of */
const shifted = (axis) => (axis.kind === "count" ? "1 + threshold" : `${fmtFigures(axis.shift ?? 0, 2)} + threshold`);

/**
 * A panel's y title: `name` times what its curves are multiplied by.
 * @param {ThresholdAxis} axis @param {string} name @param {string} plain the title where nothing multiplies
 * @returns {string}
 */
const yTitle = (axis, name, plain) => (axis.shift === 0 ? `${name} × threshold` : axis.shift ? `${name} × (${shifted(axis)})` : plain);

/** @param {ThresholdAxis} axis @returns {string} the x title */
const xTitle = (axis) => (axis.shift ? `Threshold (log scale of ${shifted(axis)})` : X_TITLES[axis.kind]);

/**
 * MCB at threshold `i` against its luck line, in decades: the log10 of MCB over the line, taken as
 * a difference of logs so no quotient overflows; Infinity where MCB is above a luck line of 0,
 * -Infinity where it is 0 under a positive one, and null where either is not finite or both are 0.
 * @param {ThresholdScoresJSON} scores @param {number} i @returns {number|null}
 */
const luckDecades = (scores, i) => {
  const [m, l] = [scores.mcb_a?.[i], scores.luck_a?.[i]];
  if (!finite(m) || !finite(l) || (m <= 0 && l <= 0)) return null;
  if (l <= 0) return Infinity;
  return m <= 0 ? -Infinity : Math.log10(m) - Math.log10(l);
};

// The most decades a readout writes a multiple to in full; past it, it says only that it is over.
const READOUT_DECADES = 15;

/**
 * A multiple of the luck line given in decades, as a readout writes it, in full even where the
 * axis draws it at its top; none where it has no number (a luck line of 0, or MCB 0).
 * @param {number} decades @returns {string}
 */
const timesText = (decades) => {
  if (!finite(decades)) return "";
  if (decades > READOUT_DECADES) return `, over ${fmtCount(10 ** READOUT_DECADES)}×`;
  const r = 10 ** decades;
  return `, ${r >= 10 ? fmtCount(Math.round(r)) : small(r)}×`;
};

/**
 * The log10 range a `luck` reading's axis spans: from the smallest multiple drawn, at most
 * `RATIO_DECADES_BELOW` decades below the line, to the largest, at most `RATIO_DECADES_ABOVE`
 * above it, with the line at 1 inside and room around it.
 * @param {number[]} decades finite or not @returns {[number, number]}
 */
function ratioRange(decades) {
  const shown = decades.filter(finite);
  const lo = Math.max(Math.min(0, ...shown), -RATIO_DECADES_BELOW);
  const hi = Math.min(Math.max(0, ...shown), RATIO_DECADES_ABOVE);
  const [from, to] = [Math.min(lo, -0.5), Math.max(hi, decades.includes(Infinity) ? 1 : 0.5)];
  const room = (to - from) * 0.04;
  return [from - room, to + room];
}

/**
 * The y ticks of a `luck` reading: decades, or round multiples where the range spans under two,
 * and always 1×, where the luck line is.
 * @param {[number, number]} range log10 @param {(v: number) => number} sy @returns {Array<[number, string]>}
 */
function ratioTicks(range, sy) {
  const found = logTicks(range[0], range[1]);
  const ticks = found.some((t) => Math.abs(t) < 1e-9) ? found : [...found, 0].sort((a, b) => a - b);
  const texts = tickTexts(ticks.map((t) => 10 ** t), (v) => `${fmtCount(v)}×`);
  return ticks.map((t, k) => [sy(t), texts[k]]);
}

/**
 * Calibration by threshold: the model in force's MCB at each threshold (`line`, or `edited` bars
 * for counts) against its luck line (`reference`), read as `reading` says: a multiple of the line
 * on a log axis, the line flat at 1 and each count's bar rising or falling from it; or MCB times
 * the threshold with the line beside it, a tick per bar for counts. With Highlight, the
 * thresholds whose MCB is above the luck line are in `outside`, and only those. A thumbnail
 * draws the same without labels.
 * @param {CheckBody} editedBody @param {CheckBody|null} _original @param {Box} box @param {Draw} draw
 * @returns {Scene}
 */
export function thresholdCalibrationScene(editedBody, _original, box, { highlight, reading }) {
  const body = /** @type {ThresholdCalibrationStats} */ (/** @type {unknown} */ (editedBody));
  const { scores } = body;
  const axis = calibrationAxis(scores, body);
  const rect = plotRect(box);
  const { sx, domain, xOf } = xScale(axis, rect, body.threshold_mark);
  const againstLuck = (reading ?? DEFAULT_READING) === "luck";
  const mcbTimes = weighted(scores.mcb_a, axis.weight);
  const luckTimes = weighted(scores.luck_a, axis.weight);
  /** @type {[number, number]} */
  let yRange;
  /** @type {(i: number) => number|null} the curve's height at threshold `i`, in the y scale's units */
  let height;
  if (againstLuck) {
    const decades = axis.index.map((i) => luckDecades(scores, i));
    yRange = ratioRange(decades.filter((d) => d !== null));
    // A multiple past the top, or over a luck line of 0, is drawn at the top; one far below the
    // line, or of MCB 0, sits under the axis's foot, so its curve leaves the plot there.
    height = (i) => {
      const d = luckDecades(scores, i);
      return d === null ? null : Math.min(Math.max(d, yRange[0] - 1), yRange[1]);
    };
  } else {
    yRange = fromZero(axis.index.flatMap((i) => [mcbTimes(i), luckTimes(i)]).filter(finite));
    height = mcbTimes;
  }
  const sy = linear(yRange[0], yRange[1], rect.bottom, rect.top);
  const parts = emptyParts();
  /** @type {Label[]} */
  const labels = [];
  /** @type {Mark[]} */
  const marks = [];
  const above = (/** @type {number} */ i) => aboveLuck(scores, i);
  if (axis.bars) {
    const half = Math.max(0.5, (sx(1) - sx(0)) * HALF_BAR);
    // A multiple's bar rises or falls from the line at 1; MCB's rises from 0. Both stay in the plot.
    const base = sy(againstLuck ? 0 : yRange[0]);
    const inside = (/** @type {number} */ y) => Math.min(rect.bottom, Math.max(rect.top, y));
    for (const i of axis.index) {
      const [h, l, x] = [height(i), luckTimes(i), xOf(i)];
      if (h !== null) parts[highlight && above(i) ? "outside" : "edited"].push(bar(x - half, x + half, base, inside(sy(h))));
      if (!againstLuck && l !== null) parts.reference.push(hline(x - half, x + half, sy(l)));
    }
    if (againstLuck) parts.reference.push(hline(rect.left, rect.right, sy(0)));
  } else {
    const curve = curvePath(axis.index, xOf, height, sy, rect);
    if (curve) parts.line.push(curve);
    const reference = againstLuck ? hline(rect.left, rect.right, sy(0)) : curvePath(axis.index, xOf, luckTimes, sy, rect);
    if (reference) parts.reference.push(reference);
    if (highlight) {
      for (const i of axis.index) {
        const h = height(i);
        if (h !== null && above(i)) parts.outside.push(dot(xOf(i), sy(h), radius(box)));
      }
    }
  }
  const write = thresholdText(axis);
  for (const i of axis.index) {
    const [m, l] = [scores.mcb_a?.[i], scores.luck_a?.[i]];
    if (!finite(m)) continue;
    const h = height(i);
    const d = luckDecades(scores, i);
    const y = h === null ? sy(yRange[0]) : Math.min(rect.bottom, sy(h));
    let luck = "";
    if (finite(l)) {
      const side = m > l ? "above" : m === l ? "on" : "below";
      luck = ` · luck ${small(l)} · ${side} the luck line${d === null || m === l ? "" : timesText(d)}`;
    }
    marks.push({ x: xOf(i), y, text: `${atMost(axis, i, write)} · MCB ${small(m)}${luck}` });
  }
  markThreshold(body, axis, sx, domain, [rect], parts, labels);
  if (!box.thumb) {
    const y = againstLuck ? "Times the luck line (log scale)" : yTitle(axis, "Miscalibration", "Miscalibration (MCB)");
    const ys = againstLuck ? ratioTicks(yRange, sy) : yTicks(yRange, sy);
    frame(parts, labels, rect, xTicks(axis, domain, sx), ys, { x: xTitle(axis), y, xGrid: !axis.bars });
  }
  return { ...finish(box, parts, labels, marks, null), columns: true };
}

/**
 * Edit against fit, By threshold: above, the edit's (`line`) and the fit's (`original`) Brier
 * score at each threshold, paired bars for counts (`edited` and `original-interval`); below, the
 * fit's minus the edit's with the band for every threshold at once (`band`) and each threshold's
 * own (`band-inner`), bars with their bands for counts, the zero line and the side each prefers.
 * A thumbnail draws the difference panel alone. Nothing is ever `outside`.
 * @param {CheckBody} editedBody @param {CheckBody|null} _original @param {Box} box @param {Draw} draw
 * @returns {Scene}
 */
export function thresholdGainScene(editedBody, _original, box, { label: placed }) {
  const body = /** @type {ThresholdCompareStats} */ (/** @type {unknown} */ (editedBody));
  const { scores } = body;
  const axis = thresholdAxis(scores, body, [[scores.brier_a, scores.brier_b], [scores.difference]]);
  const thumb = Boolean(box.thumb);
  const rect = plotRect(box);
  const topH = thumb ? 0 : (rect.bottom - rect.top - PANEL_GAP) * TOP_SHARE;
  const top = { ...rect, bottom: rect.top + topH };
  const bottom = thumb ? rect : { ...rect, top: top.bottom + PANEL_GAP };
  const { sx, domain, xOf } = xScale(axis, rect, body.threshold_mark);
  const parts = emptyParts();
  /** @type {Label[]} */
  const labels = [];
  /** @type {Mark[]} */
  const marks = [];
  // The difference drawn: the fit's minus the edit's, so above zero the edit scores less.
  const diff = (/** @type {number} */ i) => {
    const d = scores.difference?.[i];
    return finite(d) ? -d * axis.weight(i) : null;
  };
  const se = (/** @type {number} */ i) => {
    const s = scores.difference_se?.[i];
    return finite(s) ? s * axis.weight(i) : null;
  };
  const supT = finite(scores.sup_t) ? scores.sup_t : null;
  const reach = supT ?? POINTWISE_Z;
  const spread = axis.index.flatMap((i) => {
    const [d, s] = [diff(i), se(i)];
    return d === null ? [] : s === null ? [d] : [d - reach * s, d + reach * s];
  });
  const lo = Math.min(0, ...spread);
  const hi = Math.max(0, ...spread);
  const room = (hi - lo) * 0.04 || 1;
  /** @type {[number, number]} */
  const yDiff = [lo - room, hi + room];
  const sd = linear(yDiff[0], yDiff[1], bottom.bottom, bottom.top);
  const count = axis.bars;
  const half = Math.max(0.5, (sx(1) - sx(0)) * HALF_BAR);
  /** @param {number} z @returns {{upper: Array<[number, number]>, lower: Array<[number, number]>}} */
  const edges = (z) => {
    /** @type {{upper: Array<[number, number]>, lower: Array<[number, number]>}} */
    const out = { upper: [], lower: [] };
    for (const i of axis.index) {
      const [d, s] = [diff(i), se(i)];
      if (d === null || s === null) continue;
      out.upper.push([xOf(i), sd(d + z * s)]);
      out.lower.push([xOf(i), sd(d - z * s)]);
    }
    return out;
  };
  const whole = supT === null ? null : edges(supT);
  if (count) {
    for (const i of axis.index) {
      const [d, s, x] = [diff(i), se(i), xOf(i)];
      if (d === null) continue;
      if (s !== null && supT !== null) parts.band.push(bar(x - half, x + half, sd(d - supT * s), sd(d + supT * s)));
      if (s !== null) parts["band-inner"].push(bar(x - half / 2, x + half / 2, sd(d - POINTWISE_Z * s), sd(d + POINTWISE_Z * s)));
      parts.edited.push(bar(x - half / 4, x + half / 4, sd(0), sd(d)));
    }
  } else {
    for (const [role, band] of /** @type {const} */ ([["band", whole], ["band-inner", edges(POINTWISE_Z)]])) {
      if (!band || band.upper.length < 2) continue;
      const polygon = clipPolygon([...band.upper, ...[...band.lower].reverse()], bottom);
      if (polygon.length > 0) parts[role].push(`${polyline(polygon)} Z`);
    }
    const line = curvePath(axis.index, xOf, diff, sd, bottom);
    if (line) parts.line.push(line);
  }
  parts.reference.push(hline(bottom.left, bottom.right, sd(0)));
  markThreshold(body, axis, sx, domain, thumb ? [rect] : [top, bottom], parts, labels);
  const write = thresholdText(axis);
  for (const i of axis.index) {
    const d = diff(i);
    if (d === null) continue;
    const s = scores.difference_se?.[i];
    const raw = -(/** @type {number} */ (scores.difference?.[i]));
    marks.push({
      x: xOf(i), y: sd(d),
      text: `${atMost(axis, i, write)} · original minus current ${signed(raw)}${finite(s) ? ` ± ${small(s)}` : ""} · `
        + `${d > 0 ? PREFERS.edit : d < 0 ? PREFERS.fit : "no difference"}`,
    });
  }
  if (!thumb) {
    const a = weighted(scores.brier_a, axis.weight);
    const b = weighted(scores.brier_b, axis.weight);
    const yTop = fromZero(axis.index.flatMap((i) => [a(i), b(i)]).filter(finite));
    const st = linear(yTop[0], yTop[1], top.bottom, top.top);
    if (count) {
      for (const i of axis.index) {
        const [va, vb, x] = [a(i), b(i), xOf(i)];
        if (va !== null) parts.edited.push(bar(x - half, x, st(0), st(va)));
        if (vb !== null) parts["original-interval"].push(bar(x, x + half, st(0), st(vb)));
      }
    } else {
      const [da, db] = [curvePath(axis.index, xOf, a, st, top), curvePath(axis.index, xOf, b, st, top)];
      if (da) parts.line.push(da);
      if (db) parts.original.push(db);
    }
    for (const [values, model] of /** @type {const} */ ([[scores.brier_a, "edited"], [scores.brier_b, "fitted"]])) {
      for (const i of axis.index) {
        const v = values?.[i];
        const y = weighted(values, axis.weight)(i);
        if (finite(v) && y !== null) marks.push({ x: xOf(i), y: st(y), text: named(true, model, `${atMost(axis, i, write)} · Brier score ${small(v)}`) });
      }
    }
    for (const [x, text] of xTicks(axis, domain, sx)) {
      if (!count) parts.grid.push(vline(x, top.top, top.bottom), vline(x, bottom.top, bottom.bottom));
      labels.push({ x, y: bottom.bottom + 16, text, anchor: "middle" });
    }
    for (const [panel, scale, range] of /** @type {const} */ ([[top, st, yTop], [bottom, sd, yDiff]])) {
      for (const [y, text] of yTicks(range, scale)) {
        parts.grid.push(hline(panel.left, panel.right, y));
        labels.push({ x: panel.left - 6, y: y + 4, text, anchor: "end" });
      }
    }
    labels.push({ x: (rect.left + rect.right) / 2, y: bottom.bottom + 36, text: xTitle(axis), anchor: "middle", axis: true });
    labels.push({ x: 8, y: top.top - 14, text: yTitle(axis, "Brier score", "Brier score"), anchor: "start", axis: true });
    labels.push({ x: 8, y: bottom.top - 14, text: yTitle(axis, "Original minus current", "Original minus current"), anchor: "start", axis: true });
    labels.push({ x: bottom.left + 6, y: bottom.top + 14, text: PREFERS.edit, anchor: "start" });
    labels.push({ x: bottom.left + 6, y: bottom.bottom - 6, text: PREFERS.fit, anchor: "start" });
  }
  const label = thumb || !placed || !whole || count ? null : bandLabel(bottom, whole.upper, whole.lower, marks);
  return finish(box, parts, labels, marks, null, label);
}

/** @param {number} v a difference, signed: "+0.003", "−0.002" */
const signed = (v) => (v > 0 ? `+${small(v)}` : v < 0 ? `−${small(-v)}` : "0");
