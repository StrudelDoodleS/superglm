// @ts-check
/**
 * The amount axis a panel or Explain payload sends, and the maps between an amount and its
 * coordinate on it. A "log10" axis places an amount at log10 of it, with `min` and `max` in
 * decades; a "linear" axis places it at itself. `clipped_below` says the server's cap on the
 * number of decades raised the lower end. Every function here is pure.
 */

import { niceTicks } from "./fan.js";
import { decadeLabel, decadeTicks } from "./ridges.js";

/**
 * @typedef {object} AmountAxis
 * @property {"log10" | "linear"} scale
 * @property {number} min the lower end, in decades on log10
 * @property {number} max the upper end, in decades on log10
 * @property {boolean} clipped_below whether the cap on decades raised the lower end
 */
/** @typedef {Pick<AmountAxis, "scale">} AxisScale */

const MINUS = "−";
const COMPACT = /** @type {const} */ ([
  [1e9, "bn"],
  [1e6, "m"],
  [1e3, "k"],
  [1, ""],
]);
// A step of exactly 10^-d gives d decimals, though its log10 may round a little above -d.
const STEP_SLACK = 1e-9;
// toFixed accepts at most 100 decimals; no amount axis needs more than this.
const MAX_DECIMALS = 20;

/**
 * An amount's coordinate on the axis; on log10 an amount of zero or less is at -Infinity.
 * @param {AxisScale} axis @param {number} y
 */
export function toAxis(axis, y) {
  if (axis.scale === "linear") return y;
  return y > 0 ? Math.log10(y) : Number.isNaN(y) ? Number.NaN : -Infinity;
}

/**
 * The amount at a coordinate on the axis.
 * @param {AxisScale} axis @param {number} t
 */
export function fromAxis(axis, t) {
  return axis.scale === "linear" ? t : 10 ** t;
}

/**
 * The coordinates to label, at least `minGap` pixels apart across a plot `plotWidth` wide: whole
 * decades on log10, steps of 1, 2 or 5 times a power of ten on linear.
 * @param {AmountAxis} axis @param {number} plotWidth @param {number} minGap
 * @returns {number[]}
 */
export function axisTicks(axis, plotWidth, minGap) {
  if (axis.scale === "log10") {
    return decadeTicks(axis, plotWidth, minGap);
  }
  return niceTicks(axis.min, axis.max, Math.max(1, Math.floor(plotWidth / minGap)));
}

/**
 * `value`, zero or more, in units of `divisor`: to the decimals that resolve `step`, trailing zeros
 * dropped, or without a step to three significant figures.
 * @param {number} value @param {number} divisor @param {number | undefined} step
 */
function digitsIn(value, divisor, step) {
  if (!(step !== undefined && step > 0 && Number.isFinite(step))) {
    return String(Number((value / divisor).toPrecision(3)));
  }
  const resolved = Math.ceil(-Math.log10(step / divisor) - STEP_SLACK);
  const text = (value / divisor).toFixed(Math.min(MAX_DECIMALS, Math.max(0, resolved)));
  return text.includes(".") ? text.replace(/\.?0+$/, "") : text;
}

/**
 * A tick's label: the decade's on log10. On linear the amount in billions (bn), millions (m),
 * thousands (k) or units, the largest in which it rounds to 1 or more, with a minus sign before
 * the unit. With `step`, the spacing of the ticks labelled, it keeps the decimals that tell
 * neighbouring ticks apart, so no two ticks `step` apart read alike; without it, three
 * significant figures. With `largest`, the largest |tick| on the axis, the unit is the one
 * `largest` takes, so every label on one axis is written in the same unit; zero is written alone.
 * @param {AmountAxis} axis @param {number} t @param {string | null} unit @param {number} [step]
 * @param {number} [largest]
 */
export function axisLabel(axis, t, unit, step, largest) {
  if (axis.scale === "log10") return decadeLabel(t, unit);
  const size = Math.abs(t);
  const [divisor, suffix] = compactOf(largest ?? size, step);
  const text = digitsIn(size, divisor, step);
  if (Number(text) === 0) return `${unit ?? ""}0`;
  return `${t < 0 ? MINUS : ""}${unit ?? ""}${text}${suffix}`;
}

/**
 * The largest of billions, millions, thousands and units in which `size` rounds to 1 or more.
 * @param {number} size @param {number | undefined} step
 * @returns {readonly [number, string]}
 */
function compactOf(size, step) {
  return COMPACT.find(([divisor]) => Number(digitsIn(size, divisor, step)) >= 1) ?? COMPACT[COMPACT.length - 1];
}

/**
 * The labels of an axis's ticks: on linear, each told the ticks' step and written in the unit
 * of the largest of them.
 * @param {AmountAxis} axis @param {readonly number[]} ticks @param {string | null} unit
 * @returns {string[]}
 */
export function axisLabels(axis, ticks, unit) {
  if (axis.scale === "log10") return ticks.map((t) => decadeLabel(t, unit));
  const step = ticks.length > 1 ? ticks[1] - ticks[0] : undefined;
  const largest = Math.max(0, ...ticks.map(Math.abs));
  return ticks.map((t) => axisLabel(axis, t, unit, step, largest));
}

/**
 * A round amount near `q`, the starting point of a line: the nearest decade on log10, `q` to one
 * significant figure on linear. It is NaN where `q` has none, a value that is not finite or, on
 * log10, not positive, so the caller keeps its own starting point.
 * @param {AmountAxis} axis @param {number} q
 */
export function roundedAmount(axis, q) {
  if (!Number.isFinite(q)) return Number.NaN;
  if (axis.scale === "log10") return q > 0 ? 10 ** Math.round(Math.log10(q)) : Number.NaN;
  return q === 0 ? 0 : Number(q.toPrecision(1));
}
