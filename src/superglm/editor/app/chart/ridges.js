// @ts-check
/**
 * Geometry of the distribution panel's ridges: one density per row on a shared amount axis,
 * log10 or linear, each scaled to its own peak, and the dot column beside them. Every function
 * here is pure; distribution_panel.js turns the numbers into SVG.
 */

import { withUnit } from "../format.js";

/** @typedef {import('../distribution/families.js').Law} Law */
/** @typedef {Pick<import('./amount_axis.js').AmountAxis, "min" | "max">} AmountAxis */
/** @typedef {[number, number]} RidgePoint  [the amount's axis coordinate, y] */

/**
 * @typedef {object} RidgeLayout
 * @property {number} width
 * @property {number} left  the plot's left edge, after the row labels
 * @property {number} right  the plot's right edge
 * @property {number} top
 * @property {number} row  the vertical step between ridges
 * @property {number} height  a ridge's peak height; taller than `row`, so ridges overlap
 * @property {(i: number) => number} baseOf  the baseline of ridge `i`
 * @property {number} axisY  the amount axis' label line
 * @property {number} total  the SVG's height
 * @property {number} dotLeft  the dot column's left end
 * @property {number} dotRight  its right end
 * @property {number} readoutRight  the right edge of the readouts
 */

const TOP = 38;
const ROW = 36;
const RIDGE_HEIGHT = 58;
const BASE_OFFSET = 16;
const AXIS_GAP = 18;
const BELOW_AXIS = 32;
// The right-hand columns: the dots, then the readouts right-aligned to the edge.
const DOT_WIDTH = 64;
const DOTS_FROM_RIGHT = 132;
const READOUT_INSET = 8;
// Room for the amount axis's last label and the dot column's first, "1 in 10k" centred on its left end.
const PLOT_TO_DOTS = 48;
export const RIDGE_SAMPLES = 180;

/**
 * @param {number} width  the SVG's width in pixels
 * @param {number} rows
 * @param {number} [labelWidth]  room for the row labels left of the plot
 * @returns {RidgeLayout}
 */
export function ridgeLayout(width, rows, labelWidth = 46) {
  const dotLeft = width - DOTS_FROM_RIGHT;
  /** @param {number} i */
  const baseOf = (i) => TOP + (i + 1) * ROW + BASE_OFFSET;
  const axisY = baseOf(Math.max(rows, 1) - 1) + AXIS_GAP;
  return {
    width,
    left: labelWidth,
    right: dotLeft - PLOT_TO_DOTS,
    top: TOP,
    row: ROW,
    height: RIDGE_HEIGHT,
    baseOf,
    axisY,
    total: axisY + BELOW_AXIS,
    dotLeft,
    dotRight: dotLeft + DOT_WIDTH,
    readoutRight: width - READOUT_INSET,
  };
}

/**
 * The x of an axis coordinate on the plot, and its inverse.
 * @param {AmountAxis} axis @param {RidgeLayout} layout
 */
export function amountScale(axis, layout) {
  const span = axis.max - axis.min;
  const px = layout.right - layout.left;
  return {
    /** @param {number} l */
    x: (l) => layout.left + ((l - axis.min) / span) * px,
    /** @param {number} x */
    l: (x) => axis.min + ((x - layout.left) / px) * span,
  };
}

/**
 * One ridge, sampled across the axis. Heights are the density of the axis coordinate (log10 Y,
 * or Y on a linear axis) relative to its largest sample, so every ridge peaks at the layout's
 * height.
 * @param {Law} law @param {AmountAxis} axis
 * @param {RidgeLayout} layout @param {number} index the ridge's row
 * @param {number} [samples]
 * @returns {{points: RidgePoint[], yAt: (l: number) => number}}
 */
export function ridgeShape(law, axis, layout, index, samples = RIDGE_SAMPLES) {
  const { min: lo, max: hi } = axis;
  const ls = Array.from({ length: samples + 1 }, (_, j) => lo + ((hi - lo) * j) / samples);
  const densities = ls.map((l) => law.log10Density(l));
  const peak = Math.max(...densities);
  const base = layout.baseOf(index);
  /** @param {number} l */
  const yAt = (l) => base - layout.height * 10 ** (law.log10Density(l) - peak);
  /** @type {RidgePoint[]} */
  const points = ls.map((l, j) => [l, base - layout.height * 10 ** (densities[j] - peak)]);
  return { points, yAt };
}

/**
 * The x of a value on the dot column, clamped to the column, so a value never saturates a bar and
 * a tiny one still shows. The column's scale is log10, where a value that is not positive sits at
 * its left end, or with `linear` the value itself, where one that is not a number does.
 * @param {number} value @param {[number, number]} domain the column's ends, in log10 or in the value
 * @param {number} x0 @param {number} x1 @param {boolean} [linear]
 */
export function dotPosition(value, domain, x0, x1, linear = false) {
  if (linear ? Number.isNaN(value) : !(value > 0)) return x0;
  const f = ((linear ? value : Math.log10(value)) - domain[0]) / (domain[1] - domain[0]);
  return x0 + Math.min(1, Math.max(0, f)) * (x1 - x0);
}

/**
 * The whole decades on the axis to label, every `stride`-th counted down from the top one, with
 * the stride the smallest that keeps neighbouring labels `minGap` pixels apart.
 * @param {AmountAxis} axis its ends in decades @param {number} plotWidth @param {number} minGap
 * @returns {number[]}
 */
export function decadeTicks(axis, plotWidth, minGap) {
  const first = Math.ceil(axis.min);
  const last = Math.floor(axis.max);
  const perDecade = plotWidth / (axis.max - axis.min);
  const stride = Math.max(1, Math.ceil(minGap / perDecade));
  const ticks = [];
  for (let d = first; d <= last; d += 1) if ((last - d) % stride === 0) ticks.push(d);
  return ticks;
}

const SUPERSCRIPT = /** @type {Record<string, string>} */ ({
  "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴",
  5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹",
});

/** 10^e written out, as "10⁻³⁰". @param {number} e */
export const powerOfTen = (e) => `10${[...String(e)].map((c) => SUPERSCRIPT[c]).join("")}`;

/**
 * A decade 10^e as an axis label: 1k, 10m and 1bn above a thousand, decimals down to 0.001, and a
 * power of ten below that.
 * @param {number} e @param {string | null} unit
 */
export function decadeLabel(e, unit) {
  if (e >= 9) return withUnit(`${10 ** (e - 9)}bn`, unit);
  if (e >= 6) return withUnit(`${10 ** (e - 6)}m`, unit);
  if (e >= 3) return withUnit(`${10 ** (e - 3)}k`, unit);
  if (e >= -3) return withUnit((10 ** e).toFixed(Math.max(0, -e)), unit);
  return withUnit(powerOfTen(e), unit);
}
