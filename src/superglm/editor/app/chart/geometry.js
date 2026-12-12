// @ts-check

import { niceStep, niceTicks } from "./fan.js";

const MAX_TICKS = 30;
const MAX_LABEL_WIDTH = 160;
const MIN_ANGLED_SLOT = 56;
const TICK_OFFSET = 18;
const TITLE_GAP = 18;
const OUTER_PAD = 12;
const ELLIPSIS = "…";

const GRAPHEME_SEGMENTER = typeof Intl.Segmenter === "function"
  ? new Intl.Segmenter(undefined, { granularity: "grapheme" })
  : null;

/**
 * @typedef {object} LabelMeasurement
 * @property {number} fullWidth
 * @property {readonly number[]} prefixWidths Width after each grapheme cluster.
 * @property {number} ellipsisWidth
 * @property {number} height
 */

/**
 * @template T
 * @typedef {object} CategoricalAxisOptions
 * @property {readonly T[]} values
 * @property {readonly string[]} labels
 * @property {readonly LabelMeasurement[]} measurements
 * @property {number} availableWidth
 * @property {number} svgHeight
 * @property {number} baseLeft Symmetric left/right edge inset used for label budgeting.
 * @property {number} baseBottom
 * @property {number} [titleHeight]
 * @property {readonly [number, number]} [domain] the x range the plot maps onto
 *   `availableWidth`, padding included; by default the labelled ticks span it
 */

/**
 * @template T
 * @typedef {object} CategoricalAxisTick
 * @property {number} index
 * @property {T} value
 * @property {string} fullLabel
 * @property {string} displayLabel
 * @property {0|-45} angle
 * @property {"middle"|"end"} anchor
 * @property {number} width
 * @property {number} height
 */

/**
 * @template T
 * @typedef {object} CategoricalAxisPlan
 * @property {readonly CategoricalAxisTick<T>[]} ticks
 * @property {number} bottom
 * @property {number} axisY
 * @property {number} titleY
 * @property {number} titleHeight
 * @property {number} maxLabelHeight
 * @property {number} labelsBottom where the tick labels end, above the title row
 * @property {number} labelBudget
 */

/**
 * Split a label into the same grapheme clusters used by measurement and truncation.
 *
 * @param {string} label
 * @returns {string[]}
 */
export function splitLabelGraphemes(label) {
  if (typeof label !== "string") throw new TypeError("label must be a string");
  if (!GRAPHEME_SEGMENTER) return Array.from(label);
  return Array.from(GRAPHEME_SEGMENTER.segment(label), (part) => part.segment);
}

/**
 * At most `maximum` indices one whole step apart, keeping both edges.
 *
 * A labelled axis takes these rather than a rounded fractional step: 24
 * levels into 14 labels steps 1.77, which puts some labels on neighbouring
 * levels while the rest skip one, and the neighbours collide.
 * Here every gap is the step, except the last, which is wider: the last
 * multiple of the step gives way to the last index.
 *
 * @param {number} count
 * @param {number} maximum
 * @returns {number[]}
 */
export function strideIndices(count, maximum) {
  assertNonnegativeInteger("count", count);
  assertNonnegativeInteger("maximum", maximum);
  if (count === 0 || maximum === 0) return [];
  if (count <= maximum) return Array.from({ length: count }, (_, index) => index);
  if (maximum === 1) return [0];
  const step = Math.ceil((count - 1) / (maximum - 1));
  const indices = [];
  for (let index = 0; index < count; index += step) indices.push(index);
  indices[indices.length - 1] = count - 1;
  return indices;
}

/**
 * The levels a categorical axis labels, out of `count` in `availableWidth`:
 * one whole step apart, as many as the width and MAX_TICKS allow. The chart
 * measures only these, and planCategoricalAxis labels every one it is given.
 *
 * @param {number} count
 * @param {number} availableWidth
 * @returns {number[]}
 */
export function categoricalTickIndices(count, availableWidth) {
  assertPositiveFinite("availableWidth", availableWidth);
  const densityLimit = Math.max(2, Math.floor(availableWidth / MIN_ANGLED_SLOT) + 1);
  return strideIndices(count, Math.min(MAX_TICKS, densityLimit));
}

/** The drawing size for a chart that has no layout box: hidden, or a DOM without layout. */
export const FALLBACK_CHART_SIZE = Object.freeze({ width: 940, height: 520 });

/**
 * The size to draw a chart at, in CSS pixels: its own laid-out viewport, in
 * whole pixels, so one SVG unit is one pixel and nothing is scaled.
 *
 * @param {number} width The SVG viewport's width (`clientWidth`), 0 without layout.
 * @param {number} height The SVG viewport's height (`clientHeight`), 0 without layout.
 * @returns {{width:number, height:number}}
 */
export function chartSize(width, height) {
  if (!(width > 0 && height > 0)) return FALLBACK_CHART_SIZE;
  return { width: Math.round(width), height: Math.round(height) };
}

/**
 * Fit measured text to a pixel budget without changing the source label.
 *
 * @param {string} label
 * @param {LabelMeasurement} measurement
 * @param {number} budget
 * @returns {string}
 */
export function fitMeasuredLabel(label, measurement, budget) {
  const graphemes = validateMeasurement(label, measurement);
  assertNonnegativeFinite("budget", budget);
  if (measurement.fullWidth <= budget) return label;
  if (measurement.ellipsisWidth > budget) return "";

  // Search from the longest prefix because shaped-font widths need not be monotonic.
  for (let length = graphemes.length - 1; length >= 0; length -= 1) {
    const prefixWidth = length === 0 ? 0 : measurement.prefixWidths[length - 1];
    if (prefixWidth + measurement.ellipsisWidth <= budget) {
      return `${graphemes.slice(0, length).join("")}${ELLIPSIS}`;
    }
  }
  return "";
}

/**
 * Project an axis-aligned box after rotation.
 *
 * @param {number} width
 * @param {number} height
 * @param {number} degrees
 * @returns {{width:number, height:number}}
 */
export function rotatedExtent(width, height, degrees) {
  assertNonnegativeFinite("width", width);
  assertNonnegativeFinite("height", height);
  assertFinite("degrees", degrees);
  const radians = Math.abs(degrees) * Math.PI / 180;
  return {
    width: Math.abs(width * Math.cos(radians)) + Math.abs(height * Math.sin(radians)),
    height: Math.abs(width * Math.sin(radians)) + Math.abs(height * Math.cos(radians)),
  };
}

/**
 * Plan categorical ticks and the bottom gutter from measured, immutable labels.
 *
 * @template T
 * @param {CategoricalAxisOptions<T>} options
 * @returns {CategoricalAxisPlan<T>}
 */
export function planCategoricalAxis({
  values,
  labels,
  measurements,
  availableWidth,
  svgHeight,
  baseLeft,
  baseBottom,
  titleHeight = 14,
  domain = undefined,
}) {
  if (values.length !== labels.length || labels.length !== measurements.length) {
    throw new RangeError("values, labels, and measurements must have the same length");
  }
  assertPositiveFinite("availableWidth", availableWidth);
  assertPositiveFinite("svgHeight", svgHeight);
  assertNonnegativeFinite("baseLeft", baseLeft);
  assertNonnegativeFinite("baseBottom", baseBottom);
  assertNonnegativeFinite("titleHeight", titleHeight);
  if (baseBottom >= svgHeight) {
    throw new RangeError("baseBottom must be smaller than svgHeight");
  }
  measurements.forEach((measurement, index) => {
    validateMeasurement(labels[index], measurement);
  });

  const indices = categoricalTickIndices(labels.length, availableWidth);
  const slot = narrowestSlot(values, indices, availableWidth, domain);
  const horizontalBudget = Math.max(0, slot - 10);
  const maxMeasuredHeight = Math.max(0, ...indices.map((index) => measurements[index].height));
  const rotate = indices.some((index) => measurements[index].fullWidth > horizontalBudget);
  /** @type {0|-45} */
  const angle = rotate ? -45 : 0;
  const radians = Math.abs(angle) * Math.PI / 180;
  const projectedHeight = maxMeasuredHeight * Math.sin(radians);
  const cosine = Math.cos(radians);
  const angledEdgeBudget = rotate
    ? Math.max(0, (baseLeft - OUTER_PAD - projectedHeight) / cosine)
    : Number.POSITIVE_INFINITY;
  const angledSlotBudget = rotate
    ? Math.max(0, (slot - projectedHeight) / cosine)
    : Number.POSITIVE_INFINITY;
  const centeredEdgeBudget = Math.max(0, 2 * (baseLeft - OUTER_PAD));
  const labelBudget = Math.max(0, Math.min(
    MAX_LABEL_WIDTH,
    rotate ? angledEdgeBudget : centeredEdgeBudget,
    rotate ? angledSlotBudget : horizontalBudget,
  ));

  /** @type {CategoricalAxisTick<T>[]} */
  const ticks = indices.map((index) => {
    const fullLabel = labels[index];
    const measurement = measurements[index];
    const displayLabel = fitMeasuredLabel(fullLabel, measurement, labelBudget);
    const displayWidth = measuredDisplayWidth(fullLabel, displayLabel, measurement);
    const extent = rotatedExtent(displayWidth, measurement.height, angle);
    /** @type {"middle"|"end"} */
    const anchor = rotate ? "end" : "middle";
    return {
      index,
      value: values[index],
      fullLabel,
      displayLabel,
      angle,
      anchor,
      width: extent.width,
      height: extent.height,
    };
  });

  const maxLabelHeight = Math.max(0, ...ticks.map((tick) => tick.height));
  const requiredBottom = Math.ceil(
    TICK_OFFSET + maxLabelHeight + TITLE_GAP + titleHeight + OUTER_PAD,
  );
  const bottom = Math.max(baseBottom, requiredBottom);
  if (bottom >= svgHeight) {
    throw new RangeError("categorical axis content does not fit within svgHeight");
  }
  const axisY = svgHeight - bottom;
  const titleY = axisY + TICK_OFFSET + maxLabelHeight + TITLE_GAP;
  return {
    ticks,
    bottom,
    axisY,
    titleY,
    titleHeight,
    maxLabelHeight,
    labelsBottom: axisY + TICK_OFFSET + maxLabelHeight,
    labelBudget,
  };
}

/**
 * The width between the two closest labelled ticks, which every label must
 * fit. `domain` is the x range the plot maps onto `availableWidth`, padding
 * included; without one, or when the values are not all numbers (placed
 * evenly by index), the labelled ticks span `availableWidth`.
 * @param {readonly unknown[]} values
 * @param {readonly number[]} indices
 * @param {number} availableWidth
 * @param {readonly [number, number]} [domain]
 * @returns {number}
 */
function narrowestSlot(values, indices, availableWidth, domain) {
  if (indices.length < 2) return availableWidth;
  const numeric = indices.every((index) => typeof values[index] === "number"
    && Number.isFinite(values[index]));
  const position = (/** @type {number} */ k) =>
    numeric ? /** @type {number} */ (values[indices[k]]) : indices[k];
  const ticksSpan = position(indices.length - 1) - position(0);
  if (!(ticksSpan > 0)) return availableWidth / (indices.length - 1);
  const domainSpan = numeric && domain ? domain[1] - domain[0] : Number.NaN;
  const span = domainSpan > 0 ? domainSpan : ticksSpan;
  let gap = ticksSpan;
  for (let k = 1; k < indices.length; k += 1) gap = Math.min(gap, position(k) - position(k - 1));
  return availableWidth * gap / span;
}

/**
 * @param {string} fullLabel
 * @param {string} displayLabel
 * @param {LabelMeasurement} measurement
 * @returns {number}
 */
function measuredDisplayWidth(fullLabel, displayLabel, measurement) {
  if (displayLabel === fullLabel) return measurement.fullWidth;
  if (displayLabel === "") return 0;
  const hasEllipsis = displayLabel.endsWith(ELLIPSIS);
  const prefix = hasEllipsis ? displayLabel.slice(0, -ELLIPSIS.length) : displayLabel;
  const graphemeCount = splitLabelGraphemes(prefix).length;
  const prefixWidth = graphemeCount === 0 ? 0 : measurement.prefixWidths[graphemeCount - 1];
  return prefixWidth + (hasEllipsis ? measurement.ellipsisWidth : 0);
}

/**
 * @param {string} label
 * @param {LabelMeasurement} measurement
 * @returns {string[]}
 */
function validateMeasurement(label, measurement) {
  const graphemes = splitLabelGraphemes(label);
  assertNonnegativeFinite("measurement.fullWidth", measurement.fullWidth);
  assertNonnegativeFinite("measurement.ellipsisWidth", measurement.ellipsisWidth);
  assertNonnegativeFinite("measurement.height", measurement.height);
  if (!Array.isArray(measurement.prefixWidths)) {
    throw new TypeError("measurement.prefixWidths must be an array");
  }
  if (measurement.prefixWidths.length !== graphemes.length) {
    throw new RangeError("measurement.prefixWidths must contain one width per grapheme");
  }
  measurement.prefixWidths.forEach((width, index) => {
    assertNonnegativeFinite(`measurement.prefixWidths[${index}]`, width);
  });
  return graphemes;
}

/** @param {string} name @param {number} value */
function assertFinite(name, value) {
  if (!Number.isFinite(value)) throw new RangeError(`${name} must be finite`);
}

/** @param {string} name @param {number} value */
function assertNonnegativeFinite(name, value) {
  assertFinite(name, value);
  if (value < 0) throw new RangeError(`${name} must be nonnegative`);
}

/** @param {string} name @param {number} value */
function assertPositiveFinite(name, value) {
  assertFinite(name, value);
  if (value <= 0) throw new RangeError(`${name} must be positive`);
}

/** @param {string} name @param {number} value */
function assertNonnegativeInteger(name, value) {
  assertNonnegativeFinite(name, value);
  if (!Number.isInteger(value)) throw new RangeError(`${name} must be an integer`);
}

/**
 * The width an axis maps onto its pixels: its range, or 1e-12 when it has none. Drawing a value
 * and reading one back from the pointer both use it, so they are inverses at every scale.
 * @param {number} low @param {number} high
 */
export function axisSpan(low, high) {
  return high > low ? high - low : 1e-12;
}

/**
 * The y range a curve is drawn in: its own range with 12% padding each side. A
 * positive curve (every relativity, CV and overdispersion is one) is padded by at
 * least 0.05, 5% of no effect, and one that stays at zero or above is never padded
 * below zero, which no such value can reach. An additive curve, `positive` false,
 * is in its link's own units, so no fixed pad fits it: it is padded by its span
 * alone, at least a millionth of its size so rounding noise is not drawn as a
 * shape, and a flat one by 5% of its value (0.05 at zero). It can go below zero
 * and is padded there too.
 * @param {number} min @param {number} max @param {boolean} [positive]
 * @returns {[number, number]}
 */
export function paddedYRange(min, max, positive = true) {
  const span = (max - min) * 0.12;
  if (!positive) {
    const size = Math.max(Math.abs(min), Math.abs(max));
    const pad = span > 0 ? Math.max(span, 1e-6 * size) : 0.05 * size || 0.05;
    return [min - pad, max + pad];
  }
  const pad = Math.max(span, 0.05);
  return [min >= 0 ? Math.max(min - pad, 0) : min - pad, max + pad];
}

/**
 * Ticks at round values (steps of 1, 2 or 5 times a power of ten) inside
 * [min, max], about `n` of them. A degenerate range has its one value.
 * @param {number} min @param {number} max @param {number} n
 * @returns {number[]}
 */
export function roundTicks(min, max, n) {
  if (!Number.isFinite(min) || !Number.isFinite(max) || min === max) return [min || 0];
  return niceTicks(min, max, Math.max(n - 1, 1));
}

/** The step between `roundTicks`, though one tick or none falls in the range. @param {number} min @param {number} max @param {number} n */
export function roundStep(min, max, n) {
  return niceStep(min, max, Math.max(n - 1, 1));
}

/**
 * Where a curve over ascending `x` starts: at its first value, and again at each jump, so
 * that nothing joins the two sides of one.
 * @param {number[]} x @param {Array<{kind:string, at:number}>} [points]
 */
function curveStarts(x, points = []) {
  const jumps = points.filter(({ kind }) => kind === "jump").map(({ at }) => x.findIndex((v) => v >= at));
  return [0, ...jumps.filter((start) => start > 0).sort((a, b) => a - b)];
}

/**
 * A curve's path.
 * @param {number[]} x @param {number[]} y @param {(v:number) => number} sx @param {(v:number) => number} sy
 * @param {Array<{kind:string, at:number}>} [points] the term's jumps and kinks
 */
export function curveString(x, y, sx, sy, points) {
  const starts = new Set(curveStarts(x, points));
  return x.map((v, i) => `${starts.has(i) ? "M" : "L"} ${sx(v).toFixed(2)} ${sy(y[i]).toFixed(2)}`).join(" ");
}

/**
 * A band's path: along its top and back along its bottom, for each side of a jump.
 * @param {number[]} x @param {number[]} lower @param {number[]} upper
 * @param {(v:number) => number} sx @param {(v:number) => number} sy
 * @param {Array<{kind:string, at:number}>} [points] the term's jumps and kinks
 */
export function bandString(x, lower, upper, sx, sy, points) {
  return curveStarts(x, points).map((start, i, starts) => {
    /** @param {number[]} values */
    const side = (values) => values.slice(start, starts[i + 1]);
    const top = curveString(side(x), side(upper), sx, sy);
    const bottom = curveString(side(x).reverse(), side(lower).reverse(), sx, sy);
    return `${top} ${bottom.replace("M", "L")} Z`;
  }).join(" ");
}
