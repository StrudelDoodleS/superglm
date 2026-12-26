// @ts-check
/**
 * An interaction's view: its own curves, one per band, and under them the gap strip, each band
 * against the reference band, on one x axis. It is looked at, never edited: the chart's gestures
 * pan and zoom it through `svg._scale`, which describes the curves' panel, and nothing selects
 * on it; the readout follows the pointer (`readoutAt`, drawn by chart.js's tooltip). Also the
 * slices a term's reaching rules hold, drawn thin behind the term's curve.
 */

import { fmt, fmtAdded } from "../format.js";
import { isAdditive, noEffect } from "./display.js";
import { axisSpan, categoricalTickIndices, chartSize, curveString, paddedYRange, roundTicks } from "./geometry.js";
import { el, line, patchChildren, setAttributes, text } from "./svg.js";

/** @typedef {import('../api/contracts.js').InteractionView} InteractionView */
/** @typedef {import('../api/contracts.js').ReachedSlices} ReachedSlices */
/** @typedef {{xMin:number, xMax:number, yMin:number, yMax:number}} Zoom */

const MARGIN = Object.freeze({ left: 58, right: 46, top: 30, bottom: 44 });
// The curves take this share of the plot's height, and the strip the rest below a gutter.
const CURVES_SHARE = 0.64;
const GUTTER = 34;
// Five colours, each solid and then dashed, before a band's mark repeats.
const BAND_COLOURS = 5;
// Leave space for both panels even on a short chart with hundreds of levels.
const MAX_KEY_ROWS = 4;

/** A band as a legend reads it: a number's slice to its figures, a level as it is. @param {string|number} band */
export function bandText(band) {
  return typeof band === "number" ? fmt(band) : String(band);
}

/** Each band's colour and dash, as data attributes the stylesheet reads. @param {number} index */
function bandMark(index) {
  return { "data-band": String(index % BAND_COLOURS), "data-band-dash": String(Math.floor(index / BAND_COLOURS) % 2) };
}

/**
 * The lowest and highest of `rows`, a row at a time: one spread of a large grid's every value
 * overflows the stack.
 * @param {number[][]} rows @returns {[number, number]}
 */
export function extremes(rows) {
  let low = Infinity;
  let high = -Infinity;
  for (const row of rows) {
    low = Math.min(low, ...row);
    high = Math.max(high, ...row);
  }
  return [low, high];
}

/**
 * Where everything goes: the curves' panel from `top`, the strip below, both over one x range, a
 * zoom moving x and the curves' y.
 * @param {InteractionView} view @param {{width:number, height:number}} size @param {Zoom|null} zoom
 * @param {number} top
 */
function interactionLayout(view, { width, height }, zoom, top) {
  const positive = !isAdditive(view.display);
  const innerW = width - MARGIN.left - MARGIN.right;
  const plotH = height - top - MARGIN.bottom - GUTTER;
  const curvesH = Math.round(plotH * CURVES_SHARE);
  const [baseXMin, baseXMax] = view.levels ? [-0.5, view.levels.length - 0.5] : extremes([view.x]);
  const [baseYMin, baseYMax] = paddedYRange(...extremes(view.series), positive);
  const [gapMin, gapMax] = paddedYRange(
    ...extremes([[noEffect(view.display)], ...view.gap.flatMap((row) => (row ? [row] : []))]), positive
  );
  return {
    innerW,
    xMin: zoom ? zoom.xMin : baseXMin,
    xMax: zoom ? zoom.xMax : baseXMax,
    baseXMin, baseXMax, baseYMin, baseYMax,
    curves: { top, height: curvesH, yMin: zoom ? zoom.yMin : baseYMin, yMax: zoom ? zoom.yMax : baseYMax },
    strip: { top: top + curvesH + GUTTER, height: plotH - curvesH, yMin: gapMin, yMax: gapMax }
  };
}

/**
 * What the readout says at the `i`th point along the axis: where it is, then each band's value
 * and its gap against the reference band.
 * @param {InteractionView} view @param {number} i
 */
function readoutLines(view, i) {
  const format = isAdditive(view.display) ? fmtAdded : fmt;
  const at = view.levels ? view.levels[i] : `${view.x_label} ${fmt(view.x[i])}`;
  return [at, ...view.bands.map((band, b) => {
    const gap = view.gap[b];
    const said = gap ? `gap ${format(gap[i])}` : "the gap is against this";
    return `${view.band_label} ${bandText(band)}: ${format(view.series[b][i])} · ${said}`;
  })];
}

/**
 * Draw `view` into the chart, patching what changed, and leave the scale the gestures read.
 * @param {InteractionView} view
 * @param {{svg:SVGSVGElement & Record<string, any>, selectionMenu?:HTMLElement|null, zoom:Zoom|null}} context
 */
export function drawInteractionChart(view, { svg, selectionMenu = null, zoom }) {
  const { width, height } = chartSize(svg.clientWidth, svg.clientHeight);
  setAttributes(svg, { viewBox: `0 0 ${width} ${height}` });
  const labels = view.bands.map((band) => (band === view.reference ? `${bandText(band)} (gap against this)` : bandText(band)));
  const key = keyItems(view.band_label, labels, MARGIN.left, width - MARGIN.right);
  const layout = interactionLayout(view, { width, height }, zoom, MARGIN.top + 14 * key[key.length - 1].row);
  const { innerW, xMin, xMax, curves, strip } = layout;
  const sx = (/** @type {number} */ v) => MARGIN.left + ((v - xMin) / axisSpan(xMin, xMax)) * innerW;
  /** @param {{top:number, height:number, yMin:number, yMax:number}} panel */
  const yOf = (panel) => (/** @type {number} */ v) => panel.top + panel.height - ((v - panel.yMin) / axisSpan(panel.yMin, panel.yMax)) * panel.height;
  const syCurves = yOf(curves);
  const syStrip = yOf(strip);
  const format = isAdditive(view.display) ? fmtAdded : fmt;
  const scene = el("svg", {});
  const defs = scene.appendChild(el("defs", {}));
  const panels = [
    { id: "plotClip", panel: curves, sy: syCurves, ticks: Math.max(4, Math.round(curves.height / 50)) },
    { id: "stripClip", panel: strip, sy: syStrip, ticks: 4 }
  ];
  for (const { id, panel, sy, ticks } of panels) {
    const clip = defs.appendChild(el("clipPath", { id }));
    clip.appendChild(el("rect", { x: MARGIN.left, y: panel.top, width: innerW, height: panel.height }));
    const group = scene.appendChild(el("g", { class: "y-ticks" }));
    for (const tick of roundTicks(panel.yMin, panel.yMax, ticks)) {
      line(group, MARGIN.left, sy(tick), MARGIN.left + innerW, sy(tick), "grid");
      text(group, MARGIN.left - 8, sy(tick) + 4, format(tick), "tick-label", "end");
    }
    const none = Math.min(Math.max(noEffect(view.display), panel.yMin), panel.yMax);
    line(scene, MARGIN.left, sy(none), MARGIN.left + innerW, sy(none), "zero");
  }
  const axisY = strip.top + strip.height;
  line(scene, MARGIN.left, axisY, MARGIN.left + innerW, axisY, "axis");
  drawXTicks(scene, view, sx, xMin, xMax, innerW, axisY);
  text(scene, MARGIN.left + innerW / 2, height - 8, view.x_label, "label x-axis-title", "middle");
  const yLabel = text(scene, 14, curves.top + curves.height / 2, view.y_label, "label", "middle");
  yLabel.setAttribute("transform", `rotate(-90 14 ${curves.top + curves.height / 2})`);
  const said = view.y_label.charAt(0).toUpperCase() + view.y_label.slice(1);
  text(scene, MARGIN.left, strip.top - 8, `Gap: ${said} against ${view.band_label} ${bandText(view.reference)}`, "label interaction-strip-title", "start");
  const curvesLayer = scene.appendChild(el("g", { class: "interaction-curves", "clip-path": "url(#plotClip)" }));
  const stripLayer = scene.appendChild(el("g", { class: "interaction-gaps", "clip-path": "url(#stripClip)" }));
  view.series.forEach((row, b) => drawBand(curvesLayer, view, row, b, sx, syCurves));
  view.gap.forEach((row, b) => { if (row) drawBand(stripLayer, view, row, b, sx, syStrip); });
  drawBandKey(scene, key, 14);
  patchChildren(svg, scene);
  svg._knotFrame = null;
  svg._ruleFrame = null;
  svg._selectionView = null;
  svg._scale = {
    sx, sy: syCurves, xMin, xMax, yMin: curves.yMin, yMax: curves.yMax,
    baseXMin: layout.baseXMin, baseXMax: layout.baseXMax, baseYMin: layout.baseYMin, baseYMax: layout.baseYMax,
    margin: { ...MARGIN, top: curves.top }, innerW, innerH: curves.height, bottom: axisY
  };
  if (selectionMenu) selectionMenu.hidden = true;
}

/**
 * One band's line; over levels, also a dot at each.
 * @param {Element} layer @param {InteractionView} view @param {number[]} row @param {number} b
 * @param {(v:number)=>number} sx @param {(v:number)=>number} sy
 */
function drawBand(layer, view, row, b, sx, sy) {
  layer.appendChild(el("path", { d: curveString(view.x, row, sx, sy), class: "band-line", ...bandMark(b) }));
  if (!view.levels) return;
  for (let i = 0; i < row.length; i++) {
    layer.appendChild(el("circle", { cx: sx(view.x[i]), cy: sy(row[i]), r: 3.2, class: "band-dot", ...bandMark(b) }));
  }
}

/**
 * The x ticks under the strip: round values, or the levels, thinned to the width.
 * @param {Element} scene @param {InteractionView} view @param {(v:number)=>number} sx
 * @param {number} xMin @param {number} xMax @param {number} innerW @param {number} axisY
 */
function drawXTicks(scene, view, sx, xMin, xMax, innerW, axisY) {
  const group = scene.appendChild(el("g", { class: "x-ticks" }));
  const levels = view.levels;
  const shown = levels
    ? view.x.filter((v) => v >= xMin && v <= xMax)
    : roundTicks(xMin, xMax, Math.max(3, Math.round(innerW / 130)));
  const kept = levels ? categoricalTickIndices(shown.length, innerW).map((i) => shown[i]) : shown;
  for (const value of kept) {
    line(group, sx(value), axisY, sx(value), axisY + 5, "tick");
    text(group, sx(value), axisY + 18, levels ? levels[value] : fmt(value), "tick-label x-tick-label", "middle");
  }
}

/**
 * A key's places, wrapped onto rows between `left` and `right`: what it is keyed by, then each
 * band's mark and label.
 * @param {string} said @param {string[]} labels @param {number} left @param {number} right
 */
function keyItems(said, labels, left, right) {
  /** @type {{label:string, x:number, row:number}[]} */
  const items = [];
  let [x, row] = [left, 0];
  for (const [n, label] of [said, ...labels].entries()) {
    const width = (n ? 30 : 8) + label.length * 5.6;
    if (x + width > right && x > left) [x, row] = [left, row + 1];
    if (row === MAX_KEY_ROWS) {
      const count = labels.length - n + 1;
      items.push({ label: `${count} more band${count === 1 ? "" : "s"}`, x: left, row });
      break;
    }
    items.push({ label, x, row });
    x += width;
  }
  return items;
}

/**
 * Draw a key's places (`keyItems`), its first row at `y`, the bands' marks counted from `first`.
 * @param {Element} scene @param {{label:string, x:number, row:number}[]} items @param {number} y
 * @param {number} [first]
 */
function drawBandKey(scene, items, y, first = 0) {
  items.forEach(({ label, x, row }, n) => {
    const at = y + 14 * row;
    const mark = n > 0 && row < MAX_KEY_ROWS;
    if (mark) scene.appendChild(el("line", { x1: x, y1: at, x2: x + 16, y2: at, class: "band-line", ...bandMark(first + n - 1) }));
    text(scene, mark ? x + 20 : x, at + 4, label, "legend", "start");
  });
}

/**
 * What the readout shows at `pointerX`: a guide at the nearest point and the values there, as
 * many as the plot's height holds; null where that point is outside the plot, as under a zoom.
 * @param {InteractionView} view @param {Record<string, any>} scale the chart's `svg._scale`
 * @param {number|null} pointerX
 */
export function readoutAt(view, scale, pointerX) {
  const { sx, margin, innerW, bottom } = scale;
  if (pointerX === null) return null;
  let i = 0;
  for (let j = 1; j < view.x.length; j++) if (Math.abs(sx(view.x[j]) - pointerX) < Math.abs(sx(view.x[i]) - pointerX)) i = j;
  const x = sx(view.x[i]);
  if (x < margin.left || x > margin.left + innerW) return null;
  const lines = readoutLines(view, i);
  const room = Math.max(2, Math.floor((bottom - margin.top - 20) / 16));
  const kept = lines.length > room ? [...lines.slice(0, room - 1), `${lines.length - room + 1} more bands`] : lines;
  return { i, x, top: margin.top, bottom, lines: kept };
}

/**
 * All partners share the same space. When their keys together would overflow,
 * show a count per partner and use the final row to count any remaining partners.
 * @param {ReachedSlices[]} reached @param {number} left @param {number} right
 */
export function reachedKeyLayout(reached, left, right) {
  const keys = [];
  let rows = 0;
  for (const { partner, bands } of reached) {
    const items = keyItems(`With ${partner}:`, bands.map(bandText), left, right);
    rows += items[items.length - 1].row + 1;
    if (rows > MAX_KEY_ROWS + 1) {
      const labels = reached.slice(0, MAX_KEY_ROWS).map(({ partner, bands }) =>
        `With ${partner}: ${bands.length} band${bands.length === 1 ? "" : "s"}`);
      const rest = reached.length - labels.length;
      if (rest) labels.push(`${rest} more partner${rest === 1 ? "" : "s"}`);
      return { rows: labels.length, keys: labels.map(label => [{ label, x: left, row: 0 }]) };
    }
    keys.push(items);
  }
  return { rows, keys };
}

/**
 * The slices a term's reaching rules hold, thin behind its curve, and a key per partner above
 * the plot: "With Area:", then each band beside its slice's mark, wrapped to the width. The marks
 * run on across the partners, so no two slices share one until ten are drawn.
 * @param {Element} scene @param {ReachedSlices[]} reached @param {number[]} x
 * @param {(v:number)=>number} sx @param {(v:number)=>number} sy @param {ReturnType<typeof reachedKeyLayout>} key
 */
export function drawReached(scene, reached, x, sx, sy, key) {
  const layer = scene.appendChild(el("g", { class: "reached-layer", "clip-path": "url(#plotClip)" }));
  let [first, row] = [0, 0];
  reached.forEach(({ bands, series }, n) => {
    series.forEach((values, b) => {
      layer.appendChild(el("path", { d: curveString(x, values, sx, sy), class: "reached-line", ...bandMark(first + b) }));
    });
    const items = key.keys[n];
    if (items) {
      drawBandKey(scene, items, 27 + 14 * row, first);
      row += items[items.length - 1].row + 1;
    }
    first += bands.length;
  });
}
