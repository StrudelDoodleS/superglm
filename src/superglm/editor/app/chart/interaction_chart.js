// @ts-check
/**
 * An interaction's view: its own curves, one per band, and under them the gap strip, each band
 * against the reference band, on one x axis. It is looked at, never edited: the chart's gestures
 * pan and zoom it through `svg._scale`, which describes the curves' panel, and nothing selects
 * on it. Also the slices a term's reaching rules hold, drawn thin behind the term's curve.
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

/** A band as a legend reads it: a number's slice to its figures, a level as it is. @param {string|number} band */
export function bandText(band) {
  return typeof band === "number" ? fmt(band) : String(band);
}

/** Each band's colour and dash, as data attributes the stylesheet reads. @param {number} index */
function bandMark(index) {
  return { "data-band": String(index % BAND_COLOURS), "data-band-dash": String(Math.floor(index / BAND_COLOURS) % 2) };
}

/**
 * Where everything goes: the curves' panel above, the strip below, both over one x range, a
 * zoom moving x and the curves' y.
 * @param {InteractionView} view @param {{width:number, height:number}} size @param {Zoom|null} zoom
 */
export function interactionLayout(view, { width, height }, zoom) {
  const positive = !isAdditive(view.display);
  const innerW = width - MARGIN.left - MARGIN.right;
  const plotH = height - MARGIN.top - MARGIN.bottom - GUTTER;
  const curvesH = Math.round(plotH * CURVES_SHARE);
  const [baseXMin, baseXMax] = view.levels
    ? [-0.5, view.levels.length - 0.5]
    : [Math.min(...view.x), Math.max(...view.x)];
  const [baseYMin, baseYMax] = paddedYRange(Math.min(...view.series.flat()), Math.max(...view.series.flat()), positive);
  const gaps = view.gap.flatMap((row) => row ?? []);
  const [gapMin, gapMax] = paddedYRange(
    Math.min(noEffect(view.display), ...gaps), Math.max(noEffect(view.display), ...gaps), positive
  );
  return {
    innerW,
    xMin: zoom ? zoom.xMin : baseXMin,
    xMax: zoom ? zoom.xMax : baseXMax,
    baseXMin, baseXMax, baseYMin, baseYMax,
    curves: { top: MARGIN.top, height: curvesH, yMin: zoom ? zoom.yMin : baseYMin, yMax: zoom ? zoom.yMax : baseYMax },
    strip: { top: MARGIN.top + curvesH + GUTTER, height: plotH - curvesH, yMin: gapMin, yMax: gapMax }
  };
}

/**
 * What the readout says at the `i`th point along the axis: where it is, then each band's value
 * and its gap against the reference band.
 * @param {InteractionView} view @param {number} i
 */
export function readoutLines(view, i) {
  const format = isAdditive(view.display) ? fmtAdded : fmt;
  const at = view.levels ? view.levels[i] : `${view.x_label} ${fmt(view.x[i])}`;
  return [at, ...view.bands.map((band, b) => {
    const gap = view.gap[b];
    const said = gap ? `gap ${format(gap[i])}` : "reference";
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
  const layout = interactionLayout(view, { width, height }, zoom);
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
    { id: "plotClip", panel: curves, sy: syCurves, ticks: Math.max(3, Math.round(curves.height / 70)) },
    { id: "stripClip", panel: strip, sy: syStrip, ticks: 3 }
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
  drawBandKey(scene, view.band_label, view.bands, view.reference, width - MARGIN.right, 14);
  patchChildren(svg, scene);
  svg._anchorMarks = null;
  svg._knotFrame = null;
  svg._pickBounds = null;
  svg._selectionView = null;
  svg._interactionView = { view, sx, sy: syCurves, top: curves.top, bottom: axisY };
  svg._scale = {
    sx, sy: syCurves, xMin, xMax, yMin: curves.yMin, yMax: curves.yMax,
    baseXMin: layout.baseXMin, baseXMax: layout.baseXMax, baseYMin: layout.baseYMin, baseYMax: layout.baseYMax,
    margin: { ...MARGIN, top: curves.top }, innerW, innerH: curves.height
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
 * A key ending at `right`: what it is keyed by, then each band's mark and label, the marks
 * counted from `first`.
 * @param {Element} scene @param {string} said @param {(string|number)[]} bands
 * @param {string|number|null} reference @param {number} right @param {number} y @param {number} [first]
 */
function drawBandKey(scene, said, bands, reference, right, y, first = 0) {
  const labels = bands.map((band) => (band === reference ? `${bandText(band)} (reference)` : bandText(band)));
  const widths = labels.map((label) => 30 + label.length * 5.6);
  let x = right - widths.reduce((total, w) => total + w, 0) - said.length * 5.6;
  text(scene, x, y + 4, said, "legend", "start");
  x += said.length * 5.6 + 8;
  labels.forEach((label, b) => {
    scene.appendChild(el("line", { x1: x, y1: y, x2: x + 16, y2: y, class: "band-line", ...bandMark(first + b) }));
    text(scene, x + 20, y + 4, label, "legend", "start");
    x += widths[b];
  });
}

/**
 * The readout follows the pointer along the axis: a guide at the nearest point and the values
 * there. Bound once; it reads the view the chart drew last, and a term's chart has none.
 * @param {SVGSVGElement & Record<string, any>} svg
 */
export function bindInteractionReadout(svg) {
  svg.addEventListener("pointermove", (event) => {
    const drawn = svg._interactionView;
    if (!drawn || event.buttons) return hideReadout(svg);
    const matrix = svg.getScreenCTM();
    if (!matrix) return;
    const at = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse());
    const { view, sx } = drawn;
    let i = 0;
    for (let j = 1; j < view.x.length; j++) if (Math.abs(sx(view.x[j]) - at.x) < Math.abs(sx(view.x[i]) - at.x)) i = j;
    if (svg.querySelector(":scope > .interaction-readout")?.getAttribute("data-index") === String(i)) return;
    showReadout(svg, drawn, i);
  });
  svg.addEventListener("pointerleave", () => hideReadout(svg));
}

/** @param {SVGSVGElement & Record<string, any>} svg @param {any} drawn @param {number} i */
function showReadout(svg, drawn, i) {
  hideReadout(svg);
  const lines = readoutLines(drawn.view, i);
  const guideX = drawn.sx(drawn.view.x[i]);
  const width = Math.min(Math.max(...lines.map((l) => l.length)) * 6.6 + 18, 300);
  const height = 12 + lines.length * 16;
  const { width: svgWidth } = svg.viewBox.baseVal;
  const x = guideX + 14 + width < svgWidth - 8 ? guideX + 14 : guideX - 14 - width;
  const group = el("g", { class: "interaction-readout point-tooltip", "data-index": String(i) });
  line(group, guideX, drawn.top, guideX, drawn.bottom, "interaction-guide");
  group.appendChild(el("rect", { x, y: drawn.top + 4, width, height, rx: 4, ry: 4 }));
  lines.forEach((value, n) => {
    text(group, x + 8, drawn.top + 22 + n * 16, value, n ? "point-tooltip-value" : "point-tooltip-label", "start");
  });
  svg.appendChild(group);
}

/** @param {SVGSVGElement} svg */
function hideReadout(svg) {
  svg.querySelector(":scope > .interaction-readout")?.remove();
}

/**
 * The slices a term's reaching rules hold, thin behind its curve, and one key line per
 * interaction above the plot: "With Area:", then each band beside its slice's mark. The marks run
 * on across the interactions, so no two slices share one until ten are drawn.
 * @param {Element} scene @param {ReachedSlices[]} reached @param {number[]} x
 * @param {(v:number)=>number} sx @param {(v:number)=>number} sy @param {{right:number, top:number}} key
 */
export function drawReached(scene, reached, x, sx, sy, key) {
  const layer = scene.appendChild(el("g", { class: "reached-layer", "clip-path": "url(#plotClip)" }));
  let first = 0;
  reached.forEach(({ partner, bands, series }, n) => {
    for (let b = 0; b < series.length; b++) {
      layer.appendChild(el("path", { d: curveString(x, series[b], sx, sy), class: "reached-line", ...bandMark(first + b) }));
    }
    drawBandKey(scene, `With ${partner}:`, bands, null, key.right, key.top + 14 * n, first);
    first += bands.length;
  });
}

/** The rows the key lines of `reached` take above a term's plot. @param {ReachedSlices[]|undefined} reached */
export function reachedRows(reached) {
  return 14 * (reached?.length ?? 0);
}
