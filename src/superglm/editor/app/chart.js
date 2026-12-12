import { isAdditive, noEffect, showsRelativity } from "./chart/display.js";
import { fmt, fmtAdded, fmtCount } from "./format.js";
import {
  anchorMarks,
  anchorMarksIn,
  createAnchorMarks,
  placeAnchorMarks,
  spanRange
} from "./chart/anchor_marks.js";
import { drawKnotBasis } from "./chart/basis_overlay.js";
import { NO_KNOT_GESTURE, drawKnotLayer, knotFrame } from "./chart/knot_marks.js";
import { drawPlaces, drawRules, ruleBrackets, stripHeight, withWaitingRules } from "./chart/rule_marks.js";
import { NO_SUBJECT, pickOf } from "./state/subject.js";
import { drawShapeOverlay } from "./chart/shape_overlay.js";
import { drawReached, extremes, reachedKeyRows, readoutAt } from "./chart/interaction_chart.js";
import {
  WAITING_BRACKET_ROW,
  drawPendingGroupBrackets,
  drawPendingGroupRings,
  drawPendingRanges,
  pendingGroupMarks,
  pendingUngroupMarks
} from "./chart/pending_overlay.js";
import {
  chartSize,
  categoricalTickIndices,
  axisSpan,
  bandString,
  curveString,
  paddedYRange,
  planCategoricalAxis,
  roundStep,
  roundTicks,
  splitLabelGraphemes
} from "./chart/geometry.js";
import { contributionX, levelPolyline, splineCurves } from "./chart/ordered_spline.js";
import { el, line, measureLabel, patchChildren, setAttributes, text } from "./chart/svg.js";
import { freeLevelLine, freeLevelMarks, waitingSpecials } from "./specials.js";
import { unsmoothedRange, unsmoothedRuns, unsmoothedSeries } from "./unsmoothed.js";

const CATEGORICAL_MEASUREMENT_CACHE_LIMIT = 256;
// A curve drawn with more points than this hides them until they are
// selected, hovered, or within the lens around the pointer.
const DENSE_POINT_COUNT = 40;
const LENS_HALF_WIDTH = 26;
// The x-axis title's own row, as planCategoricalAxis reserves it by default.
const AXIS_TITLE_HEIGHT = 14;
// Free levels' series, its diamonds, intervals and line, steps this far
// right of each level, in svg px, so its intervals stand beside the curve's
// rather than on them, each through its own marker.
const DODGE = 6;
const CATEGORICAL_FONT_PROPERTIES = Object.freeze([
  "font-family",
  "font-size",
  "font-size-adjust",
  "font-style",
  "font-weight",
  "font-stretch",
  "font-variant",
  "font-feature-settings",
  "font-variation-settings",
  "font-kerning",
  "font-optical-sizing",
  "font-synthesis",
  "letter-spacing",
  "word-spacing",
  "line-height",
  "text-transform",
  "text-rendering",
  "direction",
  "writing-mode"
]);
const categoricalMeasurementCaches = new WeakMap();

export function groupedTerms(terms) {
  const order = ["spline", "ordered categorical", "categorical", "polynomial", "numeric"];
  const groups = new Map();
  for (const name of Object.keys(terms)) {
    const group = terms[name].term_type || terms[name].kind || "other";
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(name);
  }
  const sorted = [];
  for (const group of order) {
    if (groups.has(group)) sorted.push([group, groups.get(group)]);
  }
  for (const [group, names] of groups.entries()) {
    if (!order.includes(group)) sorted.push([group, names]);
  }
  return sorted;
}

export function drawChart(term, selection, context) {
  // The Python state payload is authoritative; this module only turns the
  // current payload into SVG plus scale metadata used by interactions.js. It
  // draws the whole chart into a detached scene and patches the live chart to
  // match, so a frame costs the browser only what changed.
  const { svg } = context;
  const scene = el("svg", {});
  const visualMode = context.visualMode();
  svg._anchorMarks = null;
  svg._knotFrame = null;
  // Draw at the chart's own CSS-pixel size so nothing is scaled: text keeps
  // its nominal size and the plot fills its panel. A hidden chart, or a DOM
  // without layout, draws at the fallback size.
  const { width, height } = chartSize(svg.clientWidth, svg.clientHeight);
  setAttributes(svg, { viewBox: `0 0 ${width} ${height}` });
  const view = resolveDisplayTerm(
    term,
    context.groupDisplayMode ? context.groupDisplayMode() : "expanded"
  );
  const marked = withWaitingRules(term);
  const ruled = ruleBrackets(marked, view);
  // The slices a reaching rule holds sit on the term's own grid, which a collapsed display leaves.
  const reached = view.displayIsCollapsed ? [] : (term.reached ?? []);
  const reachedKey = { left: 58, right: width - 10, top: 27 };
  const keyRows = reachedKeyRows(reached, reachedKey.left, reachedKey.right);
  const baseMargin = { left: 58, right: 46, top: 28 + stripHeight(ruled) + 14 * keyRows, bottom: 52 };
  // A waiting group or ungroup is named on a bracket under the axis labels,
  // which takes a row of its own. The handles view draws neither groups nor
  // brackets.
  const drawsGroups = !(visualMode === "handles" && term.controls);
  const waitingGroups = drawsGroups ? pendingGroupMarks(term, view) : [];
  const waitingUngroups = drawsGroups ? pendingUngroupMarks(term, view) : [];
  const waitingBrackets = [...waitingUngroups, ...waitingGroups];
  const bracketRow = waitingBrackets.length ? WAITING_BRACKET_ROW : 0;
  const x = view.x;
  const y = view.y;
  const original = view.original_y;
  const previous = view.previous_y || null;
  const exposure = view.exposure || null;
  if (!y.length) {
    svg.replaceChildren();
    svg.dataset.axisMeasurementCount = "0";
    return;
  }

  const xDomain = view.x_domain || [Math.min(...x), Math.max(...x)];
  const baseXMin = xDomain[0];
  const baseXMax = xDomain[1];
  const zoom = context.zoomState()[context.selectedTerm()];
  const xMin = zoom ? zoom.xMin : baseXMin;
  const xMax = zoom ? zoom.xMax : baseXMax;
  const categoricalLayout = view.levels
    ? categoricalAxisLayout(
        svg,
        view,
        xMin,
        xMax,
        width - baseMargin.left - baseMargin.right,
        height,
        baseMargin,
        bracketRow
      )
    : null;
  if (!categoricalLayout) svg.dataset.axisMeasurementCount = "0";
  const margin = {
    ...baseMargin,
    bottom: categoricalLayout ? categoricalLayout.bottom : baseMargin.bottom
  };
  const innerW = width - margin.left - margin.right;
  const innerH = height - margin.top - margin.bottom;
  definePlotClip(scene, margin, innerW, innerH);
  // A level with no interval (a separated level's) has null ends.
  const ciValues = context.showCi() && view.ci_lower_y && view.ci_upper_y
    ? [...view.ci_lower_y, ...view.ci_upper_y].filter((value) => value !== null)
    : [];
  const controlValues = visualMode === "handles" && term.controls && term.controls.y
    ? term.controls.y
    : [];
  const buildProgress = context.buildProgress ? context.buildProgress() : null;
  const buildActive = visualMode === "handles" &&
    context.buildProgress &&
    buildProgress !== null;
  const buildEnvelope = buildActive ? buildContributionEnvelope(term) : [];
  const buildValues = buildEnvelope.flat();
  const previousValues = previous || [];
  // A grouped display never carries a spline: the tools are off for groups.
  const spline = view.displayIsCollapsed ? null : splineCurves(term);
  const splineValues = spline ? [...(spline.y || []), ...(spline.originalY || [])] : [];
  const reachedValues = buildActive || !reached.length ? [] : extremes(reached.flatMap((slices) => slices.series));
  const curveMin = Math.min(
    ...reachedValues,
    ...y,
    ...original,
    ...previousValues,
    ...ciValues,
    ...controlValues,
    ...buildValues,
    ...splineValues
  );
  const curveMax = Math.max(
    ...reachedValues,
    ...y,
    ...original,
    ...previousValues,
    ...ciValues,
    ...controlValues,
    ...buildValues,
    ...splineValues
  );
  // The Unsmoothed line takes part in the range like any series, up to a
  // reach that keeps the curve readable; past it the line runs off the plot.
  const unsmoothedLine = buildActive ? null : (context.unsmoothed?.() ?? null);
  const unsmoothed = unsmoothedSeries(unsmoothedLine);
  const [yMinRaw, yMaxRaw] = unsmoothed
    ? unsmoothedRange(curveMin, curveMax, unsmoothed.y, isAdditive(term.display))
    : [curveMin, curveMax];
  const [baseYMin, baseYMax] = paddedYRange(yMinRaw, yMaxRaw, !isAdditive(term.display));
  const yMin = zoom ? zoom.yMin : baseYMin;
  const yMax = zoom ? zoom.yMax : baseYMax;
  const sx = (v) => margin.left + ((v - xMin) / axisSpan(xMin, xMax)) * innerW;
  const sy = (v) => margin.top + innerH - ((v - yMin) / axisSpan(yMin, yMax)) * innerH;
  // A curve that adds an amount can be in units far below 1; its labels keep significant figures.
  const fmtY = isAdditive(term.display) ? fmtAdded : fmt;
  const scaleKey = [xMin, xMax, yMin, yMax, margin.left, margin.top, innerW, innerH].join();

  // Draw back-to-front: exposure context, axes/grid, reference intervals, then
  // curves and interactive handles/points.
  exposureLayer(scene, view, sx, margin, innerW, innerH, exposure, waitingSlots(waitingBrackets), scaleKey);
  // Round ticks vary in number with the range, and the live chart is patched child by child, so
  // they sit in a group of their own: a drag that changes their count leaves the curves in place.
  const yTicks = scene.appendChild(el("g", { class: "y-ticks" }));
  for (const tick of roundTicks(yMin, yMax, tickCount(innerH, 70))) {
    line(yTicks, margin.left, sy(tick), margin.left + innerW, sy(tick), "grid");
    text(yTicks, margin.left - 8, sy(tick) + 4, fmtY(tick), "tick-label", "end");
  }
  if (categoricalLayout) {
    for (const tick of categoricalLayout.ticks) {
      const tickX = sx(Number(tick.value));
      const tickY = margin.top + innerH + 18;
      line(scene, tickX, margin.top + innerH, tickX, margin.top + innerH + 5, "tick");
      const tickLabel = text(
        scene,
        tickX,
        tickY,
        tick.displayLabel,
        tick.angle ? "tick-label x-tick-label angled" : "tick-label x-tick-label",
        tick.anchor
      );
      tickLabel.setAttribute("data-full-label", tick.fullLabel);
      tickLabel.setAttribute("data-popover-title", "Category");
      tickLabel.setAttribute("data-popover-body", tick.fullLabel);
      tickLabel.setAttribute("aria-label", tick.fullLabel);
      tickLabel.setAttribute("tabindex", "0");
      if (tick.angle) {
        tickLabel.setAttribute("transform", `rotate(${tick.angle} ${tickX} ${tickY})`);
      }
    }
  } else {
    const xTicks = scene.appendChild(el("g", { class: "x-ticks" }));
    for (const tick of continuousXTicks(xMin, xMax, innerW)) {
      const tickX = sx(tick.value);
      const tickY = margin.top + innerH + 20;
      line(xTicks, tickX, margin.top + innerH, tickX, margin.top + innerH + 5, "tick");
      text(xTicks, tickX, tickY, tick.label, "tick-label", "middle");
    }
  }
  // The baseline, where the term's own effect is zero (relativity one, or zero on an
  // additive curve): the level an edit is judged against.
  const baseline = Math.min(Math.max(noEffect(term.display), yMin), yMax);
  line(scene, margin.left, sy(baseline), margin.left + innerW, sy(baseline), "zero");
  line(scene, margin.left, margin.top + innerH, margin.left + innerW, margin.top + innerH, "axis");

  text(
    scene,
    margin.left + innerW / 2,
    categoricalLayout ? categoricalLayout.titleY + bracketRow : height - 12,
    term.x_label,
    "label x-axis-title",
    "middle"
  );
  const yLabel = text(scene, 14, margin.top + innerH / 2, term.y_label, "label", "middle");
  yLabel.setAttribute("transform", `rotate(-90 14 ${margin.top + innerH / 2})`);
  // Shaped ranges sit above the grid and beneath the curves; a Build animation
  // shows the basis alone.
  if (!buildActive) drawShapeOverlay(scene, { term, view, sx, margin, innerW, innerH });
  if (!buildActive) drawPendingRanges(scene, { term, view, sx, margin, innerW, innerH });
  const edges = {
    left: margin.left, right: margin.left + innerW, top: margin.top, bottom: margin.top + innerH
  };
  const pick = buildActive ? null : pickOf(context.subject?.() ?? NO_SUBJECT);
  // A drag of a rule's end redraws the rule and place layers from this frame alone.
  svg._ruleFrame = buildActive ? null : {
    term: marked, view, brackets: ruled, sx, sy, plot: edges, pick, xMin, xMax, yMin, yMax,
    xStep: roundStep(xMin, xMax, tickCount(innerW, 130)),
    widths: new Map(), digit: measureLabel("drag-tag-label", "0000000000") / 10 || 7
  };
  const pickedRule = svg._ruleFrame && drawRules(scene, svg._ruleFrame);
  // The basis a knot change reshapes goes here, beneath the curves; the knot
  // layer's frame and gesture fill it once they are known.
  scene.appendChild(el("g", { class: "knot-basis-layer", "clip-path": "url(#plotClip)" }));

  const freeLevels = buildActive ? null : (context.freeLevels?.() ?? null);
  const freeMarks = freeLevelMarks(freeLevels, view);
  if (context.showCi() && view.ci_lower_y && view.ci_upper_y) {
    if (view.levels) {
      errorBars(scene, x, view.ci_lower_y, view.ci_upper_y, sx, sy);
    } else {
      band(scene, x, view.ci_lower_y, view.ci_upper_y, sx, sy, "ci", scaleKey, term.points);
    }
  }
  if (visualMode === "handles" && showsRelativity(term) && context.showContrib && context.showContrib()) {
    basisContributions(scene, term, sx, sy, buildActive);
  }
  if (visualMode === "handles" && buildProgress !== null) {
    const progress = Math.min(Math.max(Number(buildProgress) || 0, 0), 1);
    const buildCurve = buildAccumulationCurve(term, progress);
    drawActiveBasis(scene, term, buildCurve.activeIndex, sx, sy);
    path(scene, buildCurve.x, buildCurve.y, sx, sy, "basis-build-halo");
    const build = path(scene, buildCurve.x, buildCurve.y, sx, sy, "basis-build");
    build.setAttribute("data-progress", progress.toFixed(4));
    build.setAttribute("data-active-basis", String(buildCurve.activeIndex));
    build.setAttribute("style", `stroke: ${mixBuildColor(progress)}`);
  }
  if (freeMarks.length) {
    drawFreeLevels(scene, freeMarks, freeLevelLine(freeLevels, view), {
      sx, sy, yMin, yMax, intervals: context.showCi(), fmtY
    });
  }
  if (reachedValues.length) drawReached(scene, reached, x, sx, sy, reachedKey);
  if (!buildActive) drawTermLines(scene, { x, y, original, previous, spline, sx, sy, scaleKey, points: term.points });
  if (unsmoothed && unsmoothedLine) drawUnsmoothed(scene, unsmoothed, unsmoothedLine, sx, sy);
  const displaySelected = displaySelection(view, selection);
  const selectedBounds = selectionBounds(x, y, displaySelected, sx, sy, margin, innerW, innerH);
  const handlesMode = visualMode === "handles" && term.controls;
  // Knots mode keeps the points and the selection, but the knots take the
  // gestures, so the selection palette stays away.
  const paletteOff = Boolean(handlesMode) || visualMode === "knots";
  const plot = { top: margin.top, height: innerH };
  if (!handlesMode && selectedBounds) drawSelectionBounds(scene, selectedBounds, plot);
  if (!handlesMode) {
    if (view.displayIsCollapsed) drawCollapsedLevelGroups(scene, view, sx, sy);
    else drawLevelGroups(scene, view, sx, sy);
  }
  if (waitingBrackets.length && categoricalLayout) {
    drawPendingGroupRings(scene, waitingGroups, { view, sx, sy, color: levelGroupColor });
    drawPendingGroupBrackets(scene, waitingBrackets, {
      view,
      sx,
      top: categoricalLayout.labelsBottom,
      left: margin.left,
      right: margin.left + innerW,
      color: levelGroupColor
    });
  }
  const visiblePoints = visiblePointIndices(view, displaySelected);
  const basePoints = new Set(basePointIndices(view));
  const selectedPoints = [];
  const unselectedPoints = [];
  let pointLayer = null;
  if (!handlesMode) {
    pointLayer = el("g", {
      class: "point-layer",
      // One clip for the layer: a clip on each circle is one more thing to paint per point.
      "clip-path": "url(#plotInteractionClip)",
      "data-dense": String(basePoints.size > DENSE_POINT_COUNT),
      // In Knots mode the points are marks only, and a dense curve's stay hidden.
      "data-knots": String(visualMode === "knots")
    });
    scene.appendChild(pointLayer);
    const lensX = basePoints.size > DENSE_POINT_COUNT ? (svg._lensX ?? null) : null;
    // A hidden point is a click target, and nothing is clicked during a zoom
    // or a pan, so the gesture leaves those out and redraws them when it ends.
    const hiddenWait = Boolean(svg._gesture) && basePoints.size > DENSE_POINT_COUNT;
    for (const i of visiblePoints) {
      if (displaySelected.has(i)) selectedPoints.push(i);
      else if (!hiddenWait || (lensX !== null && Math.abs(sx(x[i]) - lensX) <= LENS_HALF_WIDTH)) {
        unselectedPoints.push(i);
      }
    }
    for (const i of unselectedPoints) {
      drawPoint(pointLayer, x, y, sx, sy, i, false, !basePoints.has(i), lensX);
    }
    for (const i of selectedPoints) {
      drawPoint(pointLayer, x, y, sx, sy, i, true, !basePoints.has(i), lensX);
    }
  } else {
    // An ordered spline keeps its level dots on the curve beside the handles;
    // they read the drag preview's values, so they move with the curve.
    if (spline && !buildActive) drawSplineLevelDots(scene, x, y, sx, sy);
    drawControlHandles(scene, term, sx, sy, margin, innerH);
  }
  if (!handlesMode && !buildActive) drawWaitingSpecials(scene, term, view, sx, sy);
  // The anchor is marked where points are drawn; a Build animation, which
  // shows the basis alone, marks none.
  const marks = pointLayer && !buildActive ? createAnchorMarks(scene, pointLayer) : null;
  placeChartAnchorMarks(marks, view, selection, context, {
    sx, sy, x, y, xMin, xMax, margin, innerW, innerH
  });
  applyPlotClip(scene);
  const pickedPoint = svg._ruleFrame && drawPlaces(scene, svg._ruleFrame, pickedRule?.ends);
  svg._pickBounds = pickedRule?.bounds ?? pickedPoint;
  // The knots: ticks under the axis in every mode, handles in Knots mode. A
  // collapsed display's axis is not the one they sit on.
  svg._knotFrame = view.displayIsCollapsed || buildActive
    ? null
    : knotFrame(term, {
        xMin, xMax,
        left: margin.left,
        right: margin.left + innerW,
        top: margin.top,
        axisY: margin.top + innerH,
        bottom: height
      }, visualMode === "knots");
  const knotUi = context.knotUi ? context.knotUi() : NO_KNOT_GESTURE;
  drawKnotLayer(scene, svg._knotFrame, knotUi);
  drawKnotBasis(scene, svg._knotFrame, knotUi);
  const legendLayer = el("g", { class: "legend-layer" });
  scene.appendChild(legendLayer);
  legend(legendLayer, width - 10, 13, {
    originalProjected: view.displayIsCollapsed,
    hasPrevious: Boolean(previous),
    unsmoothed: Boolean(unsmoothed),
    freeLevels: freeMarks.length > 0
      ? (context.freeLevels?.()?.shrunk ? "fitted free, shrunk by the penalty" : "fitted free")
      : null,
    exposureLabel: exposure && exposure.y && exposure.y.length
      ? exposure.label || "exposure"
      : null
  });

  patchChildren(svg, scene);
  svg._anchorMarks = marks ? anchorMarksIn(svg) : null;
  svg._scale = {
    sx, sy, x, y, xMin, xMax, yMin, yMax,
    baseXMin, baseXMax, baseYMin, baseYMax,
    margin, innerW, innerH,
    displayToSourceIndices: view.displayToSourceIndices,
    displayIsCollapsed: view.displayIsCollapsed
  };
  svg._selectionView = {
    term, view, handlesMode, paletteOff,
    pointLayer: pointLayer ? svg.querySelector(":scope > .point-layer") : null
  };
  positionSelectionMenu(svg, context.selectionMenu, paletteOff ? null : selectedBounds ?? svg._pickBounds);
}

export function updateChartSelection(term, selection, context) {
  const { svg } = context;
  const scale = svg._scale;
  const selectionView = svg._selectionView;
  if (!scale || !selectionView) return;
  selectionView.term = term;

  const { view, handlesMode, paletteOff, pointLayer } = selectionView;
  const displaySelected = displaySelection(view, selection);
  const basePoints = new Set(basePointIndices(view));
  const showSupplementalPoints = displaySelected.size <= basePoints.size;
  const existingPoints = new Map();
  const selectedPoints = [];
  for (const point of svg.querySelectorAll("circle.point[data-index]")) {
    const index = Number(point.dataset.index);
    if (!Number.isInteger(index)) continue;
    const supplemental = point.dataset.selectionSupplemental === "true" ||
      !basePoints.has(index);
    if (supplemental) point.dataset.selectionSupplemental = "true";
    if (supplemental && (!showSupplementalPoints || !displaySelected.has(index))) {
      point.remove();
      continue;
    }
    const selected = displaySelected.has(index);
    point.classList.toggle("selected", selected);
    point.setAttribute("r", selected ? "4.6" : "3.4");
    if (selected) selectedPoints.push(point);
    existingPoints.set(index, point);
  }

  if (!handlesMode && pointLayer && showSupplementalPoints) {
    for (const index of displaySelected) {
      if (
        existingPoints.has(index) ||
        index < 0 ||
        index >= view.y.length
      ) continue;
      const point = drawPoint(
        pointLayer,
        view.x,
        view.y,
        scale.sx,
        scale.sy,
        index,
        true,
        true,
        svg._lensX ?? null
      );
      selectedPoints.push(point);
    }
  }
  if (pointLayer) {
    selectedPoints.sort((left, right) => Number(left.dataset.index) - Number(right.dataset.index));
    for (const point of selectedPoints) pointLayer.appendChild(point);
  }

  const bounds = handlesMode
    ? null
    : selectionBounds(
        view.x,
        view.y,
        displaySelected,
        scale.sx,
        scale.sy,
        scale.margin,
        scale.innerW,
        scale.innerH
      );
  updateSelectionBounds(svg, bounds, { top: scale.margin.top, height: scale.innerH });
  positionSelectionMenu(svg, context.selectionMenu, paletteOff ? null : bounds ?? svg._pickBounds);
  placeChartAnchorMarks(svg._anchorMarks, view, selection, context, scale);
}

/**
 * The Shift-click span's ends as the axis reads them, for the status line, or
 * null when the selection is no such span.
 */
export function selectionSpanRange(term, selection, context) {
  const view = resolveDisplayTerm(
    term,
    context.groupDisplayMode ? context.groupDisplayMode() : "expanded"
  );
  return spanRange(
    view, context.selectedTerm(), context.selectionAnchor(), context.selectionSpan(), selection
  );
}

function placeChartAnchorMarks(nodes, view, selection, context, scale) {
  if (!nodes) return;
  const marks = anchorMarks(
    view, context.selectedTerm(), context.selectionAnchor(), context.selectionSpan(), selection
  );
  placeAnchorMarks(nodes, marks, scale);
}

/**
 * A dense curve shows the points near the pointer: a lens that follows it
 * across the chart, so the handles are there when reached for and the line
 * stays clean otherwise. Bound once; the drawn circles change underneath.
 * An interaction's chart (`shownInteraction`) has no points.
 * @param {SVGSVGElement} svg @param {() => import("./api/contracts.js").InteractionView|null} [shownInteraction]
 */
export function bindPointLens(svg, shownInteraction = () => null) {
  const reveal = (pointerX) => {
    const layer = svg.querySelector(".point-layer[data-dense='true']");
    if (!layer) return;
    for (const point of layer.querySelectorAll("circle.point[data-index]")) {
      const near = pointerX !== null &&
        Math.abs(Number(point.getAttribute("cx")) - pointerX) <= LENS_HALF_WIDTH;
      point.classList.toggle("near", near);
    }
  };
  const follow = (pointerX) => {
    // Kept for the next draw, which marks the points near it as it draws them.
    svg._lensX = pointerX;
    reveal(pointerX);
  };
  // A press owns the pointer: the lens waits, rather than measure a chart the drag just redrew.
  svg.addEventListener("pointermove", (event) => {
    if (!event.buttons && !shownInteraction()) follow(svgPointerX(svg, event));
  });
  svg.addEventListener("pointerleave", () => follow(null));
}

/**
 * The tooltip of the point under the pointer, or on the interaction the chart shows
 * (`shownInteraction`, read from the view value) its readout at the pointer. Bound once; the
 * drawn circles change underneath, and a redraw takes the tooltip away until the next move.
 * @param {SVGSVGElement & Record<string, any>} svg @param {() => import("./api/contracts.js").InteractionView|null} [shownInteraction]
 */
export function bindPointTooltip(svg, shownInteraction = () => null) {
  svg.addEventListener("pointermove", (event) => {
    const interaction = shownInteraction();
    if (interaction) {
      showReadout(svg, event.buttons ? null : readoutAt(interaction, svg._scale, svgPointerX(svg, event)));
      return;
    }
    const point = event.target.closest?.("circle.point[data-index]");
    const view = svg._selectionView?.view;
    if (!point || !view) {
      hidePointTooltip(svg);
      return;
    }
    const shown = svg.querySelector(":scope > .point-tooltip");
    if (shown && shown.getAttribute("data-for-point") === point.dataset.index) return;
    showPointTooltip(svg, point, pointTooltipLines(view, Number(point.dataset.index)));
  });
  svg.addEventListener("pointerleave", () => hidePointTooltip(svg));
}

/**
 * An interaction's readout (`readoutAt`): a guide at its point, and its lines beside the guide,
 * on the side with room. Kept while the pointer stays nearest one point.
 * @param {SVGSVGElement} svg @param {ReturnType<typeof readoutAt>} at
 */
function showReadout(svg, at) {
  if (!at) return hidePointTooltip(svg);
  if (svg.querySelector(":scope > .point-tooltip")?.getAttribute("data-for-point") === String(at.i)) return;
  const width = Math.min(Math.max(...at.lines.map((line) => line.length)) * 7 + 18, 300);
  const cx = at.x + 14 + width < svg.viewBox.baseVal.width - 8 ? at.x + 2 : at.x - 26 - width;
  const group = drawTooltip(svg, cx, at.top + 28 + at.lines.length * 16, at.lines, String(at.i), width);
  group.classList.add("interaction-readout");
  group.prepend(el("line", { x1: at.x, y1: at.top, x2: at.x, y2: at.bottom, class: "interaction-guide" }));
}

function svgPointerX(svg, event) {
  const matrix = svg.getScreenCTM();
  if (!matrix) return null;
  const point = svg.createSVGPoint();
  point.x = event.clientX;
  point.y = event.clientY;
  return point.matrixTransform(matrix.inverse()).x;
}

function resolveDisplayTerm(term, mode) {
  const display = term.group_display;
  if (mode !== "collapsed" || !display || !display.available || !display.collapsed) {
    return {
      ...term,
      displayToSourceIndices: term.x.map((_, i) => [i]),
      displayIsCollapsed: false
    };
  }
  const collapsed = display.collapsed;
  return {
    ...term,
    x: collapsed.x,
    x_domain: collapsed.x_domain,
    y: collapsed.y,
    original_y: collapsed.original_y,
    previous_y: collapsed.previous_y || null,
    ci_lower_y: collapsed.ci_lower_y || null,
    ci_upper_y: collapsed.ci_upper_y || null,
    weights: collapsed.weights,
    exposure: collapsed.exposure,
    levels: collapsed.levels,
    handle_indices: collapsed.x.map((_, i) => i),
    displayToSourceIndices: collapsed.source_indices,
    displayLevels: collapsed.levels,
    displaySourceLevels: collapsed.source_levels,
    displayIsGroup: collapsed.is_group,
    displayIsCollapsed: true
  };
}

function displaySelection(view, selection) {
  if (!view.displayToSourceIndices) return selection;
  const selected = new Set();
  for (let i = 0; i < view.displayToSourceIndices.length; i++) {
    const source = view.displayToSourceIndices[i] || [];
    if (source.some((index) => selection.has(Number(index)))) selected.add(i);
  }
  return selected;
}

function definePlotClip(svg, margin, innerW, innerH) {
  // The clip path makes zoom/pan behave like a real plotting viewport instead
  // of letting paths spill outside the axes.
  const defs = el("defs", {});
  const clip = el("clipPath", { id: "plotClip" });
  clip.appendChild(el("rect", {
    x: margin.left,
    y: margin.top,
    width: innerW,
    height: innerH
  }));
  defs.appendChild(clip);
  // Chromium excludes the exact boundary of an SVG clip from pointer hit
  // testing. Give draggable marks enough room for their radius while keeping
  // zoomed-out marks away from the axes and labels.
  const interactionPad = 6;
  const interactionClip = el("clipPath", { id: "plotInteractionClip" });
  interactionClip.appendChild(el("rect", {
    x: margin.left - interactionPad,
    y: margin.top - interactionPad,
    width: innerW + interactionPad * 2,
    height: innerH + interactionPad * 2
  }));
  defs.appendChild(interactionClip);
  svg.appendChild(defs);
}

function applyPlotClip(svg) {
  const clipped = [
    ".original",
    ".previous-edit",
    ".edited",
    ".ci",
    ".ci-whisker",
    ".exposure",
    ".exposure-density",
    ".exposure-edge",
    ".basis-contribution",
    ".basis-active",
    ".basis-build-halo",
    ".basis-build",
    ".level-group-link",
    ".level-group-marker",
    ".pending-group-ring",
    ".pending-special-ring",
    ".free-line",
    ".free-whisker",
    ".free-level",
    ".unsmoothed",
    ".unsmoothed-dot",
    ".spline-level-dot",
    ".control-stem",
    ".control-handle"
  ].join(",");
  for (const node of svg.querySelectorAll(clipped)) {
    node.setAttribute("clip-path", "url(#plotClip)");
  }
  for (const node of svg.querySelectorAll(".control-handle")) {
    node.setAttribute("clip-path", "url(#plotInteractionClip)");
  }
}

function visiblePointIndices(term, selection) {
  // Large continuous grids draw a representative point subset for performance,
  // but selected points are always forced visible.
  const base = basePointIndices(term);
  const out = new Set(base);
  if (selection.size <= base.length) {
    for (const i of selection) out.add(i);
  }
  return Array.from(out).sort((a, b) => a - b);
}

function basePointIndices(term) {
  return term.handle_indices || term.x.map((_, i) => i);
}

function drawPoint(pointLayer, x, y, sx, sy, i, selected, supplemental, lensX) {
  const cx = sx(x[i]);
  const near = lensX !== null && Math.abs(cx - lensX) <= LENS_HALF_WIDTH;
  const attrs = {
    cx, cy: sy(y[i]), r: selected ? 4.6 : 3.4,
    class: `point${selected ? " selected" : ""}${near ? " near" : ""}`,
    "data-index": i
  };
  if (supplemental) attrs["data-selection-supplemental"] = "true";
  const circle = el("circle", attrs);
  pointLayer.appendChild(circle);
  return circle;
}

export function pointTooltipLines(term, i) {
  const label = pointLabel(term, i);
  const exposure = Array.isArray(term.weights) ? term.weights[i] : null;
  return [
    label,
    showsRelativity(term)
      ? `Relativity: ${fmt(term.y[i])}`
      : `${yTooltipLabel(term)}: ${(isAdditive(term.display) ? fmtAdded : fmt)(term.y[i])}`,
    // A splice's weights are counts of identical rows.
    `${term.piece ? "Rows" : "Exposure"}: ${fmtCount(exposure)}`
  ];
}

function yTooltipLabel(term) {
  const label = term.y_label;
  return label.charAt(0).toUpperCase() + label.slice(1);
}

function pointLabel(term, i) {
  if (Array.isArray(term.levels) && term.levels[i] !== undefined) return String(term.levels[i]);
  if (Array.isArray(term.displayLevels) && term.displayLevels[i] !== undefined) {
    return String(term.displayLevels[i]);
  }
  const label = term.x_label || "x";
  return `${label}: ${fmt(term.x[i])}`;
}

function showPointTooltip(svg, target, lines) {
  drawTooltip(svg, Number(target.getAttribute("cx") || 0), Number(target.getAttribute("cy") || 0), lines, target.dataset.index);
}

/** A tooltip of `lines`, `width` wide, beside (`cx`, `cy`), inside the chart, for point `forPoint`. */
function drawTooltip(svg, cx, cy, lines, forPoint, width = tooltipWidth(lines)) {
  hidePointTooltip(svg);
  const height = 12 + lines.length * 16;
  const { width: svgWidth, height: svgHeight } = svg.viewBox.baseVal;
  const x = Math.max(8, Math.min(svgWidth - width - 8, cx + 12));
  const y = Math.max(8, Math.min(svgHeight - height - 8, cy - height - 12));
  const group = el("g", { class: "point-tooltip", "data-for-point": forPoint });
  group.appendChild(el("rect", { x, y, width, height, rx: 4, ry: 4 }));
  for (let lineIndex = 0; lineIndex < lines.length; lineIndex++) {
    const node = text(
      group,
      x + 8,
      y + 18 + lineIndex * 16,
      lines[lineIndex],
      lineIndex === 0 ? "point-tooltip-label" : "point-tooltip-value",
      "start"
    );
    if (lineIndex === 0) node.setAttribute("font-weight", "600");
  }
  svg.appendChild(group);
  return group;
}

function hidePointTooltip(svg) {
  for (const node of svg.querySelectorAll(".point-tooltip")) node.remove();
}

function tooltipWidth(lines) {
  const longest = Math.max(...lines.map((line) => String(line).length));
  return Math.min(Math.max(longest * 7 + 18, 120), 240);
}

function drawLevelGroups(svg, term, sx, sy) {
  const groups = Array.isArray(term.level_groups) ? term.level_groups : [];
  for (let groupIndex = 0; groupIndex < groups.length; groupIndex++) {
    const group = groups[groupIndex];
    const indices = Array.isArray(group.indices)
      ? group.indices.map(Number).filter((i) => i >= 0 && i < term.x.length)
      : [];
    if (indices.length < 2) continue;
    indices.sort((a, b) => term.x[a] - term.x[b]);
    const xs = indices.map((i) => term.x[i]);
    const ys = indices.map((i) => term.y[i]);
    const color = levelGroupColor(groupIndex, 0.9);
    const link = path(svg, xs, ys, sx, sy, "level-group-link");
    link.setAttribute("style", `stroke: ${color}`);
    for (const i of indices) {
      drawLevelGroupMarker(svg, term.x[i], term.y[i], sx, sy, groupIndex);
    }
    const mid = Math.floor(indices.length / 2);
    const label = text(
      svg,
      sx(term.x[indices[mid]]),
      Math.min(...ys.map(sy)) - 12,
      group.label || "group",
      "level-group-label",
      "middle"
    );
    label.setAttribute("style", `fill: ${levelGroupColor(groupIndex, 1)}`);
  }
}

function drawCollapsedLevelGroups(svg, term, sx, sy) {
  const isGroup = Array.isArray(term.displayIsGroup) ? term.displayIsGroup : [];
  let groupIndex = 0;
  for (let i = 0; i < term.x.length; i++) {
    if (!isGroup[i]) continue;
    const color = levelGroupColor(groupIndex, 1);
    drawLevelGroupMarker(svg, term.x[i], term.y[i], sx, sy, groupIndex);
    const label = text(
      svg,
      sx(term.x[i]),
      sy(term.y[i]) - 12,
      term.levels?.[i] || "group",
      "level-group-label",
      "middle"
    );
    label.setAttribute("style", `fill: ${color}`);
    groupIndex += 1;
  }
}

function drawLevelGroupMarker(svg, x, y, sx, sy, groupIndex) {
  const cx = sx(x);
  const cy = sy(y);
  const size = 13;
  const color = levelGroupColor(groupIndex, 0.95);
  const fill = levelGroupColor(groupIndex, 0.16);
  const attrs = {
    class: "level-group-marker",
    style: `stroke: ${color}; fill: ${fill}`
  };
  if (groupIndex % 3 === 0) {
    svg.appendChild(el("rect", {
      ...attrs,
      x: cx - size / 2,
      y: cy - size / 2,
      width: size,
      height: size,
      rx: 2,
      ry: 2
    }));
  } else if (groupIndex % 3 === 1) {
    svg.appendChild(el("polygon", {
      ...attrs,
      points: `${cx},${cy - size / 2} ${cx + size / 2},${cy} ${cx},${cy + size / 2} ${cx - size / 2},${cy}`
    }));
  } else {
    const h = size * 0.62;
    svg.appendChild(el("polygon", {
      ...attrs,
      points: `${cx},${cy - h} ${cx + size / 2},${cy + h / 2} ${cx - size / 2},${cy + h / 2}`
    }));
  }
}

// The palette slot of each displayed point a waiting group takes in, or a
// waiting ungroup takes out of its fitted group; a group listed later wins.
function waitingSlots(marks) {
  const slots = new Map();
  for (const mark of marks) {
    for (const position of mark.display) slots.set(position, mark.slot);
  }
  return slots;
}

// The categorical palettes live in tokens.css, one value per theme: the SVG
// names a colour by index and the stylesheet supplies it, at the alpha asked.
function levelGroupColor(index, alpha = 1) {
  return paletteColor("group", 6, index, alpha);
}

function paletteColor(palette, count, index, alpha) {
  const slot = Math.abs(Number(index) || 0) % count;
  const percent = Math.max(0, Math.min(1, Number(alpha))) * 100;
  return `color-mix(in srgb, var(--${palette}-${slot}) ${percent}%, transparent)`;
}

// The dots Select draws, levels on the curve and special levels apart, as
// marks only: in Handles mode the handles take the pointer.
function drawSplineLevelDots(svg, x, y, sx, sy) {
  for (let i = 0; i < y.length; i++) {
    svg.appendChild(el("circle", {
      cx: sx(x[i]),
      cy: sy(y[i]),
      r: 3.4,
      class: "spline-level-dot",
      "data-level-index": i
    }));
  }
}

function drawControlHandles(svg, term, sx, sy, margin, innerH) {
  const controls = term.controls;
  if (!controls || !controls.x || !controls.y) return;
  const yBase = margin.top + innerH;
  for (let i = 0; i < controls.x.length; i++) {
    const cx = sx(controls.x[i]);
    const cy = sy(controls.y[i]);
    line(svg, cx, margin.top, cx, yBase, "control-stem");
    svg.appendChild(el("rect", {
      x: cx - 5,
      y: cy - 5,
      width: 10,
      height: 10,
      rx: 2,
      ry: 2,
      class: "control-handle",
      "data-control-index": i,
      "data-basis-index": controls.basis_index ? controls.basis_index[i] : i
    }));
  }
}

// An ordered spline draws its curves on the level-axis grid and leaves its
// special levels as lone dots; every other term joins its points.
function drawTermLines(svg, { x, y, original, previous, spline, sx, sy, scaleKey, points }) {
  const join = (values) => (spline ? levelPolyline(x, values, spline.levelIndices) : { x, y: values });
  const originalLine = spline && spline.originalY
    ? { x: spline.x, y: spline.originalY }
    : join(original);
  stablePath(svg, originalLine.x, originalLine.y, sx, sy, "original", scaleKey, points);
  if (previous) {
    const previousLine = join(previous);
    stablePath(svg, previousLine.x, previousLine.y, sx, sy, "previous-edit", scaleKey, points);
  }
  const editedLine = spline && spline.y ? { x: spline.x, y: spline.y } : join(y);
  path(svg, editedLine.x, editedLine.y, sx, sy, "edited", points);
}

// Basis rows are sampled at contributionX(term): the ordered spline's grid,
// or the term's own x.
function basisContributions(svg, term, sx, sy, buildActive = false) {
  const { basis, logEffects } = contributionComponents(term);
  const gridX = contributionX(term);
  for (let i = 0; i < basis.length; i++) {
    const row = basis[i];
    if (!Array.isArray(row) || row.length !== gridX.length) continue;
    const beta = Array.isArray(logEffects) ? Number(logEffects[i] || 0) : 0;
    const y = row.map((v) => Math.exp((Number(v) || 0) * beta));
    const contribution = path(svg, gridX, y, sx, sy, "basis-contribution");
    contribution.setAttribute("data-basis-index", i);
  }
}

function buildAccumulationCurve(term, progress) {
  const { basis, logEffects } = contributionComponents(term);
  const x = contributionX(term) || [];
  if (!x.length) return { x: [], y: [], activeIndex: -1 };
  const eta = new Array(x.length).fill(0);
  const activeIndex = activeBasisIndex(basis, progress);
  const scaled = Math.max(0, Math.min(1, Number(progress) || 0)) * basis.length;
  const activeWeight = activeIndex < 0 ? 0 : scaled - Math.floor(scaled);
  for (let j = 0; j < basis.length; j++) {
    const row = basis[j];
    if (!Array.isArray(row) || row.length !== x.length) continue;
    const beta = Number(logEffects[j] || 0);
    const weight = activeIndex < 0 || j < activeIndex ? 1 : (j === activeIndex ? activeWeight : 0);
    if (weight <= 0) continue;
    for (let i = 0; i < row.length; i++) eta[i] += (Number(row[i]) || 0) * beta * weight;
  }
  return { x, y: eta.map((value) => Math.exp(value)), activeIndex };
}

function activeBasisIndex(basis, progress) {
  if (!basis.length) return -1;
  const p = Math.max(0, Math.min(1, Number(progress) || 0));
  if (p >= 1) return -1;
  return Math.min(basis.length - 1, Math.floor(p * basis.length));
}

function drawActiveBasis(svg, term, index, sx, sy) {
  if (index < 0) return;
  const { basis, logEffects } = contributionComponents(term);
  const row = basis[index];
  const gridX = contributionX(term);
  if (!Array.isArray(row) || row.length !== gridX.length) return;
  const beta = Number(logEffects[index] || 0);
  const y = row.map((v) => Math.exp((Number(v) || 0) * beta));
  const active = path(svg, gridX, y, sx, sy, "basis-active");
  active.setAttribute("data-basis-index", index);
  active.setAttribute("style", `stroke: ${basisColor(index, 0.72)}`);
}

function buildContributionEnvelope(term) {
  const { basis, logEffects } = contributionComponents(term);
  const n = contributionX(term).length;
  const finalEta = finalContributionEta(basis, logEffects, n);
  const values = [finalEta.map((value) => Math.exp(value))];
  for (let j = 0; j < basis.length; j++) {
    const row = basis[j];
    if (!Array.isArray(row) || row.length !== n) continue;
    const beta = Number(logEffects[j] || 0);
    values.push(row.map((v) => Math.exp((Number(v) || 0) * beta)));
  }
  return values;
}

function finalContributionEta(basis, logEffects, n) {
  const eta = new Array(n).fill(0);
  for (let j = 0; j < basis.length; j++) {
    const row = basis[j];
    if (!Array.isArray(row) || row.length !== n) continue;
    const beta = Number(logEffects[j] || 0);
    for (let i = 0; i < row.length; i++) eta[i] += (Number(row[i]) || 0) * beta;
  }
  return eta;
}

// The build curve runs from the basis green to the finished blue.
function mixBuildColor(progress) {
  const percent = Math.max(0, Math.min(1, Number(progress) || 0)) * 100;
  return `color-mix(in srgb, var(--build-end) ${percent}%, var(--green))`;
}

function basisColor(index, alpha = 1) {
  return paletteColor("basis", 12, index, alpha);
}

function contributionComponents(term) {
  const controls = term.controls || {};
  const basis = Array.isArray(controls.build_basis) && controls.build_basis.length
    ? controls.build_basis
    : controls.basis;
  const logEffects = Array.isArray(controls.build_log_effect) && controls.build_log_effect.length
    ? controls.build_log_effect
    : controls.log_effect;
  return {
    basis: Array.isArray(basis) ? basis : [],
    logEffects: Array.isArray(logEffects) ? logEffects : []
  };
}

function selectionBounds(x, y, selection, sx, sy, margin, innerW, innerH) {
  // The floating action menu anchors to selected points, not the drag box, so
  // it stays useful after selection is committed.
  const selected = Array.from(selection)
    .filter((i) => i >= 0 && i < y.length)
    .map((i) => ({ x: sx(x[i]), y: sy(y[i]) }))
    .filter((point) => (
      point.x >= margin.left &&
      point.x <= margin.left + innerW &&
      point.y >= margin.top &&
      point.y <= margin.top + innerH
    ));
  if (!selected.length) return null;
  const xs = selected.map((point) => point.x);
  const ys = selected.map((point) => point.y);
  let x0 = Math.min(...xs) - 10;
  let x1 = Math.max(...xs) + 10;
  let y0 = Math.min(...ys) - 10;
  let y1 = Math.max(...ys) + 10;
  const minSize = 28;
  if (x1 - x0 < minSize) {
    const mid = (x0 + x1) / 2;
    x0 = mid - minSize / 2;
    x1 = mid + minSize / 2;
  }
  if (y1 - y0 < minSize) {
    const mid = (y0 + y1) / 2;
    y0 = mid - minSize / 2;
    y1 = mid + minSize / 2;
  }
  x0 = Math.max(margin.left, x0);
  x1 = Math.min(margin.left + innerW, x1);
  y0 = Math.max(margin.top, y0);
  y1 = Math.min(margin.top + innerH, y1);
  return { x: x0, y: y0, width: Math.max(1, x1 - x0), height: Math.max(1, y1 - y0) };
}

// The selection is drawn twice: a light band down the whole plot over the
// selected stretch, and a quiet frame around the points the palette sits by.
function selectionRects(bounds, plot) {
  return [
    ["selection-bounds-halo", { x: bounds.x, y: plot.top, width: bounds.width, height: plot.height, rx: 0, ry: 0 }],
    ["selection-bounds", { x: bounds.x, y: bounds.y, width: bounds.width, height: bounds.height, rx: 4, ry: 4 }]
  ];
}

function drawSelectionBounds(svg, bounds, plot) {
  for (const [className, attrs] of selectionRects(bounds, plot)) {
    svg.appendChild(el("rect", { ...attrs, class: className }));
  }
}

function updateSelectionBounds(svg, bounds, plot) {
  for (const [className, attrs] of selectionRects(bounds || { x: 0, y: 0, width: 0, height: 0 }, plot)) {
    let node = svg.querySelector(`.${className}`);
    if (!bounds) {
      if (node) node.remove();
      continue;
    }
    if (!node) {
      node = el("rect", { class: className });
      const foreground = svg.querySelector([
        ".level-group-link",
        ".level-group-marker",
        ".level-group-label",
        ".point-layer"
      ].join(","));
      svg.insertBefore(node, foreground);
    }
    for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, String(value));
  }
}

function positionSelectionMenu(svg, selectionMenu, bounds) {
  // Bounds are in SVG coordinates; menu positioning needs viewport coordinates
  // because the menu is ordinary HTML layered over the SVG.
  if (!selectionMenu) return;
  if (!bounds) {
    selectionMenu.hidden = true;
    return;
  }
  const chartBox = svg.getBoundingClientRect();
  if (!chartBox.width || !chartBox.height) {
    selectionMenu.hidden = true;
    return;
  }
  selectionMenu.hidden = false;
  selectionMenu.style.left = "0px";
  selectionMenu.style.top = "0px";
  fitSelectionMenuWidth(selectionMenu, chartBox.width - 16);
  const menuBox = selectionMenu.getBoundingClientRect();
  const parentBox = (selectionMenu.offsetParent || svg.parentElement).getBoundingClientRect();
  const topLeft = svgClientPoint(svg, bounds.x, bounds.y);
  const bottomRight = svgClientPoint(svg, bounds.x + bounds.width, bounds.y + bounds.height);
  const pad = 8;
  const localLeft = topLeft.x - parentBox.left;
  const localTop = topLeft.y - parentBox.top;
  const localRight = bottomRight.x - parentBox.left;
  const localBottom = bottomRight.y - parentBox.top;
  const centeredLeft = (localLeft + localRight) / 2 - menuBox.width / 2;
  const centeredTop = (localTop + localBottom) / 2 - menuBox.height / 2;
  const candidates = [
    { left: centeredLeft, top: localTop - menuBox.height - 12 },
    { left: centeredLeft, top: localBottom + 12 },
    { left: localRight + 12, top: centeredTop },
    { left: localLeft - menuBox.width - 12, top: centeredTop }
  ];
  const scale = svg._scale;
  if (scale && scale.margin) {
    const plotBottom = svgClientPoint(
      svg,
      scale.margin.left,
      scale.margin.top + scale.innerH
    );
    candidates.push({
      left: centeredLeft,
      top: plotBottom.y - parentBox.top + pad
    });
    // The top of the plot, above the curve, where the board draws it: clear
    // of the next click when the curve runs through every other place.
    candidates.push({
      left: centeredLeft,
      top: svgClientPoint(svg, scale.margin.left, scale.margin.top).y - parentBox.top + pad
    });
  }
  // The palette keeps to the plot area when it fits there, so it never sits
  // on the axes or their labels; otherwise the chart's own box bounds it.
  const chartLimits = {
    minLeft: pad,
    maxLeft: Math.max(pad, chartBox.width - menuBox.width - pad),
    minTop: pad,
    maxTop: Math.max(pad, chartBox.height - menuBox.height - pad)
  };
  const limits = scale && scale.margin
    ? plotLimits(svg, scale, parentBox, menuBox, pad, chartLimits)
    : chartLimits;
  const positioned = candidates.map((candidate) => ({
    left: Math.max(limits.minLeft, Math.min(limits.maxLeft, candidate.left)),
    top: Math.max(limits.minTop, Math.min(limits.maxTop, candidate.top))
  }));
  // Worked out once from the scale: the candidates are scored against the same points.
  const pointBoxes = curvePointBoxes(svg);
  let best = positioned[0];
  let bestIntersections = selectionMenuPointIntersections(pointBoxes, parentBox, menuBox, best);
  for (const candidate of positioned.slice(1)) {
    const intersections = selectionMenuPointIntersections(pointBoxes, parentBox, menuBox, candidate);
    if (intersections >= bestIntersections) continue;
    best = candidate;
    bestIntersections = intersections;
  }
  selectionMenu.style.left = `${best.left}px`;
  selectionMenu.style.top = `${best.top}px`;
}

// The palette wraps its rows itself: as wide as its widest row, never wider
// than the chart. Left to CSS, the row break would stretch it to the chart.
function fitSelectionMenuWidth(selectionMenu, maxWidth) {
  selectionMenu.style.width = "";
  const style = window.getComputedStyle(selectionMenu);
  const padding = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight);
  let widest = 0;
  let row = 0;
  const items = [...selectionMenu.children].flatMap((child) =>
    child.classList.contains("selection-row") && !child.hidden ? [...child.children] : [child]);
  for (const child of items) {
    if (child.hidden) continue;
    if (child.classList.contains("selection-break")) {
      widest = Math.max(widest, row);
      row = 0;
      continue;
    }
    const childStyle = window.getComputedStyle(child);
    row += child.getBoundingClientRect().width +
      parseFloat(childStyle.marginLeft) + parseFloat(childStyle.marginRight);
  }
  widest = Math.max(widest, row);
  if (!widest) return;
  selectionMenu.style.width = `${Math.min(Math.ceil(widest + padding) + 1, Math.max(maxWidth, 1))}px`;
}

function plotLimits(svg, scale, parentBox, menuBox, pad, fallback) {
  const topLeft = svgClientPoint(svg, scale.margin.left, scale.margin.top);
  const bottomRight = svgClientPoint(
    svg,
    scale.margin.left + scale.innerW,
    scale.margin.top + scale.innerH
  );
  const limits = {
    minLeft: topLeft.x - parentBox.left + pad,
    maxLeft: bottomRight.x - parentBox.left - menuBox.width - pad,
    minTop: topLeft.y - parentBox.top + pad,
    maxTop: bottomRight.y - parentBox.top - menuBox.height - pad
  };
  const fits = limits.maxLeft >= limits.minLeft && limits.maxTop >= limits.minTop;
  return fits ? limits : fallback;
}

// Each point's box on the screen, at the selected size.
function curvePointBoxes(svg) {
  const scale = svg._scale;
  if (!scale) return [];
  const radius = 4.6;
  const boxes = [];
  for (let i = 0; i < scale.y.length; i++) {
    const { x, y } = svgClientPoint(svg, scale.sx(scale.x[i]), scale.sy(scale.y[i]));
    boxes.push({ left: x - radius, right: x + radius, top: y - radius, bottom: y + radius });
  }
  return boxes;
}

// The points the palette must not cover: every point on the curve, shown or
// not. A dense curve hides its points until reached for, but each is a click
// target: the next click or Shift-click of a range goes to it.
function selectionMenuPointIntersections(pointBoxes, parentBox, menuBox, candidate) {
  const clearance = 2;
  const menuLeft = parentBox.left + candidate.left - clearance;
  const menuTop = parentBox.top + candidate.top - clearance;
  const menuRight = menuLeft + menuBox.width + clearance * 2;
  const menuBottom = menuTop + menuBox.height + clearance * 2;
  let intersections = 0;
  for (const pointBox of pointBoxes) {
    if (
      pointBox.right >= menuLeft &&
      pointBox.left <= menuRight &&
      pointBox.bottom >= menuTop &&
      pointBox.top <= menuBottom
    ) {
      intersections += 1;
    }
  }
  return intersections;
}

function svgClientPoint(svg, x, y) {
  const matrix = svg.getScreenCTM();
  if (matrix) {
    const point = svg.createSVGPoint();
    point.x = x;
    point.y = y;
    return point.matrixTransform(matrix);
  }
  const box = svg.getBoundingClientRect();
  const viewBox = svg.viewBox.baseVal;
  return {
    x: box.left + (x - viewBox.x) * box.width / Math.max(viewBox.width, 1e-12),
    y: box.top + (y - viewBox.y) * box.height / Math.max(viewBox.height, 1e-12)
  };
}

function categoricalAxisLayout(
  svg, view, xMin, xMax, availableWidth, svgHeight, baseMargin, extraRow = 0
) {
  const labels = view.levels.map(String);
  if (view.x.length !== labels.length) {
    throw new RangeError("categorical axis values and labels must have the same length");
  }
  const rows = labels.map((label, index) => ({ value: view.x[index], label }));
  const visibleRows = rows.filter((row) => row.value >= xMin && row.value <= xMax);
  const candidates = categoricalTickIndices(visibleRows.length, availableWidth)
    .map((index) => visibleRows[index]);
  const candidateLabels = candidates.map((row) => row.label);
  const measurements = measureCategoricalLabels(svg, candidateLabels);
  svg.dataset.axisMeasurementCount = String(candidateLabels.length);
  return planCategoricalAxis({
    values: candidates.map((row) => row.value),
    labels: candidateLabels,
    measurements,
    availableWidth,
    svgHeight,
    baseLeft: baseMargin.left,
    baseBottom: baseMargin.bottom,
    titleHeight: AXIS_TITLE_HEIGHT + extraRow,
    domain: [xMin, xMax]
  });
}

function measureCategoricalLabels(svg, labels) {
  const layer = el("g", { class: "axis-measure-layer", "aria-hidden": "true" });
  layer.setAttribute("visibility", "hidden");
  svg.appendChild(layer);
  try {
    const probe = text(layer, 0, 0, "", "tick-label", "start");
    const cache = categoricalMeasurementCache(svg, probe);
    if (cache.ellipsisWidth === null) {
      cache.ellipsisWidth = measureText(probe, "…");
    }
    return labels.map((label) => {
      const cached = cache.labels.get(label);
      if (cached) {
        cache.labels.delete(label);
        cache.labels.set(label, cached);
        return cached;
      }
      const graphemes = splitLabelGraphemes(label);
      const prefixWidths = [];
      let prefix = "";
      for (const grapheme of graphemes) {
        prefix += grapheme;
        prefixWidths.push(measureText(probe, prefix));
      }
      probe.textContent = label;
      const box = probe.getBBox();
      const measurement = Object.freeze({
        fullWidth: prefixWidths.at(-1) || 0,
        prefixWidths: Object.freeze(prefixWidths),
        ellipsisWidth: cache.ellipsisWidth,
        height: Math.max(1, box.height)
      });
      cache.labels.set(label, measurement);
      evictOldCategoricalMeasurements(cache.labels);
      return measurement;
    });
  } finally {
    layer.remove();
  }
}

function categoricalMeasurementCache(svg, probe) {
  const fontSignature = categoricalFontSignature(probe);
  const current = categoricalMeasurementCaches.get(svg);
  if (current && current.fontSignature === fontSignature) return current;
  const cache = {
    fontSignature,
    ellipsisWidth: null,
    labels: new Map()
  };
  categoricalMeasurementCaches.set(svg, cache);
  return cache;
}

function categoricalFontSignature(probe) {
  const style = window.getComputedStyle(probe);
  const properties = CATEGORICAL_FONT_PROPERTIES.map(
    (property) => [property, style.getPropertyValue(property)]
  );
  // A web font that arrives after the first draw changes every width, so
  // whether the family is loaded yet is part of the signature.
  properties.push(["loaded", String(fontLoaded(style))]);
  return JSON.stringify(properties);
}

function fontLoaded(style) {
  const fonts = document.fonts;
  if (!fonts || typeof fonts.check !== "function") return true;
  try {
    return fonts.check(`${style.getPropertyValue("font-size")} ${style.getPropertyValue("font-family")}`);
  } catch {
    return true;
  }
}

function evictOldCategoricalMeasurements(cache) {
  while (cache.size > CATEGORICAL_MEASUREMENT_CACHE_LIMIT) {
    cache.delete(cache.keys().next().value);
  }
}

function measureText(probe, value) {
  probe.textContent = value;
  return probe.getComputedTextLength();
}

function continuousXTicks(xMin, xMax, innerW) {
  return roundTicks(xMin, xMax, tickCount(innerW, 130)).map((value) => ({ value, label: fmt(value) }));
}

// One tick per `spacing` px and at least three: the 940x520 fallback keeps its
// six ticks each way, and a wider chart gets more ticks, not the same six
// spread out.
function tickCount(extent, spacing) {
  return Math.max(3, Math.round(extent / spacing));
}

function exposureLayer(svg, term, sx, margin, innerW, innerH, exposure, waiting, scaleKey) {
  // Exposure uses a secondary visual scale inside the plot area. It is
  // contextual, not part of the relativity y-axis scale.
  if (!exposure || !exposure.y || !exposure.y.length) return;
  const maxWeight = Math.max(...exposure.y);
  if (!Number.isFinite(maxWeight) || maxWeight <= 0) return;
  const x = exposure.x || term.x;
  const yBase = margin.top + innerH;
  // A strip along the axis, up to a third of the plot: context for the curve.
  const maxH = innerH / 3;
  const exposureY = (v) => yBase - maxH * v / maxWeight;
  if (exposure.kind === "density") {
    exposureDensity(svg, x, exposure.y, sx, exposureY, yBase, scaleKey);
  } else {
    const nominalW = x.length > 1
      ? Math.min(Math.abs(sx(x[1]) - sx(x[0])) * 0.7, innerW / 12)
      : innerW / 12;
    for (let i = 0; i < exposure.y.length; i++) {
      const h = Math.max(1, maxH * exposure.y[i] / maxWeight);
      const bar = el("rect", {
        x: sx(x[i]) - nominalW / 2,
        y: yBase - h,
        width: nominalW,
        height: h,
        rx: 2,
        ry: 2,
        class: waiting.has(i) ? "exposure waiting" : "exposure"
      });
      // A level a waiting change groups or ungroups shows its bar dashed, in
      // the colour of the group it joins or leaves.
      if (waiting.has(i)) {
        const slot = waiting.get(i);
        bar.setAttribute(
          "style",
          `fill: ${levelGroupColor(slot, 0.22)}; stroke: ${levelGroupColor(slot, 0.95)}`
        );
      }
      svg.appendChild(bar);
    }
  }
  exposureAxis(svg, margin.left + innerW, yBase, maxH, maxWeight);
}

function exposureDensity(svg, x, y, sx, exposureY, yBase, scaleKey) {
  const top = stableString(y, x, scaleKey, () => curveString(x, y, sx, exposureY));
  const right = `L ${sx(x[x.length - 1]).toFixed(2)} ${yBase.toFixed(2)}`;
  const left = `L ${sx(x[0]).toFixed(2)} ${yBase.toFixed(2)} Z`;
  svg.appendChild(el("path", { d: `${top} ${right} ${left}`, class: "exposure-density" }));
  // The strip's top edge on its own, for a theme that outlines it.
  svg.appendChild(el("path", { d: top, class: "exposure-edge" }));
}

// The strip's scale: its top and bottom, ticked on the right edge. The legend
// names it.
function exposureAxis(svg, x, yBase, maxH, maxWeight) {
  line(svg, x, yBase - maxH, x, yBase, "exposure-axis");
  for (const value of [0, maxWeight]) {
    const y = yBase - maxH * value / maxWeight;
    line(svg, x, y, x + 4, y, "exposure-axis");
    text(svg, x + 7, y + 3.5, fmtCount(value), "tick-label", "start");
  }
}

function path(svg, x, y, sx, sy, cls, points) {
  const node = el("path", { d: curveString(x, y, sx, sy, points), class: cls });
  svg.appendChild(node);
  return node;
}

// The strings of series a drag leaves alone: the reference curves, the
// intervals and the exposure, never the edited curve, which it writes in
// place. Each lives as long as its series' array, and holds while that array's
// x and the chart's scales are the ones it was drawn with.
const stableStrings = new WeakMap();

function stableString(series, x, scaleKey, build) {
  const known = stableStrings.get(series);
  if (known && known.x === x && known.scaleKey === scaleKey) return known.d;
  const d = build();
  stableStrings.set(series, { x, scaleKey, d });
  return d;
}

function stablePath(svg, x, y, sx, sy, cls, scaleKey, points) {
  const d = stableString(y, x, scaleKey, () => curveString(x, y, sx, sy, points));
  svg.appendChild(el("path", { d, class: cls }));
}

function band(svg, x, lower, upper, sx, sy, cls, scaleKey, points) {
  const d = stableString(lower, x, scaleKey, () => bandString(x, lower, upper, sx, sy, points));
  svg.appendChild(el("path", { d, class: cls }));
}

// Each level fitted free, behind the curve, as its relativity to the
// reference: a line joining them, broken at a level with no free value, and
// on it an open diamond, filled where the smoothing overrides the level. Each
// level's interval against the reference shows with Reference CI. The whole
// series steps DODGE right of the levels, beside the curve's own intervals.
// The comparison never rescales the chart; a level off it sits at its edge.
function drawFreeLevels(svg, marks, joined, { sx, sy, yMin, yMax, intervals, fmtY = fmt }) {
  const layer = el("g", { class: "free-levels" });
  svg.appendChild(layer);
  // The overlay never rescales the chart: what lies past it is drawn at its edge.
  const clamp = (/** @type {number} */ value) => Math.min(Math.max(value, yMin), yMax);
  const inside = (/** @type {number} */ value) => sy(clamp(value));
  const dodged = (/** @type {number} */ value) => sx(value) + DODGE;
  for (const run of joined ? unsmoothedRuns(joined) : []) {
    if (run.x.length > 1) path(layer, run.x, run.y.map(clamp), dodged, sy, "free-line");
  }
  for (const mark of marks) {
    const px = dodged(mark.x);
    const flagged = mark.flagged ? " is-flagged" : "";
    if (intervals) {
      const whisker = line(
        layer, px, inside(mark.upper), px, inside(mark.lower), `free-whisker${flagged}`
      );
      const said = el("title", {});
      said.textContent = `${mark.level} fitted free: 95% interval against the reference, `
        + `${fmtY(mark.lower)} to ${fmtY(mark.upper)}`;
      whisker.appendChild(said);
    }
    const py = inside(mark.y);
    const node = el("path", { d: diamond(px, py, 4.5), class: `free-level${flagged}` });
    node.setAttribute("data-level", mark.level);
    const title = el("title", {});
    title.textContent = `${mark.level} fitted free: ${fmtY(mark.y)} (${fmtY(mark.lower)} to `
      + `${fmtY(mark.upper)})${mark.flagged ? "; the smoothing overrides it" : ""}`;
    node.appendChild(title);
    layer.appendChild(node);
  }
}

// The spline fitted with its smoothing switched off, solid over the curve:
// one path per run between values that are not finite, a dot for a point
// alone. Its hover text names what it is.
function drawUnsmoothed(svg, series, line, sx, sy) {
  const layer = el("g", { class: "unsmoothed-layer" });
  svg.appendChild(layer);
  const label = `${line.term} fitted with its smoothing switched off`
    + `${line.note ? `. ${line.note}` : ""}`;
  for (const run of unsmoothedRuns(series)) {
    const node = run.x.length > 1
      ? path(layer, run.x, run.y, sx, sy, "unsmoothed")
      : el("circle", { cx: sx(run.x[0]), cy: sy(run.y[0]), r: 2.6, class: "unsmoothed-dot" });
    if (!node.parentNode) layer.appendChild(node);
    const title = el("title", {});
    title.textContent = label;
    node.appendChild(title);
  }
}

// A level a waiting change takes off the curve, or puts back on it: a dashed
// ring round its point until Refit.
function drawWaitingSpecials(svg, term, view, sx, sy) {
  const { freed, returned } = waitingSpecials(term);
  if (!Array.isArray(view.levels)) return;
  for (const [labels, change] of [[freed, "made special"], [returned, "put back on the curve"]]) {
    for (const label of labels) {
      const index = view.levels.map(String).indexOf(label);
      if (index < 0) continue;
      const ring = el("circle", {
        cx: sx(view.x[index]),
        cy: sy(view.y[index]),
        r: 9,
        class: "pending-special-ring"
      });
      ring.setAttribute("data-level", label);
      const title = el("title", {});
      title.textContent = `${label} will be ${change} at the next Refit`;
      ring.appendChild(title);
      svg.appendChild(ring);
    }
  }
}

function diamond(cx, cy, r) {
  const at = (/** @type {number} */ v) => v.toFixed(2);
  return `M ${at(cx)} ${at(cy - r)} L ${at(cx + r)} ${at(cy)} L ${at(cx)} ${at(cy + r)} `
    + `L ${at(cx - r)} ${at(cy)} Z`;
}

function errorBars(svg, x, lower, upper, sx, sy) {
  const cap = 6;
  for (let i = 0; i < x.length; i++) {
    // A level with no interval (a separated level's) draws no whisker.
    if (lower[i] === null || upper[i] === null) continue;
    const px = sx(x[i]);
    const lo = sy(lower[i]);
    const hi = sy(upper[i]);
    line(svg, px, hi, px, lo, "ci-whisker");
    line(svg, px - cap, hi, px + cap, hi, "ci-whisker");
    line(svg, px - cap, lo, px + cap, lo, "ci-whisker");
  }
}

// One quiet row above the plot, ending at `right`: the series, then the
// exposure strip's swatch.
function legend(
  svg, right, y, { originalProjected, hasPrevious, unsmoothed, freeLevels, exposureLabel }
) {
  const items = [["original", originalProjected ? "original projection" : "original"]];
  if (hasPrevious) items.push(["previous-edit", "previous edit"]);
  items.push(["edited", "current edit"]);
  if (unsmoothed) items.push(["unsmoothed", "unsmoothed"]);
  if (freeLevels) items.push(["free-level", freeLevels]);
  if (exposureLabel) items.push(["legend-swatch", exposureLabel]);
  const keyWidth = 22;
  const gap = 18;
  const widths = items.map(([, label]) => keyWidth + 6 + label.length * 5.6);
  let x = right - widths.reduce((total, width) => total + width + gap, -gap);
  items.forEach(([cls, label], index) => {
    if (cls === "legend-swatch") {
      svg.appendChild(el("rect", { x, y: y - 5, width: keyWidth, height: 10, rx: 2, ry: 2, class: cls }));
    } else if (cls === "free-level") {
      line(svg, x, y, x + keyWidth, y, "free-line");
      svg.appendChild(el("path", { d: diamond(x + keyWidth / 2, y, 4), class: cls }));
    } else {
      line(svg, x, y, x + keyWidth, y, cls);
    }
    text(svg, x + keyWidth + 6, y + 4, label, "legend", "start");
    x += widths[index] + gap;
  });
}
