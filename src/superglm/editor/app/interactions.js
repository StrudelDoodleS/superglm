import { fromDisplay, reachableDisplay, shiftDisplay } from "./chart/display.js";
import { axisSpan } from "./chart/geometry.js";
import { el } from "./chart/svg.js";
import { shiftedCurve } from "./chart/ordered_spline.js";
import { BESIDE, dragTo, droppedChange, grabMark } from "./rule_drag.js";
import { defineMachine } from "./state/machine.js";

// How long after its last tick a wheel counts as at rest.
const WHEEL_REST_MS = 160;
// A press that moves no further than this many SVG units in x and in y is a
// click; past it, a drag. The chart draws at its own CSS-pixel size, so an SVG
// unit is a pixel.
export const CLICK_SLOP = 3;
// A pressed level becomes a reorder once it moves further than this.
const ORDER_SLOP = 4;
// A click this close to the drawn curve, between its points, picks the point
// nearest by x.
const CURVE_SNAP_DISTANCE = 12;

/**
 * The plot's pointer gesture. A press starts one from `idle` and only from there, so a second
 * pointer pressed during a gesture starts nothing. A gesture ends on its own pointer's release,
 * or on `cancel`: its pointer cancelled or its capture lost. `shift_pressing`, `level_pressed` and
 * `end_pressed` wait on their slop, and become their drags on `slop`. `picking` is a press on a
 * rule's bracket, and `end_pressed` one on a rule's end, a place or a picked cap's bound, which a
 * release inside the click slop picks; `dragging_end` stages one change on release. `clicking` is
 * a press on empty plot in the Move tool, which a release inside the click slop makes a click there.
 */
export const GESTURE = defineMachine({
  name: "gesture",
  initial: "idle",
  moves: {
    idle: {
      press: "brushing", shift_press: "shift_pressing", middle_press: "panning",
      grab_point: "dragging_point", grab_control: "dragging_control",
      grab_level: "level_pressed", zoom_press: "boxing", grab_rule: "picking", click_press: "clicking",
      grab_end: "end_pressed"
    },
    picking: { release: "idle", cancel: "idle" },
    end_pressed: { slop: "dragging_end", release: "idle", cancel: "idle" },
    dragging_end: { release: "idle", cancel: "idle" },
    clicking: { release: "idle", cancel: "idle" },
    brushing: { release: "idle", cancel: "idle" },
    shift_pressing: { slop: "panning", release: "idle", cancel: "idle" },
    panning: { release: "idle", cancel: "idle" },
    dragging_point: { release: "idle", cancel: "idle" },
    dragging_control: { release: "idle", cancel: "idle" },
    level_pressed: { slop: "ordering", release: "idle", cancel: "idle" },
    ordering: { release: "idle", cancel: "idle" },
    boxing: { release: "idle", cancel: "idle" }
  }
});

export function bindInteractions(context) {
  const { svg } = context;
  const wheelOptions = { passive: false };
  // The gesture under way: its `kind`, the `pointerId` that holds it, and its own data, with
  // the node it draws on the plot (the brush, the zoom box, the order-drop marker) as `node`.
  // Drag previews are private payload clones; only the action controller may replace the
  // confirmed remote snapshot.
  let gesture = { kind: "idle" };
  // The wheel's rest timer; 0 while the wheel is at rest.
  let wheelRest = 0;

  // The one writer of the gesture. Leaving a state takes its node off the plot, and a
  // cancelled drag drops its preview. An event the state does not take changes nothing.
  function moveGesture(event, data = {}) {
    const next = GESTURE.next(gesture.kind, event);
    if (next === null) return;
    const was = gesture;
    was.node?.remove();
    gesture = next === "idle" ? { kind: next } : { pointerId: was.pointerId, ...data, kind: next };
    if (gesture.node) svg.appendChild(gesture.node);
    if (was.kind === "idle") svg.setPointerCapture(gesture.pointerId);
    if (event === "cancel" && (was.kind === "dragging_point" || was.kind === "dragging_control")) {
      context.clearPreviewTerm();
    }
    // A drag of a rule's end cancelled draws the marks as the chart now has them; the status line
    // says again what it said before the end stopped beside another rule.
    if (was.kind === "dragging_end" && event === "cancel" && svg._ruleFrame) context.drawRuleDrag(svg._ruleFrame, null);
    if (was.kind === "dragging_end" && was.beside) context.say(null);
    syncGestureFlag();
  }

  // `svg._gesture` has the chart draw without its hidden points while a pan runs or the wheel
  // turns, and draw them again once neither does. Only this function writes it.
  function syncGestureFlag() {
    const busy = gesture.kind === "panning" || wheelRest !== 0;
    if (busy === Boolean(svg._gesture)) return;
    svg._gesture = busy;
    if (!busy) context.redrawChart?.();
  }

  const holds = (event) => gesture.kind !== "idle" && event.pointerId === gesture.pointerId;
  // Another feature was chosen, or an Undo or a zoom redrew the chart under a drag of a rule's end
  // with other rules or scales.
  const stale = ({ frame, owner }) =>
    owner !== context.selectedTerm() || (frame !== svg._ruleFrame && ruleKey(frame) !== ruleKey(svg._ruleFrame));

  // What a press starts: the event that starts it and the data it carries, or null for a
  // press that starts nothing. It changes nothing itself.
  function pressFor(event, term) {
    const target = event.target && event.target.dataset ? event.target.dataset : {};
    const index = target.index === undefined ? null : Number(target.index);
    // A rule's end is dragged with the screen's transform as it was at the press.
    const inverse = svg.getScreenCTM()?.inverse();
    const start = svgPoint(context, event, inverse);
    const mode = context.mode();
    // A middle press pans at once. A Shift press waits: once it moves past the
    // click slop it pans, and released inside it, it is a Shift-click.
    if (event.button === 1 && svg._scale) {
      return { event: "middle_press", data: panFrom(svg._scale, start), prevent: true };
    }
    if (event.shiftKey && svg._scale) return { event: "shift_press", data: { start, index }, prevent: true };
    const mark = event.target?.closest?.("[data-rule-index]");
    // Prevented, so the press does not focus the mark and open its popover over the palette.
    if (mark && (mode === "select" || mode === "move")) {
      const drag = grabMark(svg._ruleFrame, mark.dataset);
      const owner = context.selectedTerm();
      return { event: drag ? "grab_end" : "grab_rule", data: { start, mark: mark.dataset, inverse, owner, ...drag }, prevent: true };
    }
    if (mode === "handles") {
      if (target.controlIndex === undefined || context.changeHeld()) return null;
      return controlGrab(context, term, Number(target.controlIndex));
    }
    if (mode === "move" && index === null) return { event: "click_press", data: { start } };
    if (mode === "move") return context.changeHeld() ? null : pointGrab(context, term, index);
    if (mode === "zoom") {
      return svg._scale ? { event: "zoom_press", data: { start, node: boxNode("brush box-zoom", start) } } : null;
    }
    if (mode !== "select") return null;
    // Ctrl/Cmd marks the press a toggle; it is decided as a click or a box on
    // release, like any other press.
    const toggle = isToggleClick(event);
    const level = !toggle && index !== null ? levelGrab(context, term, index, start) : null;
    if (level) return { event: "grab_level", data: level, prevent: true };
    return { event: "press", data: { start, pressed: index, toggle, node: boxNode("brush", start) }, prevent: toggle };
  }

  // An interaction is looked at, never edited: a press there pans (middle or Shift) or, in the
  // Zoom tool, boxes a zoom, and starts nothing else.
  function viewPress(event) {
    if (!svg._scale) return null;
    const start = svgPoint(context, event);
    if (event.button === 1 || event.shiftKey) return { event: "middle_press", data: panFrom(svg._scale, start), prevent: true };
    return context.mode() === "zoom" ? { event: "zoom_press", data: { start, node: boxNode("brush box-zoom", start) } } : null;
  }

  function onPointerDown(event) {
    // A press by the pointer that holds the gesture means that gesture's release was lost.
    if (event.pointerId === gesture.pointerId) moveGesture("cancel");
    const kind = context.feature().kind;
    const term = kind === "term" ? context.currentTerm() : null;
    const press = kind === "interaction" ? viewPress(event) : term && pressFor(event, term);
    if (!press || GESTURE.next(gesture.kind, press.event) === null) return;
    if (press.prevent) event.preventDefault();
    moveGesture(press.event, { ...press.data, pointerId: event.pointerId });
    if (gesture.kind === "dragging_point" && gesture.selectsPoint) {
      context.setPreviewTerm(gesture.term, gesture.preview, Array.from(gesture.selection));
    }
  }

  // A pressed level becomes a reorder past ORDER_SLOP; the drop marker follows the pointer.
  function orderTo(point) {
    if (gesture.kind === "level_pressed" && movedPast(gesture.start, point, ORDER_SLOP)) {
      moveGesture("slop", gesture);
    }
    gesture.targetIndex = targetIndexFromPoint(context, point);
    if (gesture.kind === "ordering") drawOrderDropPreview(context, gesture);
  }

  // An end, a place or a cap's bound follows the pointer and nothing is written until the drop.
  function dragEnd(drag, point) {
    if (stale(drag)) return cancel();
    const { moved, beside } = dragTo(drag, point);
    if (beside !== drag.beside) context.say(beside ? BESIDE : null);
    Object.assign(drag, { moved, beside });
    context.drawRuleDrag(drag.frame, moved);
  }

  function onPointerMove(event) {
    if (!holds(event)) return;
    const point = svgPoint(context, event, gesture.inverse);
    const drag = gesture;
    switch (drag.kind) {
      case "panning":
        panZoomView(context, drag, point);
        return;
      case "shift_pressing":
        if (!movedPast(drag.start, point)) return;
        if (!svg._scale) return moveGesture("cancel");
        moveGesture("slop", panFrom(svg._scale, drag.start));
        panZoomView(context, gesture, point);
        return;
      case "dragging_control": {
        const term = drag.preview;
        const value = yFromPoint(context, point);
        drag.value = value;
        if (term.controls && term.controls.y) {
          term.controls.y[drag.index] = value;
        }
        if (term.controls && term.controls.log_effect) {
          const logValue = fromDisplay(term.display, value);
          term.controls.log_effect[drag.index] = logValue;
          if (term.controls.build_log_effect && term.controls.basis_index) {
            const buildIndex = term.controls.basis_index[drag.index];
            term.controls.build_log_effect[buildIndex] = logValue;
          }
        }
        previewControlCurve(term, drag, value);
        context.setPreviewTerm(drag.term, term, Array.from(context.currentSelection()));
        context.onDragFrame(drag.term, drag.preview);
        return;
      }
      case "dragging_point": {
        const term = drag.preview;
        const value = yFromPoint(context, point);
        drag.delta = value - drag.startValue;
        updateDraggedSourceValues(term, drag, context);
        context.setPreviewTerm(drag.term, term, Array.from(drag.selection));
        context.onDragFrame(drag.term, drag.preview);
        return;
      }
      case "level_pressed":
      case "ordering":
        orderTo(point);
        return;
      case "end_pressed":
        if (movedPast(drag.start, point)) moveGesture("slop", drag);
        if (gesture.kind === "dragging_end") dragEnd(gesture, point);
        return;
      case "dragging_end":
        dragEnd(drag, point);
        return;
      case "picking":
      case "clicking":
        return;
      default:
        drawBox(drag.node, drag.start, point);
    }
  }

  async function onPointerUp(event) {
    if (!holds(event)) return;
    const point = svgPoint(context, event, gesture.inverse);
    if (gesture.kind === "level_pressed" || gesture.kind === "ordering") orderTo(point);
    const done = gesture;
    moveGesture("release");
    switch (done.kind) {
      case "shift_pressing": {
        if (context.mode() !== "select") return;
        const target = done.index ?? curveIndexNear(context, done.start);
        if (target !== null) await shiftClickPoint(context, target);
        return;
      }
      case "dragging_control": {
        const payload = {
          term: done.term,
          handle_index: done.index,
          value: done.value,
          handle_count: done.preview.controls ? done.preview.controls.count : undefined
        };
        const result = await context.actions.executeStateMutation({
          name: "control", path: "/control", payload
        });
        if (!result || !result.ok) context.clearPreviewTerm();
        return;
      }
      case "dragging_point": {
        const term = done.preview;
        const displayValue = displayedTermValue(term, done.displayIndex, context);
        const payload = {
          term: done.term,
          indices: done.indices,
          values: valuesForSourceIndices(term, done.indices, done.sourceForPoint, displayValue)
        };
        const result = await context.actions.executeStateMutation({
          name: "drag", path: "/drag", payload
        });
        if (!result || !result.ok) context.clearPreviewTerm();
        return;
      }
      case "ordering":
        await context.actions.executeStateMutation({
          name: "reorder_levels",
          path: "/reorder_levels",
          payload: { term: context.selectedTerm(), target_index: done.targetIndex }
        });
        return;
      case "level_pressed":
        // A click on a selected level keeps the selection for dragging and
        // anchors the next Shift-click there.
        context.setSelectionAnchor({ term: context.selectedTerm(), index: done.pressed });
        return;
      case "boxing":
        applyBoxZoom(context, done.start, point);
        return;
      case "clicking":
        if (!movedPast(done.start, point)) letGo(context);
        return;
      case "picking":
        if (!movedPast(done.start, point)) pickMark(context, done.owner, done.mark);
        return;
      case "end_pressed":
        pickMark(context, done.owner, done.mark);
        return;
      case "dragging_end": {
        const change = !stale(done) && droppedChange(done);
        const { pick } = done.frame;
        // The chart redraws from the change staged, and the drop keeps every rule at its index, so
        // the picked rule whose mark was dragged is picked again. Otherwise the marks go back.
        const own = pick && pick.list === done.pick.list && pick.index === done.pick.index;
        if (change && (await context.stageRules(change))) {
          if (own) pickMark(context, done.owner, { ruleIndex: pick.index, ruleList: pick.list, ruleEnd: pick.side });
        } else if (svg._ruleFrame) context.drawRuleDrag(svg._ruleFrame, null);
        return;
      }
      case "brushing": {
        if (movedPast(done.start, point)) {
          context.actions.setSelection(
            context.selectedTerm(),
            sourceIndicesForDisplayIndices(context, indicesInBox(context, done.start, point))
          );
          return;
        }
        const target = done.pressed ?? curveIndexNear(context, done.start);
        if (target !== null) clickPoint(context, target, done.toggle);
        else letGo(context);
      }
    }
  }

  // A wheel can tick faster than the chart draws: the ticks of a frame make one zoom.
  let wheelFrame = 0;
  let wheelFactor = 1;
  let wheelPoint = null;

  function onWheel(event) {
    if (!svg._scale || !wheelZooms(context, event)) return;
    event.preventDefault();
    clearTimeout(wheelRest);
    wheelRest = setTimeout(() => {
      wheelRest = 0;
      syncGestureFlag();
    }, WHEEL_REST_MS);
    syncGestureFlag();
    wheelFactor *= event.deltaY < 0 ? 0.82 : 1.22;
    wheelPoint = svgPoint(context, event);
    if (wheelFrame) return;
    wheelFrame = requestAnimationFrame(() => {
      wheelFrame = 0;
      const factor = wheelFactor;
      wheelFactor = 1;
      if (svg._scale) zoomAround(context, wheelPoint, factor);
    });
  }

  const cancel = () => moveGesture("cancel");
  // Only its own pointer's cancel or lost capture ends a gesture: a refused touch loses its own.
  const lost = (event) => { if (holds(event)) cancel(); };

  svg.addEventListener("pointerdown", onPointerDown);
  svg.addEventListener("pointermove", onPointerMove);
  svg.addEventListener("pointerup", onPointerUp);
  svg.addEventListener("pointercancel", lost);
  svg.addEventListener("lostpointercapture", lost);
  svg.addEventListener("wheel", onWheel, wheelOptions);

  return {
    resetZoomView: () => context.clearZoom(context.zoomKey()),
    cancel,
    /** Escape: a press or drag of a rule's end stops, staging nothing. Whether one did. */
    cancelDrag() {
      if (gesture.kind !== "end_pressed" && gesture.kind !== "dragging_end") return false;
      cancel();
      return true;
    },
    destroy() {
      svg.removeEventListener("pointerdown", onPointerDown);
      svg.removeEventListener("pointermove", onPointerMove);
      svg.removeEventListener("pointerup", onPointerUp);
      svg.removeEventListener("pointercancel", lost);
      svg.removeEventListener("lostpointercapture", lost);
      svg.removeEventListener("wheel", onWheel, wheelOptions);
      cancelAnimationFrame(wheelFrame);
      wheelFrame = 0;
      clearTimeout(wheelRest);
      wheelRest = 0;
      cancel();
    }
  };
}

// A plain wheel zooms the chart once a press inside it, or focus, made it the chart the wheel
// works on (views/chart_focus.js), and in the Zoom tool; otherwise a scroll that passes over the
// chart moves the page and leaves the zoom. Ctrl or Cmd with the wheel always zooms, and so does
// a trackpad pinch, which browsers send as a wheel with ctrlKey.
function wheelZooms(context, event) {
  return Boolean(event.ctrlKey || event.metaKey || context.mode() === "zoom" || context.wheelActive?.());
}

// A press on a point in the Move tool drags it, with the selection when the selection
// holds it.
function pointGrab(context, activeTerm, displayIndex) {
  const selection = context.currentSelection();
  const sourceForPoint = sourceIndicesForDisplayIndex(context, displayIndex);
  const selectionTouchesPoint = sourceForPoint.some((sourceIndex) => selection.has(sourceIndex));
  const indices = selectionTouchesPoint
    ? Array.from(selection).sort((a, b) => a - b)
    : sourceForPoint;
  const affectedIndices = structuralEditSourceIndices(activeTerm, indices);
  const preview = structuredClone(activeTerm);
  preview.edited = true; // where the fit's rules bind says nothing of the curve dragged
  // A dragged level leaves the spline until Python redraws it: join the dots.
  if (preview.spline_view) preview.spline_view = { ...preview.spline_view, fits_levels: false };
  return {
    event: "grab_point",
    data: {
      term: context.selectedTerm(),
      preview,
      selection: selectionTouchesPoint ? selection : new Set(sourceForPoint),
      // A press outside the selection selects the point, so its preview shows at once.
      selectsPoint: !selectionTouchesPoint,
      displayIndex,
      sourceForPoint,
      startValue: displayedTermValue(preview, displayIndex, context),
      indices,
      affectedIndices,
      affectedValues: affectedIndices.map((j) => preview.y[j]),
      delta: 0
    }
  };
}

function controlGrab(context, activeTerm, i) {
  const preview = structuredClone(activeTerm);
  preview.edited = true;
  if (!preview.controls) return null;
  return {
    event: "grab_control",
    data: {
      term: context.selectedTerm(),
      preview,
      index: i,
      startValue: preview.controls.y[i],
      value: preview.controls.y[i],
      baseY: preview.y.slice(),
      basis: preview.controls.basis ? preview.controls.basis[i] : null,
      // An ordered spline also moves its drawn curve, sampled on its grid.
      gridBasis: splineGridRow(preview.controls, i),
      baseCurve: preview.spline_view && Array.isArray(preview.spline_view.y)
        ? preview.spline_view.y.slice()
        : null
    }
  };
}

// A press on a selected level of a categorical term drawn expanded may reorder the selection.
function levelGrab(context, term, index, start) {
  const selection = context.currentSelection();
  if ((context.svg._scale || {}).displayIsCollapsed) return null;
  if (!Array.isArray(term.levels) || !term.levels.length) return null;
  if ((term.term_type || term.kind || "") !== "categorical" || !selection.has(index)) return null;
  return {
    start,
    pressed: index,
    indices: Array.from(selection).sort((a, b) => a - b),
    targetIndex: index,
    node: null
  };
}

// Ctrl or Cmd adds or removes one point, on any term.
function isToggleClick(event) {
  return Boolean(event.ctrlKey || event.metaKey);
}

// What a drag of a rule's end reads off the chart: its declared rules and its scales.
const ruleKey = (frame) => frame && JSON.stringify([frame.term.marks?.declared, frame.xMin, frame.xMax, frame.yMin, frame.yMax, frame.plot]);

function movedPast(start, point, slop = CLICK_SLOP) {
  return Math.abs(point.x - start.x) > slop || Math.abs(point.y - start.y) > slop;
}

// A click on a rule's bracket picks the rule; on its end, a place or a cap's bound, that.
function pickMark(context, term, { ruleIndex, ruleList = "rules", ruleEnd }) {
  // The user can switch features before release or while the drop is being staged.
  if (term !== context.selectedTerm()) return;
  const pick = { term, index: Number(ruleIndex) };
  context.actions.moveSubject(ruleEnd ? { type: "pick_end", ...pick, list: ruleList, side: ruleEnd } : { type: "pick", ...pick });
}

// A click on empty plot keeps a point selection, and lets go of a picked rule.
function letGo(context) {
  if (!context.currentSelection().size) context.actions.setSelection(context.selectedTerm(), []);
}

// A click on one display point selects it alone, or with Ctrl/Cmd toggles it,
// and either way makes it the anchor of the next Shift-click.
function clickPoint(context, displayIndex, toggle) {
  const term = context.selectedTerm();
  const source = sourceIndicesForDisplayIndices(context, [displayIndex]);
  context.setSelectionAnchor({ term, index: source[0] });
  context.actions.setSelection(
    term,
    toggle ? toggleSourceSelection(context.currentSelection(), source) : source
  );
}

// A Shift-click selects every display point between the anchor and this one
// by x, whatever their heights, and leaves the anchor where it is. With no
// anchor on this term it is a plain click. The span is kept, by source index,
// before it is selected, so the chart can tag its far end and the status line
// name its range while the selection is that span.
function shiftClickPoint(context, displayIndex) {
  const term = context.selectedTerm();
  const anchor = anchorDisplayIndex(context, term);
  if (anchor === null) {
    clickPoint(context, displayIndex, false);
    return;
  }
  const indices = sourceIndicesForDisplayIndices(
    context,
    displayIndicesBetween(context, anchor, displayIndex)
  );
  context.setSelectionSpan({
    term,
    from: context.selectionAnchor().index,
    to: sourceIndicesForDisplayIndices(context, [displayIndex])[0],
    indices
  });
  context.actions.setSelection(term, indices);
}

// The anchor is a source index, so it survives a switch between the expanded
// and collapsed displays; this finds the display point that shows it.
function anchorDisplayIndex(context, term) {
  const anchor = context.selectionAnchor();
  if (!anchor || anchor.term !== term) return null;
  const scale = context.svg._scale || {};
  const count = Array.isArray(scale.x) ? scale.x.length : 0;
  if (!scale.displayIsCollapsed) return anchor.index < count ? anchor.index : null;
  const mapping = Array.isArray(scale.displayToSourceIndices) ? scale.displayToSourceIndices : [];
  const display = mapping.findIndex(
    (source) => Array.isArray(source) && source.map(Number).includes(anchor.index)
  );
  return display >= 0 ? display : null;
}

function displayIndicesBetween(context, from, to) {
  const x = context.svg._scale.x;
  const lo = Math.min(Number(x[from]), Number(x[to]));
  const hi = Math.max(Number(x[from]), Number(x[to]));
  const indices = [];
  for (let i = 0; i < x.length; i++) {
    const value = Number(x[i]);
    if (value >= lo && value <= hi) indices.push(i);
  }
  return indices;
}

// The display point a click on the drawn curve means: the nearest by x, when
// the click is inside the plot and within CURVE_SNAP_DISTANCE of the curve.
function curveIndexNear(context, point) {
  const scale = context.svg._scale;
  if (!scale || !Array.isArray(scale.x) || !scale.x.length) return null;
  const { sx, sy, x, y, margin, innerW, innerH } = scale;
  if (
    point.x < margin.left || point.x > margin.left + innerW ||
    point.y < margin.top || point.y > margin.top + innerH
  ) {
    return null;
  }
  let nearest = 0;
  let distance = Math.hypot(point.x - sx(x[0]), point.y - sy(y[0]));
  for (let i = 1; i < x.length; i++) {
    distance = Math.min(
      distance,
      segmentDistance(point, sx(x[i - 1]), sy(y[i - 1]), sx(x[i]), sy(y[i]))
    );
    if (Math.abs(sx(x[i]) - point.x) < Math.abs(sx(x[nearest]) - point.x)) nearest = i;
  }
  return distance <= CURVE_SNAP_DISTANCE ? nearest : null;
}

function segmentDistance(point, x0, y0, x1, y1) {
  const dx = x1 - x0;
  const dy = y1 - y0;
  const length2 = dx * dx + dy * dy;
  const t = length2 > 0
    ? Math.max(0, Math.min(1, ((point.x - x0) * dx + (point.y - y0) * dy) / length2))
    : 0;
  return Math.hypot(point.x - (x0 + t * dx), point.y - (y0 + t * dy));
}

function toggleSourceSelection(selection, sourceIndices) {
  const next = new Set(selection);
  const allSelected = sourceIndices.every((index) => next.has(index));
  for (const index of sourceIndices) {
    if (allSelected) next.delete(index);
    else next.add(index);
  }
  return Array.from(next).sort((a, b) => a - b);
}

function sourceIndicesForDisplayIndex(context, displayIndex) {
  const index = Number(displayIndex);
  const scale = context.svg._scale || {};
  if (!scale.displayIsCollapsed) return [index];
  const mapping = scale.displayToSourceIndices;
  if (!Array.isArray(mapping)) return [index];
  const source = mapping[index];
  if (!Array.isArray(source) || !source.length) return [index];
  return source.map(Number).filter((i) => Number.isInteger(i) && i >= 0);
}

function sourceIndicesForDisplayIndices(context, displayIndices) {
  const out = new Set();
  for (const displayIndex of displayIndices) {
    for (const sourceIndex of sourceIndicesForDisplayIndex(context, displayIndex)) {
      out.add(sourceIndex);
    }
  }
  return Array.from(out).sort((a, b) => a - b);
}

function displayedTermValue(term, displayIndex, context) {
  const scale = context.svg._scale || {};
  if (!scale.displayIsCollapsed) return term.y[displayIndex];
  const collapsed = term.group_display && term.group_display.collapsed;
  if (!collapsed || !Array.isArray(collapsed.y)) return term.y[displayIndex];
  return collapsed.y[displayIndex];
}

function updateDraggedSourceValues(term, drag, context) {
  for (let k = 0; k < drag.affectedIndices.length; k++) {
    term.y[drag.affectedIndices[k]] = reachableDisplay(
      term.display,
      drag.affectedValues[k] + drag.delta
    );
  }
  syncCollapsedDisplayFromRaw(term, context, drag.affectedIndices);
}

function structuralEditSourceIndices(term, sourceIndices) {
  const affected = new Set(sourceIndices);
  const groups = Array.isArray(term.level_groups) ? term.level_groups : [];
  for (const group of groups) {
    const members = Array.isArray(group.indices)
      ? group.indices.map(Number).filter(
        (index) => Number.isInteger(index) && index >= 0 && index < term.y.length
      )
      : [];
    if (!members.some((index) => affected.has(index))) continue;
    for (const index of members) affected.add(index);
  }
  return Array.from(affected).sort((a, b) => a - b);
}

function syncCollapsedDisplayFromRaw(term, context, sourceIndices) {
  const scale = context.svg._scale || {};
  if (!scale.displayIsCollapsed) return;
  const collapsed = term.group_display && term.group_display.collapsed;
  if (!collapsed || !Array.isArray(collapsed.y)) return;
  const touched = new Set(sourceIndices);
  const mapping = Array.isArray(scale.displayToSourceIndices) ? scale.displayToSourceIndices : [];
  for (let displayIndex = 0; displayIndex < mapping.length; displayIndex++) {
    const source = Array.isArray(mapping[displayIndex]) ? mapping[displayIndex].map(Number) : [];
    if (!source.some((index) => touched.has(index))) continue;
    const values = source.map((index) => term.y[index]).filter(Number.isFinite);
    if (values.length) {
      collapsed.y[displayIndex] = values.reduce((acc, value) => acc + value, 0) / values.length;
    }
  }
}

function valuesForSourceIndices(term, sourceIndices, sourceForMovedDisplayPoint, displayValue) {
  const moved = new Set(sourceForMovedDisplayPoint);
  return sourceIndices.map((sourceIndex) => (
    moved.has(sourceIndex) && Number.isFinite(displayValue) ? displayValue : term.y[sourceIndex]
  ));
}

function boxNode(className, start) {
  return el("rect", { class: className, x: start.x, y: start.y, width: 0, height: 0 });
}

function drawBox(node, start, point) {
  node.setAttribute("x", Math.min(start.x, point.x));
  node.setAttribute("y", Math.min(start.y, point.y));
  node.setAttribute("width", Math.abs(point.x - start.x));
  node.setAttribute("height", Math.abs(point.y - start.y));
}

function targetIndexFromPoint(context, point) {
  const term = context.currentTerm();
  const levels = term && Array.isArray(term.levels) ? term.levels : [];
  if (!levels.length) return 0;
  const data = dataFromPoint(context, point);
  return Math.max(0, Math.min(levels.length, Math.round(data.x)));
}

function drawOrderDropPreview(context, drag) {
  const term = context.currentTerm();
  const scale = context.svg._scale;
  if (!term || !Array.isArray(term.levels) || !scale) return;
  drag.node?.remove();
  drag.node = null;
  const geometry = orderDropGeometry(term, scale, drag);
  if (!geometry) return;
  const group = el("g", {
    class: "order-drop-preview",
    "data-target-index": drag.targetIndex
  });
  group.appendChild(el("rect", {
    class: "order-drop-ghost",
    x: geometry.ghostX,
    y: scale.margin.top,
    width: geometry.ghostW,
    height: scale.innerH,
    rx: 5,
    ry: 5
  }));
  group.appendChild(el("line", {
    class: "order-drop-rail",
    x1: geometry.railX,
    y1: scale.margin.top,
    x2: geometry.railX,
    y2: scale.margin.top + scale.innerH
  }));
  group.appendChild(el("path", {
    class: "order-drop-arrow",
    d: [
      `M ${geometry.railX - 5} ${scale.margin.top + 8}`,
      `L ${geometry.railX} ${scale.margin.top + 2}`,
      `L ${geometry.railX + 5} ${scale.margin.top + 8}`
    ].join(" ")
  }));
  context.svg.appendChild(group);
  drag.node = group;
}

function orderDropGeometry(term, scale, drag) {
  const n = term.levels.length;
  if (!n || !drag.indices.length) return null;
  const selected = new Set(drag.indices);
  const remaining = Array.from({ length: n }, (_, i) => i).filter((i) => !selected.has(i));
  const rawTarget = Number(drag.targetIndex);
  const target = Math.max(0, Math.min(n, Number.isFinite(rawTarget) ? Math.round(rawTarget) : 0));
  const insertAt = remaining.filter((i) => i < target).length;
  const dataStep = categoricalDataStep(term);
  const pixelStep = Math.abs(scale.sx(term.x[0] + dataStep) - scale.sx(term.x[0]));
  const count = drag.indices.length;
  const firstSlot = Number(term.x[0] || 0) + insertAt * dataStep;
  const ghostX = scale.sx(firstSlot - dataStep / 2);
  const ghostW = Math.max(10, pixelStep * count);
  const railX = ghostX;
  return {
    ghostX,
    ghostW,
    railX
  };
}

function categoricalDataStep(term) {
  const x = Array.isArray(term.x) ? term.x.map(Number).filter(Number.isFinite) : [];
  if (x.length < 2) return 1;
  const diffs = [];
  for (let i = 1; i < x.length; i++) {
    const diff = Math.abs(x[i] - x[i - 1]);
    if (diff > 1e-12) diffs.push(diff);
  }
  return diffs.length ? Math.min(...diffs) : 1;
}

function svgPoint(context, event, inverse = context.svg.getScreenCTM()?.inverse()) {
  // Pointer events arrive in browser client coordinates. Use the SVG matrix
  // when available so selection boxes and handles stay aligned after resizing.
  if (inverse) {
    const point = context.svg.createSVGPoint();
    point.x = event.clientX;
    point.y = event.clientY;
    const svgPoint = point.matrixTransform(inverse);
    return { x: svgPoint.x, y: svgPoint.y };
  }
  const box = context.svg.getBoundingClientRect();
  const viewBox = context.svg.viewBox.baseVal;
  return {
    x: viewBox.x + (event.clientX - box.left) * viewBox.width / Math.max(box.width, 1e-12),
    y: viewBox.y + (event.clientY - box.top) * viewBox.height / Math.max(box.height, 1e-12)
  };
}

function yFromPoint(context, point) {
  const { yMin, yMax, margin, innerH } = context.svg._scale;
  const term = context.currentTerm();
  return reachableDisplay(
    term && term.display,
    yMax - ((point.y - margin.top) / Math.max(innerH, 1e-12)) * axisSpan(yMin, yMax)
  );
}

function dataFromPoint(context, point) {
  const { xMin, xMax, yMin, yMax, margin, innerW, innerH } = context.svg._scale;
  const x = xMin + ((point.x - margin.left) / Math.max(innerW, 1e-12)) * axisSpan(xMin, xMax);
  const y = yMax - ((point.y - margin.top) / Math.max(innerH, 1e-12)) * axisSpan(yMin, yMax);
  return { x, y };
}

function zoomAround(context, point, factor) {
  // Zoom is stored per term. The base ranges come from the current payload and
  // act as hard bounds so users can always get home.
  if (!context.svg._scale) return;
  const scale = context.svg._scale;
  const center = dataFromPoint(context, point);
  const xRange = scale.xMax - scale.xMin;
  const yRange = scale.yMax - scale.yMin;
  const minXRange = (scale.baseXMax - scale.baseXMin) / 200;
  const minYRange = (scale.baseYMax - scale.baseYMin) / 200;
  // A frame's ticks arrive as one factor, which stops at the smallest range.
  const tightest = Math.max(minXRange / xRange, minYRange / yRange);
  if (factor < tightest) {
    if (tightest >= 1) return;
    factor = tightest;
  }
  let xMin = center.x - (center.x - scale.xMin) * factor;
  let xMax = center.x + (scale.xMax - center.x) * factor;
  let yMin = center.y - (center.y - scale.yMin) * factor;
  let yMax = center.y + (scale.yMax - center.y) * factor;
  if (factor > 1 &&
      xRange >= scale.baseXMax - scale.baseXMin &&
      yRange >= scale.baseYMax - scale.baseYMin) {
    context.clearZoom(context.zoomKey());
    return;
  }
  xMin = Math.max(scale.baseXMin, xMin);
  xMax = Math.min(scale.baseXMax, xMax);
  yMin = Math.max(scale.baseYMin, yMin);
  yMax = Math.min(scale.baseYMax, yMax);
  if (xMax <= xMin || yMax <= yMin) return;
  context.setZoom(context.zoomKey(), { xMin, xMax, yMin, yMax });
}

function applyBoxZoom(context, start, end) {
  if (!context.svg._scale) return;
  const scale = context.svg._scale;
  const x0 = Math.max(scale.margin.left, Math.min(start.x, end.x));
  const x1 = Math.min(scale.margin.left + scale.innerW, Math.max(start.x, end.x));
  const y0 = Math.max(scale.margin.top, Math.min(start.y, end.y));
  const y1 = Math.min(scale.margin.top + scale.innerH, Math.max(start.y, end.y));
  if (x1 - x0 < 8 || y1 - y0 < 8) return;
  const lo = dataFromPoint(context, { x: x0, y: y1 });
  const hi = dataFromPoint(context, { x: x1, y: y0 });
  const xMin = Math.max(scale.baseXMin, Math.min(lo.x, hi.x));
  const xMax = Math.min(scale.baseXMax, Math.max(lo.x, hi.x));
  const yMin = Math.max(scale.baseYMin, Math.min(lo.y, hi.y));
  const yMax = Math.min(scale.baseYMax, Math.max(lo.y, hi.y));
  if (xMax <= xMin || yMax <= yMin) return;
  context.setZoom(context.zoomKey(), { xMin, xMax, yMin, yMax });
}

function panFrom(scale, start) {
  // Panning is intentionally chorded behind Shift or middle click so ordinary
  // drag-select remains the default interaction. `start` is where the press
  // began, so a Shift press that turns into a pan keeps the ground it covered.
  return {
    start,
    xMin: scale.xMin,
    xMax: scale.xMax,
    yMin: scale.yMin,
    yMax: scale.yMax,
    baseXMin: scale.baseXMin,
    baseXMax: scale.baseXMax,
    baseYMin: scale.baseYMin,
    baseYMax: scale.baseYMax,
    innerW: scale.innerW,
    innerH: scale.innerH
  };
}

function panZoomView(context, panDrag, point) {
  const xRange = panDrag.xMax - panDrag.xMin;
  const yRange = panDrag.yMax - panDrag.yMin;
  const dx = (point.x - panDrag.start.x) / Math.max(panDrag.innerW, 1e-12) * xRange;
  const dy = (point.y - panDrag.start.y) / Math.max(panDrag.innerH, 1e-12) * yRange;
  let xMin = panDrag.xMin - dx;
  let xMax = panDrag.xMax - dx;
  let yMin = panDrag.yMin + dy;
  let yMax = panDrag.yMax + dy;
  [xMin, xMax] = clampPanRange(xMin, xMax, panDrag.baseXMin, panDrag.baseXMax);
  [yMin, yMax] = clampPanRange(yMin, yMax, panDrag.baseYMin, panDrag.baseYMax);
  context.setZoom(context.zoomKey(), { xMin, xMax, yMin, yMax });
}

function clampPanRange(min, max, baseMin, baseMax) {
  const range = max - min;
  const baseRange = baseMax - baseMin;
  if (!Number.isFinite(range) || range >= baseRange) return [baseMin, baseMax];
  if (min < baseMin) {
    max += baseMin - min;
    min = baseMin;
  }
  if (max > baseMax) {
    min -= max - baseMax;
    max = baseMax;
  }
  return [min, max];
}

function previewControlCurve(term, drag, value) {
  // Raw-basis handles can preview by applying the moved basis contribution to
  // the effect. Fallback handles post to Python before exact rebuilding.
  if (!drag.basis || !drag.baseY || drag.basis.length !== drag.baseY.length) return;
  const deltaLog = fromDisplay(term.display, value) - fromDisplay(term.display, drag.startValue);
  for (let i = 0; i < term.y.length; i++) {
    term.y[i] = reachableDisplay(
      term.display, shiftDisplay(term.display, drag.baseY[i], drag.basis[i], deltaLog)
    );
  }
  if (term.spline_view && drag.gridBasis && drag.baseCurve &&
      drag.gridBasis.length === drag.baseCurve.length) {
    term.spline_view.y = shiftedCurve(drag.baseCurve, drag.gridBasis, deltaLog, term.display);
  }
}

// The dragged handle's basis function on an ordered spline's drawing grid;
// null for every other term.
function splineGridRow(controls, index) {
  if (!Array.isArray(controls.grid_x) || !Array.isArray(controls.build_basis)) return null;
  const row = controls.build_basis[controls.basis_index ? controls.basis_index[index] : index];
  return Array.isArray(row) ? row : null;
}

function indicesInBox(context, a, b) {
  // Selection is strict: only points whose displayed markers fall inside the
  // drag box are selected. Plain clicks outside points do nothing.
  const { sx, sy, x, y } = context.svg._scale;
  const x0 = Math.min(a.x, b.x), x1 = Math.max(a.x, b.x);
  const y0 = Math.min(a.y, b.y), y1 = Math.max(a.y, b.y);
  const indices = [];
  for (let i = 0; i < y.length; i++) {
    const px = sx(x[i]), py = sy(y[i]);
    if (px >= x0 && px <= x1 && py >= y0 && py <= y1) indices.push(i);
  }
  return indices;
}

