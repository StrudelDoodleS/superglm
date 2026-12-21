// @ts-nocheck
import assert from "node:assert/strict";
import test from "node:test";
import { ruleContacts } from "../../src/superglm/editor/app/chart/rule_marks.js";

const interactionsModulePath = "../../src/superglm/editor/app/interactions.js";
const { GESTURE, bindInteractions } = await import(interactionsModulePath);

// A press draws a brush rectangle; a node keeps its attributes and whether it was removed.
globalThis.document = {
  createElementNS: () => ({
    attributes: {},
    setAttribute(name, value) { this.attributes[name] = value; },
    remove() { this.removed = true; },
  })
};
// The wheel's zoom waits for a frame that never comes here.
globalThis.requestAnimationFrame = () => 1;

function selectionHarness({ displayIsCollapsed, displayToSourceIndices = undefined }) {
  const listeners = new Map();
  const mutations = [];
  const svg = {
    _scale: { displayIsCollapsed, displayToSourceIndices },
    viewBox: { baseVal: { x: 0, y: 0, width: 100, height: 100 } },
    addEventListener(name, listener) {
      listeners.set(name, listener);
    },
    removeEventListener() {},
    setPointerCapture() {},
    appendChild() {},
    getScreenCTM() { return null; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; },
  };
  const term = {
    term_type: "categorical",
    levels: ["a", "b", "c", "d"],
    level_groups: [{ indices: [0, 1, 2, 3] }],
  };
  const context = {
    svg,
    currentTerm: () => term,
    currentSelection: () => new Set(),
    selectionAnchor: () => null,
    setSelectionAnchor() {},
    mode: () => "select",
    selectedTerm: () => "feature",
    feature: () => ({ kind: "term", name: "feature" }),
    zoomKey: () => "feature",
    actions: {
      setSelection(term, indices) {
        mutations.push({ term, indices });
      },
    },
  };

  bindInteractions(context);

  return {
    mutations,
    async ctrlClick(displayIndex) {
      const event = {
        button: 0,
        pointerId: 1,
        clientX: 10,
        clientY: 10,
        ctrlKey: true,
        metaKey: false,
        shiftKey: false,
        target: { dataset: { index: String(displayIndex) } },
        preventDefault() {},
      };
      await listeners.get("pointerdown")(event);
      await listeners.get("pointerup")(event);
    },
  };
}

function moveHarness({ mutationResult, held = false, levelGroups = [], mode = "move", display = undefined, yMin = 0, yMax = 10 }) {
  const listeners = new Map();
  const previews = [];
  const mutations = [];
  const frames = [];
  const drawn = [];
  let clears = 0;
  const svg = {
    _scale: {
      displayIsCollapsed: false,
      yMin,
      yMax,
      margin: { top: 0 },
      innerH: 100,
    },
    viewBox: { baseVal: { x: 0, y: 0, width: 100, height: 100 } },
    addEventListener(name, listener) { listeners.set(name, listener); },
    removeEventListener() {},
    setPointerCapture() {},
    appendChild(node) { drawn.push(node); },
    getScreenCTM() { return null; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 100, height: 100 }; },
  };
  const term = {
    term_type: "categorical",
    levels: ["a", "b", "c", "d"],
    level_groups: levelGroups,
    y: [2, 2, 4, 5],
    controls: mode === "handles" ? { y: [2], count: 1, basis: null } : null,
    ...(display ? { display } : {}),
  };
  const context = {
    svg,
    currentTerm: () => term,
    currentSelection: () => new Set(),
    mode: () => mode,
    changeHeld: () => held,
    selectedTerm: () => "feature",
    feature: () => ({ kind: "term", name: "feature" }),
    zoomKey: () => "feature",
    setPreviewTerm(_term, preview, selection) {
      previews.push({ preview, selection });
    },
    clearPreviewTerm() { clears += 1; },
    onDragFrame(term, preview) { frames.push({ term, preview }); },
    actions: {
      async executeStateMutation(descriptor) {
        mutations.push(descriptor);
        return mutationResult;
      },
      setSelection() {},
    },
  };

  bindInteractions(context);

  return {
    term,
    previews,
    mutations,
    frames,
    drawn,
    get clears() { return clears; },
    // One pointer event from `pointerId`, on point `index` when one is given.
    send(type, pointerId, index = null, clientY = 40) {
      return listeners.get(type)({
        type, button: 0, shiftKey: false, pointerId, clientX: 25, clientY,
        target: { dataset: index === null ? {} : { index: String(index) } },
        preventDefault() {},
      });
    },
    async drag(displayIndex, clientY = 40) {
      const event = {
        button: 0,
        shiftKey: false,
        target: {
          dataset: mode === "handles"
            ? { controlIndex: String(displayIndex) }
            : { index: String(displayIndex) }
        },
        pointerId: 1,
        clientX: 25,
        clientY,
      };
      await listeners.get("pointerdown")(event);
      listeners.get("pointermove")(event);
      await listeners.get("pointerup")(event);
    },
  };
}

test("expanded grouped levels remain individually selectable for regrouping", async () => {
  const harness = selectionHarness({ displayIsCollapsed: false });

  await harness.ctrlClick(0);

  assert.deepEqual(harness.mutations, [{ term: "feature", indices: [0] }]);
});

test("collapsed group points select all represented source levels", async () => {
  const harness = selectionHarness({
    displayIsCollapsed: true,
    displayToSourceIndices: [[0, 1, 2, 3]],
  });

  await harness.ctrlClick(0);

  assert.deepEqual(harness.mutations, [{ term: "feature", indices: [0, 1, 2, 3] }]);
});

test("a skipped point drag clears its private curve preview", async () => {
  const harness = moveHarness({ mutationResult: { ok: false, skipped: true } });

  await harness.drag(0);

  assert.equal(harness.previews.length > 0, true);
  assert.equal(harness.clears, 1);
});

test("a curve drag's preview shows no place its rules bind, and a cancelled one brings them back", async () => {
  const rule = { binding: { available: true, points: [{ x: 0, boundary: "slope" }], spans: [] } };
  const view = { x: [0, 1, 2, 3], displayToSourceIndices: [[0], [1], [2], [3]] };
  const places = (term) => ruleContacts(rule, term, view).points.length;
  for (const mode of ["move", "handles"]) {
    const harness = moveHarness({ mode, mutationResult: { ok: false, skipped: true } });
    harness.term.shape = { specials: [] };
    assert.equal(places(harness.term), 1);
    await harness.drag(0);
    assert.equal(places(harness.previews.at(-1).preview), 0);
    assert.equal(places(harness.term), 1);
    assert.equal(harness.clears, 1);
  }
});

test("no drag starts while another change runs", async () => {
  for (const mode of ["move", "handles"]) {
    const harness = moveHarness({ mode, held: true });
    await harness.drag(0);
    assert.deepEqual([harness.previews, harness.mutations], [[], []]);
  }
});

test("a skipped handle drag clears its private curve preview", async () => {
  const harness = moveHarness({
    mutationResult: { ok: false, skipped: true },
    mode: "handles",
  });

  await harness.drag(0);

  assert.equal(harness.previews.length > 0, true);
  assert.equal(harness.clears, 1);
});

test("every drag frame reports the dragged term and its preview", async () => {
  for (const mode of ["move", "handles"]) {
    const harness = moveHarness({ mutationResult: { ok: true, snapshot: {} }, mode });

    await harness.drag(0);

    assert.equal(harness.frames.length, 1, mode);
    assert.equal(harness.frames[0].term, "feature", mode);
    assert.equal(harness.frames[0].preview, harness.previews.at(-1).preview, mode);
  }
});

test("expanded structural groups move together without widening individual selection", async () => {
  const harness = moveHarness({
    mutationResult: { ok: true, snapshot: {} },
    levelGroups: [{ label: "a + b", indices: [0, 1] }],
  });

  await harness.drag(0);

  const latest = harness.previews.at(-1);
  assert.deepEqual(latest.selection, [0]);
  assert.equal(latest.preview.y[0], latest.preview.y[1]);
  assert.deepEqual(harness.mutations[0].payload.indices, [0]);
});

// SVG units are client pixels here: data x maps to 100 + 10x and relativity
// to 300 - 100y, on a plot 200 wide and 300 tall.
const SPLINE_X = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
const SPLINE_Y = [1, 2.5, 0.5, 2, 1, 2.8, 0.2, 1.5, 1, 2];

function gestureHarness({
  x = SPLINE_X,
  y = SPLINE_Y,
  levels = null,
  selection = [],
  anchor = null,
  displayToSourceIndices = null,
  mode = "select",
  ruleFrame = null,
  ...more
}) {
  const listeners = new Map();
  const mutations = [];
  const zooms = [];
  const state = { selection: new Set(selection), anchor, span: null };
  const scale = {
    sx: (value) => 100 + 10 * value,
    sy: (value) => 300 - 100 * value,
    x,
    y,
    xMin: 0, xMax: 20, yMin: 0, yMax: 3,
    baseXMin: 0, baseXMax: 20, baseYMin: 0, baseYMax: 3,
    margin: { left: 100, top: 0 },
    innerW: 200,
    innerH: 300,
    displayIsCollapsed: displayToSourceIndices !== null,
    displayToSourceIndices: displayToSourceIndices ?? x.map((_, i) => [i]),
  };
  const svg = {
    _scale: scale,
    _ruleFrame: ruleFrame,
    viewBox: { baseVal: { x: 0, y: 0, width: 400, height: 400 } },
    addEventListener(name, listener) { listeners.set(name, listener); },
    removeEventListener() {},
    setPointerCapture() {},
    appendChild() {},
    getScreenCTM() { return null; },
    getBoundingClientRect() { return { left: 0, top: 0, width: 400, height: 400 }; },
  };
  const term = { term_type: levels ? "categorical" : "spline", x, y, levels };
  const context = {
    svg,
    currentTerm: () => term,
    currentSelection: () => new Set(state.selection),
    selectionAnchor: () => state.anchor,
    setSelectionAnchor(next) { state.anchor = next; },
    setSelectionSpan(next) { state.span = next; },
    mode: () => mode,
    selectedTerm: () => "age",
    feature: () => ({ kind: "term", name: "age" }),
    zoomKey: () => "age",
    setZoom(_term, range) { zooms.push(range); },
    clearZoom() {},
    setPreviewTerm() {},
    clearPreviewTerm() {},
    actions: {
      setSelection(term, indices) {
        mutations.push({ term, indices });
        state.selection = new Set(indices);
      },
    },
    ...more,
  };
  const bound = bindInteractions(context);

  const pointAt = (i) => ({ x: scale.sx(x[i]), y: scale.sy(y[i]) });
  // One event of pointer 1 at `at`, on point `index` when one is given.
  const send = (type, at, keys = {}, index = null) => listeners.get(type)({
    button: 0,
    pointerId: 1,
    shiftKey: false,
    ctrlKey: false,
    metaKey: false,
    target: { dataset: index === null ? {} : { index: String(index) } },
    ...keys,
    clientX: at.x,
    clientY: at.y,
    preventDefault() {},
  });
  // Press, move once, release: on a point when `index` is given, else on
  // whatever lies under `at` (the curve, or empty plot).
  async function gesture({ index = null, at, to = at, keys = {} }) {
    await send("pointerdown", at, keys, index);
    send("pointermove", to, keys, index);
    await send("pointerup", to, keys, index);
  }

  return {
    ...bound,
    svg,
    send,
    mutations,
    zooms,
    state,
    pointAt,
    click: (i, keys = {}) => gesture({ index: i, at: pointAt(i), keys }),
    clickAt: (at, keys = {}) => gesture({ at, keys }),
    drag: (i, to, keys = {}) => gesture({ index: i, at: pointAt(i), to, keys }),
  };
}

test("a click on a point selects it alone and makes it the anchor", async () => {
  const chart = gestureHarness({ selection: [7, 8] });

  await chart.click(3);

  assert.deepEqual(chart.mutations, [{ term: "age", indices: [3] }]);
  assert.deepEqual(chart.state.anchor, { term: "age", index: 3 });
});

test("Shift-click selects every point between the anchor and the point by x, whatever their heights", async () => {
  const chart = gestureHarness({});

  await chart.click(2);
  await chart.click(6, { shiftKey: true });
  assert.deepEqual(chart.mutations.at(-1), { term: "age", indices: [2, 3, 4, 5, 6] });

  // The anchor stays put, so another Shift-click spans from it again.
  await chart.click(0, { shiftKey: true });
  assert.deepEqual(chart.mutations.at(-1), { term: "age", indices: [0, 1, 2] });
  assert.deepEqual(chart.state.anchor, { term: "age", index: 2 });
  assert.deepEqual(chart.zooms, []);
});

test("a Shift-click keeps the span it made, from the anchor to the point clicked", async () => {
  const chart = gestureHarness({});

  await chart.click(6);
  await chart.click(2, { shiftKey: true });
  assert.deepEqual(chart.state.span, { term: "age", from: 6, to: 2, indices: [2, 3, 4, 5, 6] });

  // Drawn collapsed, each end is the source level its display point shows first.
  const collapsed = gestureHarness({
    x: [0, 1, 2, 3],
    y: [1, 1.2, 0.8, 1.1],
    levels: ["a", "b", "c", "d", "e"],
    anchor: { term: "age", index: 4 },
    displayToSourceIndices: [[0], [1, 2], [3], [4]],
  });
  await collapsed.click(1, { shiftKey: true });
  assert.deepEqual(collapsed.state.span, { term: "age", from: 4, to: 1, indices: [1, 2, 3, 4] });
});

test("without an anchor on this term a Shift-click selects the point and anchors it", async () => {
  const chart = gestureHarness({ anchor: { term: "other", index: 1 } });

  await chart.click(5, { shiftKey: true });

  assert.deepEqual(chart.mutations, [{ term: "age", indices: [5] }]);
  assert.deepEqual(chart.state.anchor, { term: "age", index: 5 });
});

test("a Shift press pans only once it moves past the click slop", async () => {
  const chart = gestureHarness({});
  const from = chart.pointAt(4);

  await chart.drag(4, { x: from.x + 30, y: from.y }, { shiftKey: true });
  assert.deepEqual(chart.mutations, []);
  assert.ok(chart.zooms.length > 0);

  const panned = chart.zooms.length;
  await chart.drag(4, { x: from.x + 2, y: from.y - 2 }, { shiftKey: true });
  assert.equal(chart.zooms.length, panned);
  assert.deepEqual(chart.mutations, [{ term: "age", indices: [4] }]);
});

test("Ctrl/Cmd-click toggles one point on a spline and moves the anchor", async () => {
  const chart = gestureHarness({ selection: [1, 2] });

  await chart.click(5, { ctrlKey: true });
  assert.deepEqual(chart.mutations.at(-1), { term: "age", indices: [1, 2, 5] });

  await chart.click(2, { metaKey: true });
  assert.deepEqual(chart.mutations.at(-1), { term: "age", indices: [1, 5] });
  assert.deepEqual(chart.state.anchor, { term: "age", index: 2 });
});

test("a click on the curve between points snaps to the nearest point by x; off it a selection stays", async () => {
  // Points 3, 4 and 5 sit at (130, 190), (140, 180) and (150, 180).
  const chart = gestureHarness({ y: [1, 1, 1, 1.1, 1.2, 1.2, 1, 1, 1, 1] });

  // On the line from 3 to 4, nearer 4 by x.
  await chart.clickAt({ x: 137, y: 183 });
  assert.deepEqual(chart.mutations.at(-1), { term: "age", indices: [4] });
  assert.deepEqual(chart.state.anchor, { term: "age", index: 4 });

  // 8 px above the line from 4 to 5, nearer 5 by x.
  await chart.clickAt({ x: 147, y: 172 });
  assert.deepEqual(chart.mutations.at(-1), { term: "age", indices: [5] });

  // 16 px above that line, then empty plot: neither changes the selection.
  await chart.clickAt({ x: 145, y: 164 });
  await chart.clickAt({ x: 250, y: 20 });
  assert.equal(chart.mutations.length, 2);

  // With nothing selected, empty plot selects nothing again, which lets go of a picked rule.
  const empty = gestureHarness({ y: [1, 1, 1, 1.1, 1.2, 1.2, 1, 1, 1, 1] });
  await empty.clickAt({ x: 250, y: 20 });
  assert.deepEqual(empty.mutations, [{ term: "age", indices: [] }]);
  // So it does in the Move tool.
  const moving = gestureHarness({ mode: "move" });
  await moving.clickAt({ x: 250, y: 20 });
  assert.deepEqual(moving.mutations, [{ term: "age", indices: [] }]);
});

test("on a collapsed display the anchor is a source level and the span selects every source level in it", async () => {
  // Display point 1 is the group b + c; the anchor, source level c, lies in it.
  const chart = gestureHarness({
    x: [0, 1, 2, 3],
    y: [1, 1.2, 0.8, 1.1],
    levels: ["a", "b", "c", "d", "e"],
    anchor: { term: "age", index: 2 },
    displayToSourceIndices: [[0], [1, 2], [3], [4]],
  });

  await chart.click(3, { shiftKey: true });

  assert.deepEqual(chart.mutations, [{ term: "age", indices: [1, 2, 3, 4] }]);
});

test("a click on a collapsed display anchors the source level it shows, not the display point", async () => {
  // Display point 3 shows source level e, index 4: the group b + c sits before it.
  const chart = gestureHarness({
    x: [0, 1, 2, 3],
    y: [1, 1.2, 0.8, 1.1],
    levels: ["a", "b", "c", "d", "e"],
    displayToSourceIndices: [[0], [1, 2], [3], [4]],
  });

  await chart.click(3);
  assert.deepEqual(chart.mutations, [{ term: "age", indices: [4] }]);
  assert.deepEqual(chart.state.anchor, { term: "age", index: 4 });

  // A Ctrl/Cmd-click anchors the source level too.
  await chart.click(2, { ctrlKey: true });
  assert.deepEqual(chart.mutations.at(-1), { term: "age", indices: [3, 4] });
  assert.deepEqual(chart.state.anchor, { term: "age", index: 3 });
});

test("a handle drag on an ordered spline moves its drawn curve with the level dots", async () => {
  const harness = moveHarness({ mutationResult: { ok: true }, mode: "handles" });
  const term = harness.term;
  term.y = [1, 1, 1, 1];
  term.controls = {
    y: [1],
    log_effect: [0],
    count: 1,
    basis_index: [0],
    basis: [[0.5, 1, 0.5, 0]],
    build_basis: [[0.25, 0.5, 1, 0.5, 0]],
    build_log_effect: [0],
    grid_x: [0, 0.5, 1, 1.5, 2],
  };
  term.spline_view = {
    available: true,
    reason: null,
    x: [0, 0.5, 1, 1.5, 2],
    y: [1, 1, 1, 1, 1],
    original_y: [1, 1, 1, 1, 1],
    level_indices: [0, 1, 2],
    fits_levels: true,
  };

  await harness.drag(0);

  const { preview } = harness.previews.at(-1);
  const deltaLog = Math.log(preview.controls.y[0]);
  assert.notEqual(deltaLog, 0);
  const expected = [0.25, 0.5, 1, 0.5, 0].map((row) => Math.exp(row * deltaLog));
  preview.spline_view.y.forEach((value, index) => {
    assert.ok(Math.abs(value - expected[index]) <= 1e-12 * expected[index]);
  });
  assert.ok(Math.abs(preview.y[1] - Math.exp(deltaLog)) <= 1e-12 * Math.exp(deltaLog));
  assert.equal(preview.y[3], 1);
});

test("a dragged level of an ordered spline is joined, not drawn on the stale spline", async () => {
  const harness = moveHarness({ mutationResult: { ok: true } });
  harness.term.spline_view = {
    available: true, reason: null, x: [0, 1], y: [2, 2], original_y: [2, 2],
    level_indices: [0, 1], fits_levels: true,
  };

  await harness.drag(0);

  assert.equal(harness.previews[0].preview.spline_view.fits_levels, false);
  assert.equal(harness.term.spline_view.fits_levels, true);
});

test("additive drag keeps negative values", async () => {
  const display = { kind: "additive", link: "identity" };
  // The plot runs from -5 to 5 over 100 px, so a pointer at y = 80 reads -3.
  const point = moveHarness({ mutationResult: { ok: true }, display, yMin: -5, yMax: 5 });
  await point.drag(0, 80);
  assert.equal(point.previews.at(-1).preview.y[0], -3);
  assert.deepEqual(point.mutations.at(-1).payload.values, [-3]);

  const handle = moveHarness({ mutationResult: { ok: true }, mode: "handles", display, yMin: -5, yMax: 5 });
  handle.term.controls = { y: [2], log_effect: [2], count: 1, basis: [[1, 0.5, 0, 0]] };
  await handle.drag(0, 80);
  const { preview } = handle.previews.at(-1);
  assert.equal(preview.controls.y[0], -3);
  assert.equal(preview.controls.log_effect[0], -3);
  // The handle moved by -5 on the effect scale, so each level moves by its basis weight times -5.
  assert.deepEqual(preview.y, [2 - 5, 2 - 2.5, 4, 5]);
  assert.equal(handle.mutations.at(-1).payload.value, -3);
});

test("the gesture table: a press starts a gesture only from idle, and release or cancel ends any", () => {
  const presses = {
    press: "brushing", shift_press: "shift_pressing", middle_press: "panning",
    grab_point: "dragging_point", grab_control: "dragging_control",
    grab_level: "level_pressed", zoom_press: "boxing", grab_rule: "picking", click_press: "clicking",
    grab_end: "end_pressed",
  };
  const slops = { shift_pressing: "panning", level_pressed: "ordering", end_pressed: "dragging_end" };
  assert.deepEqual(
    [...GESTURE.states].sort(),
    ["idle", ...Object.values(presses), "ordering", "dragging_end"].sort(),
  );
  assert.deepEqual([...GESTURE.events].sort(), [...Object.keys(presses), "slop", "release", "cancel"].sort());
  for (const state of GESTURE.states) {
    for (const event of GESTURE.events) {
      const expected = state === "idle" ? presses[event] ?? null
        : event === "release" || event === "cancel" ? "idle"
          : event === "slop" ? slops[state] ?? null : null;
      assert.equal(GESTURE.next(state, event), expected, `${state} --${event}-->`);
    }
  }
});

test("a second pointer pressed during a gesture starts nothing, and only the first pointer ends it", async () => {
  const chart = moveHarness({ mutationResult: { ok: true } });
  await chart.send("pointerdown", 1, 0);
  await chart.send("pointerdown", 2, 2);
  chart.send("pointermove", 2, null, 90);
  await chart.send("pointerup", 2, null, 90);
  // A touch pointer is captured implicitly, so the refused one loses its own capture.
  chart.send("lostpointercapture", 2);
  chart.send("pointermove", 1, null, 60);
  await chart.send("pointerup", 1, null, 60);
  // Pointer 1 dragged point 0 to y = 60, which reads 4 on a plot from 0 to 10.
  assert.deepEqual(chart.mutations.map(({ payload }) => [payload.indices, payload.values]), [[[0], [4]]]);

  const brush = moveHarness({ mode: "select" });
  await brush.send("pointerdown", 1);
  await brush.send("pointerdown", 2);
  await brush.send("pointerup", 1);
  assert.deepEqual(brush.drawn.filter((node) => !node.removed), []);
});

test("a wheel that comes to rest during a pan leaves the pan drawing light until it ends", async (t) => {
  t.mock.timers.enable({ apis: ["setTimeout"] });
  const chart = gestureHarness({});
  const from = chart.pointAt(4);
  await chart.send("pointerdown", from, { shiftKey: true });
  chart.send("pointermove", { x: from.x + 30, y: from.y }, { shiftKey: true });
  chart.send("wheel", from, { ctrlKey: true, deltaY: -100 });
  t.mock.timers.tick(200);
  assert.equal(chart.svg._gesture, true);

  await chart.send("pointerup", { x: from.x + 30, y: from.y }, { shiftKey: true });
  assert.equal(chart.svg._gesture, false);
});

test("a drag of a rule's end writes nothing until it is dropped, then stages one change and picks the rule again; a click picks, and Escape, its own pointer's cancel or lost capture, or a change of feature or of the chart under it stage nothing", async () => {
  const declared = { rules: [{ kind: "decreasing", lo: null, hi: 6 }, { kind: "increasing", lo: 10, hi: null }], points: [] };
  const term = { x: [0, 20], levels: null, marks: { rules: [], found: [], declared } };
  const frame = { term, view: {}, sx: (x) => 100 + 10 * x, plot: { left: 100, right: 300, top: 0, bottom: 300 }, xMin: 0, xMax: 20, xStep: 2, pick: { list: "rules", index: 0, side: null } };
  const calls = [];
  const drawn = [];
  const staged = [];
  let selected = "age";
  const chart = gestureHarness({
    mode: "move", ruleFrame: frame, selectedTerm: () => selected,
    // Every action is a store write; the drag may make none before it is dropped.
    actions: new Proxy({}, { get: (_, name) => (...args) => calls.push([name, ...args]) }),
    say: (sentence) => calls.push(["say", sentence]),
    drawRuleDrag: (drawnFrame, moved) => drawn.push(moved ?? drawnFrame),
    stageRules: async (change) => staged.push(change),
  });
  let reads = 0;
  // The screen's transform, an identity here, read once at the press.
  chart.svg.getScreenCTM = () => (reads++, { inverse: () => ({}) });
  chart.svg.createSVGPoint = () => ({ matrixTransform() { return { x: this.x, y: this.y }; } });
  const end = { target: { closest: () => ({ dataset: { ruleIndex: "0", ruleEnd: "hi" } }) } };
  const at = (x) => ({ x: 100 + 10 * x, y: 300 });

  await chart.send("pointerdown", at(6), end);
  for (let i = 1; i <= 30; i++) chart.send("pointermove", { x: 160 + 2 * i, y: 300 });
  // A second pointer's cancel leaves the drag to its own.
  chart.send("pointercancel", at(12), { pointerId: 2 });
  chart.send("pointermove", at(9));
  await chart.send("pointerup", at(12));
  // It stops at 10, where the next rule of its group starts; the status line says why until it
  // moves off, and the rule is picked again once the change is staged.
  assert.deepEqual(calls, [["say", "That end cannot move past the rule beside it."], ["say", null], ["moveSubject", { type: "pick", term: "age", index: 0 }]]);
  assert.deepEqual([drawn.length, reads], [30, 1]);
  assert.deepEqual(staged, [{ ...declared, rules: [{ kind: "decreasing", lo: null, hi: 9 }, declared.rules[1]] }]);

  const later = { ...frame, xMax: 15 };
  const stops = [() => chart.send("pointercancel", at(8)), () => chart.send("lostpointercapture", at(8)), () => chart.cancelDrag(), () => { chart.svg._ruleFrame = later; }, () => { selected = "other"; }];
  for (const stop of stops) {
    await chart.send("pointerdown", at(6), end);
    chart.send("pointermove", at(12));
    stop();
    chart.send("pointermove", at(8.5));
    await chart.send("pointerup", at(8.5));
    // The marks are drawn back from the chart as it is now, and the status line as it was.
    assert.deepEqual([drawn.at(-1), calls.at(-1)], [chart.svg._ruleFrame, ["say", null]]);
  }
  assert.equal(staged.length, 1);
  assert.equal(chart.cancelDrag(), false);
  selected = "age";

  // A press that stays inside the click slop draws nothing and picks the end.
  const before = drawn.length;
  await chart.send("pointerdown", at(6), end);
  chart.send("pointermove", { x: 161, y: 300 });
  await chart.send("pointerup", { x: 161, y: 300 });
  assert.deepEqual([calls.at(-1), drawn.length], [["moveSubject", { type: "pick_end", term: "age", index: 0, list: "rules", side: "hi" }], before]);

  // Escape inside the slop stops the press too; a drop of another rule's end leaves rule 0 unpicked.
  const picks = () => calls.filter(([name]) => name === "moveSubject").length;
  const picked = picks();
  chart.svg._ruleFrame = frame;
  await chart.send("pointerdown", at(6), end);
  chart.send("pointermove", { x: 161, y: 300 });
  assert.equal(chart.cancelDrag(), true);
  chart.send("pointermove", at(9));
  await chart.send("pointerup", at(9));
  const other = { target: { closest: () => ({ dataset: { ruleIndex: "1", ruleEnd: "lo" } }) } };
  await chart.send("pointerdown", at(10), other);
  chart.send("pointermove", at(14));
  await chart.send("pointerup", at(14));
  assert.deepEqual([staged.length, staged.at(-1).rules[1].lo, picks()], [2, 14, picked]);

  // The drop stages on age, but the reply must leave a newly selected feature alone.
  await chart.send("pointerdown", at(6), end);
  chart.send("pointermove", at(8));
  const reply = chart.send("pointerup", at(8));
  selected = "other";
  await reply;
  assert.deepEqual([staged.length, picks()], [3, picked]);

  // The same switch between press and release of an end or bracket cannot pick by index.
  const bracket = { target: { closest: () => ({ dataset: { ruleIndex: "0" } }) } };
  for (const mark of [end, bracket]) {
    selected = "age";
    await chart.send("pointerdown", at(6), mark);
    selected = "other";
    await chart.send("pointerup", at(6));
    assert.equal(picks(), picked);
  }
});
