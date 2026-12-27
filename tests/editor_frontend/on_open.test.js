// @ts-nocheck

// The bodies asked on open (api/contracts.js `ON_OPEN_REPORTS`): Calibration by threshold's card
// and Edit against fit's By threshold facet, whose phase is their evidence's lifecycle
// (state/store.js `EVIDENCE`), asked only by the analyst's acts (state/actions.js `askOnOpen`).

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

import { CHECK_REPORTS, facetKey, graphKey, isOnOpenKey } from "../../src/superglm/editor/app/api/contracts.js";
import { createEditorActions } from "../../src/superglm/editor/app/state/actions.js";
import { guideView, openableView } from "../../src/superglm/editor/app/state/assess.js";
import { syncCompareView, withCompareView } from "../../src/superglm/editor/app/state/compare_view.js";
import { GRAPH_CHOICE_KEY, saveGraphChoice, withGraphChoice, withPicker } from "../../src/superglm/editor/app/state/graph_choice.js";
import * as selectors from "../../src/superglm/editor/app/state/selectors.js";
import { commitRemote, createEditorStore, createInitialEditorState, patchView } from "../../src/superglm/editor/app/state/store.js";
import { createEvidenceTimingTracker } from "../../src/superglm/editor/app/state/timing.js";
import { onOpenStatus, renderCheckView, sceneKindOf } from "../../src/superglm/editor/app/views/assess_check.js";
import { followGraphChoice } from "../../src/superglm/editor/app/views/window_sync.js";
import { fakeFrame } from "./check_frame.js";
import { compareBody } from "./mean_payloads.js";
import { calibrationBody, thresholdCompareBody, thresholdPayload } from "./threshold_payloads.js";

const KIND = "check_threshold_calibration";
const CARD = graphKey(KIND, []);
const YEAR = graphKey("check_compare", ["year"]);
const REGION = graphKey("check_compare", ["region"]);
const facetOf = (parent) => facetKey("check_compare_threshold", parent);
const settled = () => new Promise((done) => setImmediate(done));

const CALIBRATION = thresholdPayload(KIND, calibrationBody());
const PARENT = thresholdPayload("check_compare", { ...compareBody("edited"), threshold_mode: { available: true, reason: null } });
const FACET = thresholdPayload("check_compare_threshold", thresholdCompareBody("amounts", { split: true }));
const NO_EDIT = "There is nothing to compare: the current model is the original.";

/** A snapshot at `revision` with `model` in force, offering every check and both threshold views. */
const snapshot = (revision, model = "edit") => ({
  model_revision: revision, in_force: model, terms: {}, selection: {},
  checks: [...CHECK_REPORTS, KIND, "check_compare"], in_force_is_original: model === "fit",
});

/**
 * A window with Calibration by threshold and Edit against fit by `split` added, on `view`. Its
 * /report requests wait in `sent` until answered or refused, and its timers until `flush`.
 */
function makePage({ view = "assess", split = "year" } = {}) {
  let state = createInitialEditorState(snapshot(0));
  state = withGraphChoice(state, { type: "add", kind: KIND, inputs: [] });
  state = withGraphChoice(state, { type: "add", kind: "check_compare", inputs: [split] });
  const store = createEditorStore(patchView(state, { activeView: view }));
  const sent = [];
  const timers = new Set();
  const actions = createEditorActions({
    store,
    client: {
      postJSON: (_path, body) => new Promise((finish, refuse) => sent.push({ body, finish, refuse })),
      getState: async () => snapshot(0),
    },
    setTimer: (fn) => { timers.add(fn); return fn; },
    clearTimer: (fn) => timers.delete(fn),
  });
  return {
    store, actions, sent,
    /** Answer `call` with `payload`, as about the model it asked about. */
    async answer(call, payload = {}, wire = {}) {
      const { report, request_sequence, model_revision, in_force } = call.body;
      call.finish({ report, request_sequence, model_revision, in_force, ...payload, ...wire });
      await settled();
    },
    flush() {
      const due = [...timers];
      timers.clear();
      due.forEach((fn) => fn());
    },
    at: (key) => selectors.evidenceAt(store.getState(), key),
    /** The requests sent for `report`, by the model each asked about and its inputs. */
    asked: (report) => sent.filter(({ body }) => body.report === report)
      .map(({ body }) => [body.model_revision, body.in_force, body.inputs]),
    commit: (next) => store.update((current) => commitRemote(current, next)),
  };
}

test("a body asked on open walks its lifecycle: queued for the model in force, read, and asked again only by the analyst", async () => {
  const page = makePage({ view: CARD });
  const walked = [];
  page.store.subscribe((state) => selectors.evidenceAt(state, CARD).status, (status) => walked.push(status));
  const read = async (payload = CALIBRATION) => page.answer(page.sent.at(-1), payload);

  // Opened: queued for the model in force, sent at once, and failed with nothing to keep.
  const opened = page.actions.askOnOpen(CARD);
  await settled();
  page.sent.at(-1).refuse(new Error("The threshold lane stopped."));
  assert.equal(await opened, false);
  // Retry asks it as Update does, and its answer makes it current; asked again, it sends nothing.
  const retried = page.actions.retryEvidence(CARD);
  await settled();
  await read();
  assert.equal(await retried, true);
  assert.equal(await page.actions.askOnOpen(CARD), true);
  // An edit lapses it, and no ask of the page's own reads it again.
  page.commit(snapshot(1, "b"));
  page.actions.askVisibleReports({ onlyStale: true });
  page.flush();
  await settled();
  // Update while it computes is joined; an edit before its answer lapses it, and Python's reply
  // that the request was overtaken ends it.
  const updated = page.actions.askOnOpen(CARD);
  const again = page.actions.askOnOpen(CARD);
  await settled();
  page.commit(snapshot(2, "c"));
  await page.answer(page.sent.at(-1), {}, { status: "superseded" });
  assert.deepEqual([await updated, await again], [false, false]);
  // Queued behind a regular report, an edit lapses it before it is sent.
  page.actions.scheduleReports(["check_qq"], { immediate: true });
  void page.actions.askOnOpen(CARD);
  page.commit(snapshot(3, "d"));
  await page.answer(page.sent.find(({ body }) => body.report === "check_qq"));
  // Update reads the model now in force.
  const last = page.actions.askOnOpen(CARD);
  await settled();
  await read();
  assert.equal(await last, true);

  assert.deepEqual(walked, [
    "queued", "updating", "error",
    "queued", "updating", "current",
    "stale",
    "queued", "updating", "stale",
    "queued", "stale",
    "queued", "updating", "current",
  ]);
  assert.deepEqual(page.asked(KIND), [[0, "edit", []], [0, "edit", []], [1, "b", []], [3, "d", []]]);
});

test("an open queued behind a regular report reads only the model it was asked about: an edit first leaves it for Update", async () => {
  const page = makePage({ view: CARD });
  page.actions.scheduleReports(["check_qq"], { immediate: true });
  const opened = page.actions.askOnOpen(CARD);
  const queued = page.at(CARD);
  assert.deepEqual([queued.status, queued.revision, queued.inForce], ["queued", 0, "edit"]);
  page.commit(snapshot(1, "other-window-edit"));
  assert.equal(page.at(CARD).status, "stale");
  page.actions.askVisibleReports({ onlyStale: true });
  await page.answer(page.sent[0]);
  page.flush();
  await settled();
  assert.deepEqual(page.asked(KIND), [], "nothing reads the later model without Update");
  assert.equal(await opened, false);
  // Update asks the model now in force, once.
  const updated = page.actions.askOnOpen(CARD);
  await settled();
  assert.deepEqual(page.asked(KIND), [[1, "other-window-edit", []]]);
  await page.answer(page.sent.at(-1), CALIBRATION);
  assert.equal(await updated, true);
});

test("another window's retarget of the split asks the By threshold view shown here, and a load that moves no view asks nothing", async () => {
  const items = new Map();
  const storage = { getItem: (key) => items.get(key) ?? null, setItem: (key, value) => items.set(key, value) };
  const first = makePage({ view: YEAR });
  first.store.subscribe((state) => state.view.graphChoice, (choice) => saveGraphChoice(choice, storage));
  const second = makePage({ view: YEAR });
  const loading = makePage({ view: "editor" });
  // The second window's graph has answered, as it has before its Mode offers By threshold.
  second.actions.askVisibleReports();
  await second.answer(second.sent[0], PARENT);
  for (const page of [second, loading]) page.store.update((state) => withCompareView(state, { type: "threshold" }));
  void second.actions.askOnOpen(facetOf(YEAR));
  await settled();
  await second.answer(second.sent.at(-1), FACET);
  // Another window's change arrives through the storage event, as main.js wires it.
  const windows = [second, loading].map((page) => {
    const target = new EventTarget();
    followGraphChoice(target, (value) => page.actions.takeGraphChoice(value), storage);
    return target;
  });
  const share = (move) => {
    first.store.update((state) => withGraphChoice(state, move));
    for (const target of windows) target.dispatchEvent(Object.assign(new Event("storage"), { key: GRAPH_CHOICE_KEY }));
  };
  share({ type: "add", kind: "check_exceedance", inputs: ["25000"] });
  assert.ok(items.has(GRAPH_CHOICE_KEY));
  assert.equal(second.sent.length, 2, "a load that moves no view asks nothing");

  share({ type: "retarget", key: YEAR, inputs: ["region"] });
  const state = second.store.getState();
  assert.equal(state.view.activeView, REGION);
  assert.equal(selectors.drawnKey(state, REGION), facetOf(REGION));
  assert.equal(second.at(facetOf(REGION)).status, "queued");
  // The graph's own answer goes first, as after a retarget made here.
  await second.answer(second.sent.findLast(({ body }) => body.report === "check_compare"), PARENT);
  assert.deepEqual(second.asked("check_compare_threshold"), [[0, "edit", ["year"]], [0, "edit", ["region"]]]);
  // A window not on that graph, as one is while it loads, follows the choice and asks nothing.
  assert.equal(loading.store.getState().view.activeView, "editor");
  assert.deepEqual(loading.sent, []);
});

test("a refusal from Edit against fit, as after Undo of the only edit, takes By threshold or Quantile to the mean, which says why", async () => {
  for (const mode of ["threshold", "quantile"]) {
    const page = makePage({ view: YEAR });
    // The view's mode follows its answer on screen, as main.js wires it.
    page.store.subscribe(selectors.selectShownCompare, (payload) => page.store.update((state) => syncCompareView(state, payload)));
    page.actions.askVisibleReports();
    await page.answer(page.sent[0], PARENT);
    page.store.update((state) => withCompareView(state, { type: mode }));
    if (mode === "threshold") {
      void page.actions.askOnOpen(facetOf(YEAR));
      await settled();
      await page.answer(page.sent.at(-1), FACET);
    }
    page.commit(snapshot(1, "fit"));
    // Until the graph answers again, the mode stays.
    assert.equal(page.store.getState().view.compareView.state, mode);
    page.actions.askVisibleReports({ onlyStale: true });
    await page.answer(page.sent.at(-1), {
      ...PARENT, compares_edit: false,
      models: { edited: { available: false, reason: NO_EDIT, flagged: false, outside: 0, cells: 0 }, original: null },
    });
    const state = page.store.getState();
    assert.equal(state.view.compareView.state, "mean", mode);
    assert.equal(selectors.drawnKey(state, YEAR), YEAR, mode);
    const dom = fakeFrame();
    renderCheckView(dom.nodes, YEAR, page.at(YEAR).payload, {
      compare: false, highlight: false, width: 820, height: 520, mode: state.view.compareView,
    });
    assert.ok(dom.nodes.frame.innerHTML.includes(NO_EDIT), mode);
  }
});

test("an edit that interrupts a first read says so, invents no earlier body and records no read time", async () => {
  const page = makePage({ view: CARD });
  let time = 0;
  const timing = createEvidenceTimingTracker({ now: () => time });
  // Each body asked on open is timed by its kind, as main.js wires it.
  page.store.subscribe((state) => state.request.graphEvidence, (next, previous) => {
    for (const [key, evidence] of Object.entries(next)) {
      if (isOnOpenKey(key)) timing.observe(sceneKindOf(key), evidence, previous[key] ?? { status: "idle", sequence: 0 });
    }
  });
  const opened = page.actions.askOnOpen(CARD);
  await settled();
  time = 2_500;
  page.commit(snapshot(1, "other-window-edit"));
  const interrupted = page.at(CARD);
  assert.deepEqual([interrupted.status, interrupted.payload], ["stale", null]);
  assert.deepEqual(onOpenStatus(KIND, interrupted, timing.durations()[KIND]), {
    text: "Interrupted before it finished.", busy: false, update: true, retry: false,
  });
  await page.answer(page.sent[0], {}, { status: "superseded" });
  assert.equal(await opened, false);
  assert.equal(timing.durations()[KIND], undefined, "no read finished");
  // Update reads it with no time from before, and its own read is timed.
  void page.actions.askOnOpen(CARD);
  await settled();
  assert.doesNotMatch(onOpenStatus(KIND, page.at(CARD), timing.durations()[KIND]).text, /Last time/);
  time = 9_500;
  await page.answer(page.sent[1], CALIBRATION);
  assert.equal(timing.durations()[KIND], 7_000);
  // A body read, then lapsed, is from before the edit.
  page.commit(snapshot(2, "later"));
  assert.equal(onOpenStatus(KIND, page.at(CARD), 7_000).text, "From before your last edit.");
});

const MAIN = readFileSync(new URL("../../src/superglm/editor/app/main.js", import.meta.url), "utf8");

/** main.js's own source from `from` up to `to`. */
function mainSource(from, to) {
  const start = MAIN.indexOf(from);
  const end = MAIN.indexOf(to, start);
  assert.ok(start >= 0 && end > start, `main.js holds ${from}`);
  return MAIN.slice(start, end);
}

test("opening a reading guide from Help sends nothing, and opening the view itself asks it", async () => {
  const page = makePage();
  // main.js's own view functions and Help's guide link, run over this page.
  const views = Function(
    "store", "actions", "openableView", "assessWindow", "withPicker", "scheduleVisibleEvidenceCatchUp", "refreshVisibleReports",
    `${mainSource("function moveView(", "function renderAppView(")}\nreturn { moveView, showView };`,
  )(page.store, page.actions, openableView, false, withPicker, () => {}, () => page.actions.askVisibleReports());
  const opened = [];
  const openGuide = Function(
    "store", "guideView", "selectShownGraphs", "moveView", "graphAddable", "selectOfferedGraphs", "withPicker",
    "focusGraphPicker", "graphPicker", "guideModel", "readingGuide",
    `${mainSource("async function openGuide(", "const inspector = bindInspector(")}\nreturn openGuide;`,
  )(page.store, guideView, selectors.selectShownGraphs, views.moveView, () => true, selectors.selectOfferedGraphs, withPicker,
    () => {}, null, () => ({ kind: sceneKindOf(page.store.getState().view.activeView) }), { open: (kind) => opened.push(kind) });

  await openGuide(KIND);
  await settled();
  assert.equal(page.store.getState().view.activeView, CARD);
  assert.deepEqual(opened, [KIND]);
  assert.deepEqual(page.sent, [], "the guide's sketches need no body");
  await views.showView(CARD);
  await settled();
  assert.deepEqual(page.asked(KIND), [[0, "edit", []]]);
});
