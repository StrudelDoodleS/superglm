import assert from "node:assert/strict";
import test from "node:test";

import {
  CHECK_REPORTS,
  EVIDENCE_PANELS,
  REPORT_NAMES,
  REPORT_VIEWS,
  createEmptyEvidenceState
} from "../../src/superglm/editor/app/api/contracts.js";
import * as selectors from "../../src/superglm/editor/app/state/selectors.js";
import * as storeModule from "../../src/superglm/editor/app/state/store.js";
import { spliceSnapshot } from "./splice_payloads.js";

/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').EditorState} EditorState */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').EvidencePanel} EvidencePanel */

const {
  EVIDENCE,
  beginEvidence,
  commitLocalView,
  commitRemote,
  commitStructuralTransition,
  completeEvidence,
  createEditorStore,
  createInitialEditorState,
  failEvidence,
  lapseReports,
  moveEvidence,
  normalizeSelectionIndices,
  patchView,
  selectionIndicesEqual,
  setPreviewTerm
} = storeModule;
const {
  selectActiveTermName,
  selectCurrentSelection,
  selectCurrentTerm,
  selectEvidence,
  selectGroupDisplayMode,
  selectEvidenceNeedsRefresh,
  selectVisibleEvidencePanels,
  selectModelRevision,
  selectMutation,
  selectOfferedChecks,
  selectPendingSteps,
  selectRenderableTerm,
  selectReportNeedsAsk,
  selectSummaryLevelDisplay,
  selectSnapshot,
  selectStructuralOff,
  selectWaitingTerms
} = selectors;

/** @returns {import('../../src/superglm/editor/app/api/contracts.js').EditorSnapshot} */
function snapshot(revision = 0) {
  return {
    model_revision: revision,
    selected_term: "age",
    terms: {
      age: {
        kind: "spline", term_type: "spline", x: [1], y: [1], original_y: [1],
        previous_y: null, levels: null, n_points: 1, controls: null,
        group_display: null, impact: {}, shape: { available: true, reason: null, ranges: [], support: null, specials: [] }
      }
    },
    selection: { age: [0] },
    undo_redo: { undo: null, redo: null },
    timeline: [{ kind: "marker" }],
    in_force_is_original: true
  };
}

function transitionEnvelope() {
  return {
    state: snapshot(7),
    summary: { available: true, source: "in_force" },
    timing: {
      operation: "collapse_levels",
      fit_ms: 6,
      summary_ms: 2,
      state_ms: 1,
      server_total_ms: 12
    }
  };
}

test("initial remote state has no summary and ordinary commits preserve the confirmed summary", () => {
  const initial = createInitialEditorState(snapshot(1));
  assert.deepEqual(initial.remote, {
    snapshot: initial.remote.snapshot,
    summary: null,
    chartEpoch: 0
  });

  const envelope = transitionEnvelope();
  const structural = commitStructuralTransition(initial, envelope);
  const store = createEditorStore(structural);
  let summaryNotifications = 0;
  store.subscribe((state) => state.remote.summary, () => { summaryNotifications += 1; });
  store.update((state) => commitRemote(state, snapshot(8)));
  const ordinary = store.getState();

  assert.strictEqual(ordinary.remote.summary, envelope.summary);
  assert.equal(structural.remote.chartEpoch, 1);
  assert.equal(ordinary.remote.chartEpoch, 2);
  assert.equal(summaryNotifications, 0);
});

test("summary level display defaults expanded and patches view state only", () => {
  const initial = createInitialEditorState(snapshot(4));

  assert.equal(initial.view.summaryLevelDisplay, "expanded");
  assert.equal(selectSummaryLevelDisplay(initial), "expanded");

  const grouped = patchView(initial, { summaryLevelDisplay: "grouped" });

  assert.equal(selectSummaryLevelDisplay(grouped), "grouped");
  assert.strictEqual(grouped.remote, initial.remote);
  assert.strictEqual(grouped.request, initial.request);
  assert.equal(grouped.remote.snapshot?.model_revision, 4);
  assert.deepEqual(grouped.remote.snapshot?.timeline, initial.remote.snapshot?.timeline);
});

test("structural transition commits snapshot and summary atomically without ending the mutation", () => {
  const envelope = transitionEnvelope();
  let initial = patchView(createInitialEditorState(snapshot(1)), { feature: { kind: "term", name: "removed" } });
  initial = {
    ...initial,
    request: {
      ...initial.request,
      mutation: { status: "running", operation: "collapse", error: null }
    }
  };
  const store = createEditorStore(initial);
  /** @type {EditorState['remote'][]} */
  const commits = [];
  /** @type {Array<EditorState['remote']['snapshot']>} */
  const snapshots = [];
  /** @type {Array<EditorState['remote']['summary']>} */
  const summaries = [];
  store.subscribe((state) => state.remote, (remote) => commits.push(remote));
  store.subscribe((state) => state.remote.snapshot, (snapshot) => snapshots.push(snapshot));
  store.subscribe((state) => state.remote.summary, (summary) => summaries.push(summary));

  store.update((state) => commitStructuralTransition(state, envelope));

  const committed = store.getState();
  assert.equal(commits.length, 1);
  assert.equal(snapshots.length, 1);
  assert.equal(summaries.length, 1);
  assert.deepEqual(commits[0], {
    snapshot: envelope.state,
    summary: envelope.summary,
    chartEpoch: 1
  });
  assert.strictEqual(snapshots[0], envelope.state);
  assert.strictEqual(summaries[0], envelope.summary);
  assert.strictEqual(committed.remote.snapshot, envelope.state);
  assert.strictEqual(committed.remote.summary, envelope.summary);
  assert.equal(committed.remote.chartEpoch, 1);
  assert.equal(committed.view.feature.name, "age");
  assert.equal(committed.request.mutation.status, "running");
  assert.equal(committed.request.mutation.operation, "collapse");
});

test("structural summary becomes the confirmed payload retained by a later failed refresh", () => {
  const oldSummary = { available: true, label: "Before structural refit" };
  const oldRetry = { path: "/summary", payload: { source: "in_force" } };
  let state = createInitialEditorState(snapshot(0));
  state = beginEvidence(state, "summary", 0, 1, oldRetry);
  state = completeEvidence(state, "summary", 0, 1, oldSummary);

  const envelope = transitionEnvelope();
  state = commitStructuralTransition(state, envelope);

  assert.deepEqual(state.request.evidence.summary, {
    status: "current",
    revision: 7,
    inForce: null,
    sequence: 1,
    payload: envelope.summary,
    error: null,
    retry: null
  });

  state = commitRemote(state, snapshot(8));
  state = beginEvidence(
    state,
    "summary",
    8,
    2,
    { path: "/summary", payload: { source: "in_force" } }
  );
  assert.strictEqual(state.request.evidence.summary.payload, envelope.summary);

  state = failEvidence(state, "summary", 8, 2, "offline");
  assert.equal(state.request.evidence.summary.status, "stale");
  assert.strictEqual(state.request.evidence.summary.payload, envelope.summary);
  assert.equal(state.request.evidence.summary.error, "offline");
});

test("store keeps confirmed remote data separate from a chart preview", () => {
  const initial = createInitialEditorState(snapshot());
  const preview = { ...snapshot().terms.age, y: [1.4] };
  const next = setPreviewTerm(initial, "age", preview, [4, 2]);
  assert.deepEqual(next.remote.snapshot?.terms.age.y, [1]);
  assert.deepEqual(selectRenderableTerm(next)?.y, [1.4]);
  assert.deepEqual(next.view.preview, {
    term: "age",
    payload: preview,
    selection: [4, 2]
  });
});

test("selection indices normalize and compare in order", () => {
  assert.deepEqual(normalizeSelectionIndices([4, 2, 2]), [2, 4]);
  assert.equal(selectionIndicesEqual([2, 4], [2, 4]), true);
  assert.equal(selectionIndicesEqual([2, 4], [4, 2]), false);
});

/** A snapshot of two terms; `age` carries its weights and impact. */
function viewSnapshot(weights = [1, 3, 6], total = 10) {
  const value = snapshot(3);
  value.terms.age = {
    ...value.terms.age,
    n_points: 3,
    weights,
    impact: { total_weight: total, selected_weight_share: 0.1 }
  };
  value.terms.region = { ...value.terms.age, y: [2] };
  value.selection.age = [0];
  value.selection.region = [2];
  return value;
}

test("a local view shows the term and its selection and leaves the chart epoch and other terms", () => {
  const confirmed = viewSnapshot();
  const state = createInitialEditorState(confirmed);

  const shown = commitLocalView(state, "region", [2, 1, 1]);

  assert.equal(selectActiveTermName(shown), "region");
  assert.equal(shown.remote.snapshot?.selected_term, "region");
  assert.deepEqual(selectCurrentSelection(shown), [1, 2]);
  assert.equal(shown.remote.chartEpoch, state.remote.chartEpoch);
  assert.strictEqual(shown.remote.snapshot?.terms.age, confirmed.terms.age);
  assert.deepEqual(confirmed.selection.region, [2]);
});

test("a local view of what is already shown, or of an unknown term, changes nothing", () => {
  const state = createInitialEditorState(viewSnapshot());

  assert.strictEqual(commitLocalView(state, "age", [0, 0]), state);
  assert.strictEqual(commitLocalView(state, "nope", [1]), state);
});

test("a local view keeps the selected share as Python computes it", () => {
  /** @param {number[]} weights @param {number} total @param {number[]} indices */
  const share = (weights, total, indices) => commitLocalView(
    createInitialEditorState(viewSnapshot(weights, total)), "age", indices
  ).remote.snapshot?.terms.age.impact?.selected_weight_share;

  assert.equal(share([1, 3, 6], 10, [1, 2]), 0.9);
  assert.equal(share([1, 3, 6], 10, []), 0);
  // Unusable weights count one per point, as in _positive_weights.
  assert.equal(share([0, 0, 0], 3, [1, 2]), 2 / 3);
  assert.equal(share([1, 3], 3, [2]), 1 / 3);
  assert.equal(share([1, 3, 6], 0, [1]), 0);
});

test("older generated snapshots cannot rewind a remote commit", () => {
  for (const commit of [commitRemote]) {
    const current = {
      ...snapshot(3), state_generation: 12, chart_generation: 6
    };
    const stale = {
      ...snapshot(3), state_generation: 11, chart_generation: 5
    };
    stale.terms.age = { ...stale.terms.age, y: [0.5] };
    let state = createInitialEditorState(current);
    state = setPreviewTerm(state, "age", { ...current.terms.age, y: [1.5] });
    const remote = state.remote;

    const committed = commit(state, stale);

    assert.strictEqual(committed.remote, remote);
    assert.strictEqual(committed.remote.snapshot, current);
    assert.equal(committed.remote.chartEpoch, 0);
    assert.equal(committed.view.preview, null);
  }
});

test("an older structural envelope cannot bypass generated snapshot ordering", () => {
  const current = {
    ...snapshot(8), state_generation: 20, chart_generation: 10
  };
  const staleEnvelope = transitionEnvelope();
  staleEnvelope.state = {
    ...staleEnvelope.state, state_generation: 19, chart_generation: 9
  };
  const summary = { available: true, source: "current" };
  let state = createInitialEditorState(current);
  state = {
    ...state,
    remote: { ...state.remote, summary },
    view: {
      ...state.view,
      preview: { term: "age", payload: current.terms.age, selection: [1] }
    }
  };
  const remote = state.remote;

  const committed = commitStructuralTransition(state, staleEnvelope);

  assert.strictEqual(committed.remote, remote);
  assert.strictEqual(committed.remote.snapshot, current);
  assert.strictEqual(committed.remote.summary, summary);
  assert.equal(committed.view.preview, null);
});

test("remote commit clears preview and preserves valid view state", () => {
  let state = createInitialEditorState(snapshot());
  state = patchView(state, { mode: "move", showCi: true });
  state = setPreviewTerm(state, "age", { ...snapshot().terms.age, y: [1.4] });
  state = commitRemote(state, snapshot(1));
  assert.equal(state.view.mode, "move");
  assert.equal(state.view.showCi, true);
  assert.equal(state.view.preview, null);
  assert.equal(selectActiveTermName(state), "age");
  assert.deepEqual(selectCurrentSelection(state), [0]);
});

/**
 * A snapshot whose chart shows a categorical "brand" with its levels in order.
 * @param {string[]} levels @param {number} [revision]
 */
function brandSnapshot(levels, revision = 0) {
  const base = snapshot(revision);
  const ones = levels.map(() => 1);
  base.terms.brand = {
    ...base.terms.age, kind: "categorical", term_type: "categorical",
    x: levels.map((_, index) => index), y: ones, original_y: ones,
    levels: levels.slice(), n_points: levels.length
  };
  base.selected_term = "brand";
  base.selection.brand = [];
  return base;
}

test("a level reorder moves the selection anchor with its level", () => {
  let state = createInitialEditorState(brandSnapshot(["a", "b", "c", "d"]));
  state = patchView(state, { selectionAnchor: { term: "brand", index: 1 } });

  // A drag, its Undo or Redo, or Reset order renumbers the levels: b goes to 3.
  state = commitRemote(state, brandSnapshot(["a", "c", "d", "b"], 1));
  assert.deepEqual(state.view.selectionAnchor, { term: "brand", index: 3 });

  // The same order keeps the anchor object.
  const anchor = state.view.selectionAnchor;
  state = commitRemote(state, brandSnapshot(["a", "c", "d", "b"], 2));
  assert.strictEqual(state.view.selectionAnchor, anchor);

  // An anchor on a term without levels is left alone.
  const spline = commitRemote(
    patchView(state, { selectionAnchor: { term: "age", index: 0 } }),
    brandSnapshot(["d", "c", "b", "a"], 3)
  );
  assert.deepEqual(spline.view.selectionAnchor, { term: "age", index: 0 });

  // A level that is gone takes the anchor with it.
  state = commitRemote(state, brandSnapshot(["a", "c", "d"], 4));
  assert.equal(state.view.selectionAnchor, null);
});

// The evidence panel's lifecycle

/** @typedef {import('../../src/superglm/editor/app/state/store.js').EvidenceEvent} EvidenceEvent */

const ASKED = { path: "/metrics", payload: {} };
/** The table's events, each as the request (sequence 1, revision 3, fit-a) it ends. */
const EVIDENCE_EVENTS = /** @type {Record<string, EvidenceEvent>} */ ({
  queue: { type: "queue", revision: 3, inForce: "fit-a" },
  ask: { type: "ask", revision: 3, inForce: "fit-a", sequence: 2, retry: ASKED },
  answer: { type: "answer", revision: 3, inForce: "fit-a", sequence: 1, payload: { value: "new" } },
  fail: { type: "fail", revision: 3, sequence: 1, error: "offline" },
  fail_kept: { type: "fail", revision: 3, sequence: 1, error: "offline" },
  defer: { type: "defer", revision: 3, sequence: 1 },
  lapse: { type: "lapse", revision: 4 },
  install: { type: "install", revision: 3, inForce: "fit-a", payload: { value: "installed" } }
});

/**
 * A panel in `status` that waits for request 1, at revision 3 about fit-a; `fail_kept` is a
 * failure over a payload it shows, `fail` one over none.
 * @param {import('../../src/superglm/editor/app/api/contracts.js').EvidenceStatus} status
 * @param {string} event
 */
function panelIn(status, event) {
  return {
    ...createEmptyEvidenceState(),
    status,
    revision: status === "idle" ? null : 3,
    inForce: status === "idle" ? null : "fit-a",
    sequence: status === "idle" ? 0 : 1,
    payload: event === "fail" || status === "idle" ? null : { value: "old" }
  };
}

test("the evidence table names every state and event, and every move lands where it says", () => {
  const held = { ...snapshot(3), in_force: "fit-a" };
  assert.deepEqual([...EVIDENCE.states].sort(), ["current", "error", "idle", "queued", "stale", "updating"]);
  assert.deepEqual([...EVIDENCE.events].sort(), Object.keys(EVIDENCE_EVENTS).sort());
  // A body asked on open is queued from no answer, a lapsed one or a failed one, and leaves the
  // queue only by its request or a lapse: queued, it takes no answer an older request brings.
  assert.deepEqual(EVIDENCE.states.filter((status) => EVIDENCE.next(status, "queue") !== null), ["idle", "stale", "error"]);
  assert.deepEqual(EVIDENCE.moves.queued, { ask: "updating", lapse: "stale" });
  assert.equal(EVIDENCE.initial, "idle");
  for (const status of EVIDENCE.states) {
    for (const type of EVIDENCE.events) {
      const before = panelIn(status, type);
      const after = moveEvidence(before, EVIDENCE_EVENTS[type], held);
      const target = EVIDENCE.next(status, type);
      if (target === null) {
        assert.strictEqual(after, before, `${status} takes no ${type}`);
      } else {
        assert.equal(after.status, target, `${status} --${type}--> ${target}`);
      }
    }
  }
});

test("an evidence answer or failure about another request, model or revision moves nothing", () => {
  const updating = panelIn("updating", "answer");
  const later = { ...snapshot(5), in_force: "fit-b" };
  const undone = { ...snapshot(5), in_force: "fit-a" };
  /** @type {EvidenceEvent} */
  const answer = { type: "answer", revision: 3, inForce: "fit-a", sequence: 1, payload: {} };
  /** @type {EvidenceEvent} */
  const failure = { type: "fail", revision: 3, sequence: 1, error: "superseded" };

  assert.strictEqual(moveEvidence(updating, { ...answer, sequence: 0 }, undone), updating);
  assert.strictEqual(moveEvidence(updating, answer, later), updating);
  assert.equal(moveEvidence(updating, answer, undone).status, "current");
  assert.equal(moveEvidence(updating, answer, undone).revision, 5);
  // A failure lands only at the revision it was asked at, even with its model back in force.
  assert.strictEqual(moveEvidence(updating, failure, undone), updating);
  assert.strictEqual(moveEvidence(updating, { ...failure, sequence: 0 }, snapshot(3)), updating);
  // So does a request the check lane gave away.
  assert.strictEqual(moveEvidence(updating, { type: "defer", revision: 3, sequence: 0 }, snapshot(3)), updating);
  assert.strictEqual(moveEvidence(updating, { type: "defer", revision: 3, sequence: 1 }, later), updating);
  assert.equal(moveEvidence(updating, failure, snapshot(3)).status, "stale");
  // A panel already at the new revision does not lapse.
  assert.strictEqual(moveEvidence(updating, { type: "lapse", revision: 3 }, snapshot(3)), updating);
});

test("a new model revision marks every prior evidence panel stale", () => {
  let state = createInitialEditorState(snapshot(2));
  const panels = EVIDENCE_PANELS;
  for (const [sequence, panel] of panels.entries()) {
    state = beginEvidence(state, panel, 2, sequence + 1, {
      path: `/${panel}`,
      payload: {}
    });
    state = completeEvidence(state, panel, 2, sequence + 1, { panel });
  }

  const committed = commitRemote(state, snapshot(3));

  for (const panel of panels) {
    assert.equal(committed.request.evidence[panel].status, "stale");
    assert.equal(committed.request.evidence[panel].revision, 2);
    assert.deepEqual(committed.request.evidence[panel].payload, { panel });
  }
});

test("a change to the waiting list at one revision marks only the reports stale", () => {
  // Undo or Redo of a waiting change keeps the revision; the Cross-validation
  // report shows the waiting list (its chip, Run CV's reason), so it goes stale.
  let state = createInitialEditorState(snapshot(2));
  const panels = EVIDENCE_PANELS;
  for (const [sequence, panel] of panels.entries()) {
    state = beginEvidence(state, panel, 2, sequence + 1, { path: `/${panel}`, payload: {} });
    state = completeEvidence(state, panel, 2, sequence + 1, { panel });
  }
  const waiting = snapshot(2);
  waiting.pending = [
    { id: "abc1234", operation: "collapse", term: "age", label: "Collapse", params: {}, note: null, time: 0 }
  ];

  const committed = commitRemote(state, waiting);

  for (const name of REPORT_VIEWS) {
    assert.equal(committed.request.evidence[name].status, "stale");
    assert.equal(selectEvidenceNeedsRefresh(committed, name), true);
  }
  // A check reads only the model in force, which a waiting change leaves as it was.
  for (const panel of /** @type {EvidencePanel[]} */ (["metrics", "summary", ...CHECK_REPORTS])) {
    assert.equal(committed.request.evidence[panel].status, "current");
  }
  // The same waiting list again leaves the report as it is.
  const again = commitRemote(
    { ...committed, request: { ...committed.request, evidence: state.request.evidence } },
    { ...waiting }
  );
  assert.deepEqual(REPORT_NAMES.map((name) => again.request.evidence[name].status),
    REPORT_NAMES.map(() => "current"));
});

const RETRY = { path: "/report", payload: {} };

/**
 * @param {EditorState} state
 * @param {import('../../src/superglm/editor/app/api/contracts.js').ReportName} name
 * @param {number} revision @param {number} sequence
 */
function answered(state, name, revision, sequence) {
  const asked = beginEvidence(state, name, revision, sequence, RETRY);
  return completeEvidence(asked, name, revision, sequence, { report: name });
}

test("each report keeps its own evidence, and a new revision lapses each", () => {
  let state = createInitialEditorState(snapshot(0));
  assert.deepEqual(Object.keys(state.request.evidence), [...EVIDENCE_PANELS]);
  state = answered(answered(state, "cv", 0, 1), "validation", 0, 2);
  assert.equal(/** @type {{report:string}} */ (state.request.evidence.cv.payload).report, "cv");
  assert.equal(
    /** @type {{report:string}} */ (state.request.evidence.validation.payload).report,
    "validation"
  );
  const next = commitRemote(state, snapshot(1));
  assert.deepEqual(REPORT_NAMES.map((name) => next.request.evidence[name].status),
    ["stale", "stale", "idle", "idle", "idle", "idle", "idle", "idle", "idle", "idle"]);
});

test("a finished job lapses Cross-validation, Final fit and Smoothing search", () => {
  let state = createInitialEditorState(snapshot(0));
  REPORT_NAMES.forEach((name, i) => { state = answered(state, name, 0, i + 1); });
  const lapsed = lapseReports(state, ["cv", "final", "diagnose"]);
  assert.deepEqual(REPORT_NAMES.map((name) => lapsed.request.evidence[name].status),
    ["current", "stale", "stale", "stale", "current", "current", "current", "current", "current", "current"]);
  assert.equal(lapseReports(state, []), state);
});

test("a report lapsed while its request is in flight takes no answer from that request", () => {
  const asked = beginEvidence(createInitialEditorState(snapshot(0)), "cv", 0, 1, RETRY);
  const lapsed = lapseReports(asked, ["cv"]);
  const answered = completeEvidence(lapsed, "cv", 0, 1, { report: "cv" });
  assert.notEqual(answered.request.evidence.cv.status, "current");
  assert.equal(selectReportNeedsAsk(answered, "cv"), true);
});

test("a report that failed at this revision is asked again when shown", () => {
  let state = createInitialEditorState(snapshot(0));
  assert.equal(selectReportNeedsAsk(state, "final"), true);
  state = answered(state, "validation", 0, 1);
  assert.equal(selectReportNeedsAsk(state, "validation"), false);
  state = failEvidence(beginEvidence(state, "final", 0, 2, RETRY), "final", 0, 2, "superseded");
  assert.equal(state.request.evidence.final.status, "error");
  assert.equal(selectReportNeedsAsk(state, "final"), true);
  assert.equal(selectEvidenceNeedsRefresh(state, "final"), false);
});

test("visible evidence selectors catch editor panels up after returning from reports", () => {
  let state = createInitialEditorState(snapshot(4));
  state = beginEvidence(state, "metrics", 3, 1, { path: "/metrics", payload: {} });
  state = completeEvidence(
    { ...state, remote: { ...state.remote, snapshot: snapshot(3) } },
    "metrics",
    3,
    1,
    { available: true }
  );
  state = { ...state, remote: { ...state.remote, snapshot: snapshot(4) } };

  assert.equal(selectEvidenceNeedsRefresh(state, "metrics"), true);
  assert.deepEqual(selectVisibleEvidencePanels(state), ["metrics", "summary"]);

  state = patchView(state, { activeView: "validation" });
  assert.deepEqual(selectVisibleEvidencePanels(state), ["validation"]);

  // The overview's cards read the validation, cv and diagnose reports; Final fit reads cv's.
  assert.deepEqual(selectVisibleEvidencePanels(patchView(state, { activeView: "assess" })), ["validation", "cv", "diagnose"]);

  state = patchView(state, { activeView: "editor", inspectorPane: "help" });
  assert.deepEqual(selectVisibleEvidencePanels(state), ["metrics"]);
});

test("the overview asks no cv report of a session that offers neither Cross-validation nor Final fit", () => {
  const splice = patchView(createInitialEditorState(spliceSnapshot("split")), { activeView: "assess" });
  assert.deepEqual(selectVisibleEvidencePanels(splice), ["validation", "diagnose"]);
  // One of the two still offered keeps the report its card reads.
  const { cv: _cv, ...finalOff } = spliceSnapshot("split").unavailable ?? {};
  const partly = patchView(createInitialEditorState(spliceSnapshot("split", { unavailable: finalOff })), { activeView: "assess" });
  assert.deepEqual(selectVisibleEvidencePanels(partly), ["validation", "cv", "diagnose"]);
});

test("selector subscriptions ignore unrelated state changes", () => {
  const store = createEditorStore(createInitialEditorState(snapshot()));
  let calls = 0;
  store.subscribe(selectActiveTermName, () => { calls += 1; });
  store.update((state) => patchView(state, { showCi: true }));
  assert.equal(calls, 0);
  store.update((state) => patchView(state, { feature: { kind: "term", name: "missing" } }));
  assert.equal(calls, 0);
});

test("missing selections use one stable immutable empty value", () => {
  const missingSelection = snapshot();
  missingSelection.selection = {};
  const store = createEditorStore(createInitialEditorState(missingSelection));
  const first = selectCurrentSelection(store.getState());
  let calls = 0;
  store.subscribe(selectCurrentSelection, () => { calls += 1; });

  assert.strictEqual(selectCurrentSelection(store.getState()), first);
  assert.equal(Object.isFrozen(first), true);

  store.update((state) => patchView(state, { showCi: true }));

  assert.equal(calls, 0);
  assert.strictEqual(selectCurrentSelection(store.getState()), first);
});

test("initial evidence panel states are independent objects", () => {
  const state = createInitialEditorState(snapshot());
  const panels = EVIDENCE_PANELS.map((panel) => state.request.evidence[panel]);
  assert.equal(new Set(panels).size, EVIDENCE_PANELS.length);
});

test("view patches are immutable and leave prior state untouched", () => {
  const prior = createInitialEditorState(snapshot());
  const next = patchView(prior, { showContrib: true, inspectorPane: "help" });

  assert.notStrictEqual(next, prior);
  assert.notStrictEqual(next.view, prior.view);
  assert.strictEqual(next.remote, prior.remote);
  assert.strictEqual(next.request, prior.request);
  assert.equal(prior.view.showContrib, false);
  assert.equal(prior.view.inspectorPane, "summary");
  assert.equal(next.view.showContrib, true);
  assert.equal(next.view.inspectorPane, "help");
});

test("a no-op store update does not run selectors or notify listeners", () => {
  const initial = createInitialEditorState(snapshot());
  const store = createEditorStore(initial);
  let selectorCalls = 0;
  let calls = 0;
  store.subscribe((state) => {
    selectorCalls += 1;
    return state;
  }, () => { calls += 1; });

  assert.equal(selectorCalls, 1);

  store.update((state) => state);

  assert.strictEqual(store.getState(), initial);
  assert.equal(selectorCalls, 1);
  assert.equal(calls, 0);
});

test("subscriptions notify only for selected changes and stop after unsubscribe", () => {
  const store = createEditorStore(createInitialEditorState(snapshot()));
  /** @type {Array<[boolean, boolean]>} */
  const notifications = [];
  const unsubscribe = store.subscribe(
    (state) => state.view.showCi,
    (value, previous) => notifications.push([value, previous])
  );

  store.update((state) => patchView(state, { showContrib: true }));
  store.update((state) => patchView(state, { showCi: true }));
  store.update((state) => patchView(state, { inspectorOpen: false }));
  unsubscribe();
  store.update((state) => patchView(state, { showCi: false }));

  assert.deepEqual(notifications, [[true, false]]);
});

test("nested updates refresh selector caches before notifying remaining subscribers", () => {
  const store = createEditorStore(createInitialEditorState(snapshot()));
  /** @type {string[]} */
  const notifications = [];
  store.subscribe(
    (state) => state.view.showCi,
    (value, previous) => {
      notifications.push(`trigger:${previous}->${value}`);
      if (value) {
        store.update((state) => patchView(state, { showContrib: true }));
      }
    }
  );
  store.subscribe(
    (state) => `${state.view.showCi}:${state.view.showContrib}`,
    (value, previous) => notifications.push(`peer:${previous}->${value}`)
  );

  store.update((state) => patchView(state, { showCi: true }));

  assert.equal(store.getState().view.showContrib, true);
  assert.deepEqual(notifications, [
    "trigger:false->true",
    "peer:false:false->true:true"
  ]);
});

test("subscription changes during notification take effect immediately", () => {
  const store = createEditorStore(createInitialEditorState(snapshot()));
  let controllerArmed = true;
  let removedCalls = 0;
  let addedCalls = 0;
  let unsubscribeRemoved = () => {};

  store.subscribe(
    (state) => state.view.showCi,
    () => {
      if (!controllerArmed) return;
      controllerArmed = false;
      unsubscribeRemoved();
      store.subscribe(
        (state) => state.view.showCi,
        () => { addedCalls += 1; }
      );
    }
  );
  unsubscribeRemoved = store.subscribe(
    (state) => state.view.showCi,
    () => { removedCalls += 1; }
  );

  store.update((state) => patchView(state, { showCi: true }));

  assert.equal(removedCalls, 0);
  assert.equal(addedCalls, 0);

  store.update((state) => patchView(state, { showCi: false }));
  assert.equal(removedCalls, 0);
  assert.equal(addedCalls, 1);
});

test("listener errors do not starve later subscribers and rethrow after notification", () => {
  const store = createEditorStore(createInitialEditorState(snapshot()));
  /** @type {string[]} */
  const notifications = [];
  let throwOnce = true;
  store.subscribe(
    (state) => state.view.showCi,
    (value, previous) => {
      notifications.push(`first:${previous}->${value}`);
      if (throwOnce) {
        throwOnce = false;
        throw new Error("listener exploded");
      }
    }
  );
  store.subscribe(
    (state) => state.view.showCi,
    (value, previous) => notifications.push(`second:${previous}->${value}`)
  );

  assert.throws(
    () => store.update((state) => patchView(state, { showCi: true })),
    /listener exploded/
  );

  assert.equal(store.getState().view.showCi, true);
  assert.deepEqual(notifications, ["first:false->true", "second:false->true"]);

  store.update((state) => patchView(state, { showCi: false }));
  assert.deepEqual(notifications, [
    "first:false->true",
    "second:false->true",
    "first:true->false",
    "second:true->false"
  ]);
});

test("remote commit falls back to the selected term when the active term disappears", () => {
  const initial = patchView(createInitialEditorState(snapshot()), { feature: { kind: "term", name: "missing" } });
  const nextSnapshot = {
    ...snapshot(2),
    selected_term: "weight",
    terms: {
      weight: { ...snapshot().terms.age, y: [2] },
      height: { ...snapshot().terms.age, y: [3] }
    },
    selection: { weight: [2], height: [3] }
  };

  const next = commitRemote(initial, nextSnapshot);

  assert.equal(next.view.feature.name, "weight");
  assert.equal(selectCurrentTerm(next)?.y[0], 2);
});

test("remote commit falls back to the first term when selected term is empty", () => {
  const initial = patchView(createInitialEditorState(snapshot()), { feature: { kind: "term", name: "missing" } });
  const nextSnapshot = {
    ...snapshot(3),
    selected_term: "",
    terms: {
      height: { ...snapshot().terms.age, y: [3] },
      weight: { ...snapshot().terms.age, y: [2] }
    },
    selection: { height: [3], weight: [2] }
  };

  assert.equal(commitRemote(initial, nextSnapshot).view.feature.name, "height");
});

test("term resolution ignores a stale selected term", () => {
  const staleSelection = snapshot(4);
  staleSelection.selected_term = "removed";
  const initial = createInitialEditorState(staleSelection);

  assert.equal(initial.view.feature.name, "removed");
  assert.equal(selectActiveTermName(initial), "age");
});

test("remote commit ignores a stale selected term when the active term disappeared", () => {
  const initial = patchView(createInitialEditorState(snapshot()), { feature: { kind: "term", name: "missing" } });
  const nextSnapshot = {
    ...snapshot(5),
    selected_term: "removed",
    terms: {
      height: { ...snapshot().terms.age, y: [3] },
      weight: { ...snapshot().terms.age, y: [2] }
    },
    selection: { height: [3], weight: [2] }
  };

  assert.equal(commitRemote(initial, nextSnapshot).view.feature.name, "height");
});

test("selectors expose confirmed state defaults and per-term display overrides", () => {
  const confirmed = snapshot(7);
  confirmed.terms.age.group_display = {
    available: true,
    default_mode: "collapsed",
    collapsed: null
  };
  let state = createInitialEditorState(confirmed);

  assert.strictEqual(selectSnapshot(state), confirmed);
  assert.equal(selectModelRevision(state), 7);
  assert.equal(selectActiveTermName(state), "age");
  assert.strictEqual(selectCurrentTerm(state), confirmed.terms.age);
  assert.deepEqual(selectCurrentSelection(state), [0]);
  assert.equal(selectGroupDisplayMode(state), "collapsed");
  assert.strictEqual(selectMutation(state), state.request.mutation);
  assert.strictEqual(selectEvidence("metrics")(state), state.request.evidence.metrics);

  state = patchView(state, { groupModeByTerm: { age: "expanded" } });
  assert.equal(selectGroupDisplayMode(state), "expanded");

  const empty = createInitialEditorState();
  assert.equal(selectModelRevision(empty), -1);
  assert.equal(selectActiveTermName(empty), "");
  assert.equal(selectCurrentTerm(empty), null);
  assert.deepEqual(selectCurrentSelection(empty), []);
  assert.equal(selectRenderableTerm(empty), null);
  assert.equal(selectGroupDisplayMode(empty), "expanded");
});

test("state modules expose only their requested public symbols", () => {
  assert.deepEqual(Object.keys(storeModule).sort(), [
    "EVIDENCE",
    "JOB_REPORTS",
    "beginEvidence",
    "commitLocalView",
    "commitRemote",
    "commitStructuralTransition",
    "completeEvidence",
    "createEditorStore",
    "createInitialEditorState",
    "deferEvidence",
    "failEvidence",
    "jobResultsKey",
    "jobResultsMoved",
    "lapseReports",
    "moveEvidence",
    "normalizeSelectionIndices",
    "patchView",
    "queueEvidence",
    "selectionIndicesEqual",
    "sessionKey",
    "setPreviewTerm",
    "waitingListChanged"
  ]);
  assert.deepEqual(Object.keys(selectors).sort(), [
    "drawnKey",
    "evidenceAt",
    "selectActiveTermName",
    "selectCheckInputs",
    "selectCurrentSelection",
    "selectCurrentTerm",
    "selectEvidence",
    "selectEvidenceNeedsRefresh",
    "selectGroupDisplayMode",
    "selectModelRevision",
    "selectMutation",
    "selectOfferedChecks",
    "selectOfferedGraphs",
    "selectPendingSteps",
    "selectRenderableTerm",
    "selectReportNeedsAsk",
    "selectShownCompare",
    "selectShownGraphs",
    "selectSnapshot",
    "selectSplitColumns",
    "selectStructuralOff",
    "selectSummaryLevelDisplay",
    "selectThresholdShare",
    "selectVisibleEvidencePanels",
    "selectWaitingTerms"
  ]);
});

test("the pending selector reads the waiting structural changes, and none without them", () => {
  const confirmed = snapshot(7);
  confirmed.pending = [
    { id: "a1b2c3d", operation: "collapse", term: "age", label: "Collapse 1 + 2", params: {}, note: null, time: 1 },
    { id: "b2c3d4e", operation: "shape", term: "age", label: "Line 1 – 2", params: {}, note: null, time: 2 }
  ];
  assert.strictEqual(selectPendingSteps(createInitialEditorState(confirmed)), confirmed.pending);
  assert.deepEqual(selectPendingSteps(createInitialEditorState(snapshot(7))), []);
  assert.deepEqual(selectPendingSteps(createInitialEditorState()), []);
});

test("each term with a change waiting for refit is named once", () => {
  const confirmed = snapshot(7);
  confirmed.pending = [
    { id: "a1b2c3d", operation: "collapse", term: "region", label: "Collapse B + C", params: {}, note: null, time: 1 },
    { id: "b2c3d4e", operation: "shape", term: "age", label: "Line 1 – 2", params: {}, note: null, time: 2 },
    { id: "c3d4e5f", operation: "set_reference", term: "region", label: "Reference B", params: {}, note: null, time: 3 }
  ];
  assert.deepEqual(selectWaitingTerms(createInitialEditorState(confirmed)), ["region", "age"]);
  assert.deepEqual(selectWaitingTerms(createInitialEditorState(snapshot(7))), []);
});

test("an evidence panel whose tool the session does not offer is never requested", () => {
  const offered = snapshot(4);
  const state = createInitialEditorState({
    ...offered,
    unavailable: { summary: "No summary here.", metrics: "No metrics here." },
  });
  assert.deepEqual(selectVisibleEvidencePanels(state), []);
  const onlySummary = createInitialEditorState({ ...offered, unavailable: { summary: "No summary here." } });
  assert.deepEqual(selectVisibleEvidencePanels(onlySummary), ["metrics"]);
  assert.deepEqual(selectVisibleEvidencePanels(patchView(state, { activeView: "validation" })), ["validation"]);
});

test("a splice's Editor view asks for the summary its threshold card reads, whatever the inspector shows", () => {
  const state = createInitialEditorState(spliceSnapshot("split"));
  /** @type {Partial<import('../../src/superglm/editor/app/api/contracts.js').EditorViewState>[]} */
  const views = [{ inspectorOpen: false }, { inspectorOpen: true, inspectorPane: "help" }, { inspectorPane: "summary" }];
  for (const view of views) {
    assert.deepEqual(selectVisibleEvidencePanels(patchView(state, view)), ["summary"], JSON.stringify(view));
  }
  // A summary a structural change already carried is not asked again; another tab asks for its own.
  assert.deepEqual(selectVisibleEvidencePanels(state, { summaryCommitted: true }), []);
  assert.deepEqual(selectVisibleEvidencePanels(patchView(state, { activeView: "validation" })), ["validation"]);
  // Any other session asks for the summary only while the inspector shows it.
  const plain = createInitialEditorState(snapshot(4));
  assert.deepEqual(selectVisibleEvidencePanels(patchView(plain, { inspectorOpen: false })), ["metrics"]);
  assert.deepEqual(selectVisibleEvidencePanels(patchView(plain, { inspectorPane: "help" })), ["metrics"]);
});

test("the tools that refit are off exactly while the session gives a structural sentence", () => {
  assert.equal(
    selectStructuralOff(createInitialEditorState(spliceSnapshot("split"))),
    "Changes that refit are not offered for a splice yet.",
  );
  assert.equal(selectStructuralOff(createInitialEditorState(snapshot(4))), null);
  // A SuperLSS session lists its own tools that are off, and refits.
  const lss = { ...snapshot(4), unavailable: { summary: "No summary here.", metrics: "No metrics here." } };
  assert.equal(selectStructuralOff(createInitialEditorState(lss)), null);
});

/**
 * `state` with each of `names` answered for its model.
 * @param {EditorState} state
 * @param {readonly import('../../src/superglm/editor/app/api/contracts.js').ReportName[]} names
 */
function withCurrentEvidence(state, names) {
  const revision = state.remote.snapshot?.model_revision ?? 0;
  return names.reduce((next, name, i) => answered(next, name, revision, i + 1), state);
}

test("a waiting change lapses the report views and leaves each check current", () => {
  const state = withCurrentEvidence(createInitialEditorState(snapshot()), ["cv", "check_qq"]);
  const next = commitRemote(state, {
    ...snapshot(),
    pending: [{ id: "s1", operation: "collapse", term: "x", label: "Collapse", params: {}, note: null, time: 0 }]
  });
  assert.equal(next.request.evidence.cv.status, "stale");
  assert.equal(next.request.evidence.check_qq.status, "current");
  // A new model lapses the checks as well.
  assert.equal(commitRemote(state, snapshot(1)).request.evidence.check_qq.status, "stale");
});

test("an open check asks its own report, and the overview its offered checks", () => {
  const state = { ...createInitialEditorState({ ...snapshot(), checks: ["check_qq", "check_ae"] }) };
  assert.deepEqual(selectVisibleEvidencePanels(patchView(state, { activeView: "check_ae" })), ["check_ae"]);
  assert.deepEqual(selectVisibleEvidencePanels(patchView(state, { activeView: "assess" })),
    ["validation", "cv", "diagnose", "check_ae", "check_qq"]);
  assert.equal(state.view.compareOriginal, false);
  assert.equal(state.view.highlightOutside, false);
});

test("the offered checks are the snapshot's, and none before a snapshot or for a SuperGLM", () => {
  const offered = createInitialEditorState({ ...snapshot(), checks: ["check_pit", "check_qq"] });
  assert.deepEqual(selectOfferedChecks(offered), ["check_pit", "check_qq"]);
  assert.strictEqual(selectOfferedChecks(offered), selectOfferedChecks(offered));
  assert.deepEqual(selectOfferedChecks(createInitialEditorState(snapshot())), []);
  assert.deepEqual(selectOfferedChecks(createInitialEditorState()), []);
  // A name this page does not know is not a check it can ask.
  const unknown = createInitialEditorState({ ...snapshot(), checks: /** @type {any} */ (["check_qq", "check_new"]) });
  assert.deepEqual(selectOfferedChecks(unknown), ["check_qq"]);
  assert.deepEqual(selectVisibleEvidencePanels(patchView(createInitialEditorState(snapshot()), { activeView: "assess" })),
    ["validation", "cv", "diagnose"]);
});
