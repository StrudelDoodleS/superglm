import assert from "node:assert/strict";
import test from "node:test";

import * as actionsModule from "../../src/superglm/editor/app/state/actions.js";
import { CHECK_REPORTS, facetKey, graphKey } from "../../src/superglm/editor/app/api/contracts.js";
import { CHECK_UNANSWERED } from "../../src/superglm/editor/app/state/assess.js";
import { withCompareView } from "../../src/superglm/editor/app/state/compare_view.js";
import { showFeature } from "../../src/superglm/editor/app/state/feature_view.js";
import { withGraphChoice } from "../../src/superglm/editor/app/state/graph_choice.js";
import {
  beginEvidence,
  commitRemote,
  commitStructuralTransition,
  completeEvidence,
  createEditorStore,
  createInitialEditorState,
  failEvidence,
  patchView as patchViewState,
  setPreviewTerm
} from "../../src/superglm/editor/app/state/store.js";
import {
  selectActiveTermName,
  selectCurrentSelection,
  selectReportNeedsAsk,
  selectVisibleEvidencePanels as selectVisibleEvidencePanelsOf
} from "../../src/superglm/editor/app/state/selectors.js";

/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').EditorState} EditorState */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').ReportName} ReportName */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').AppView} AppView */
/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').PendingStep} PendingStep */

const { createEditorActions } = actionsModule;

/** @returns {import('../../src/superglm/editor/app/api/contracts.js').TermPayload} */
function termPayload() {
  return {
    kind: "spline",
    term_type: "spline",
    x: [1],
    y: [1],
    original_y: [1],
    previous_y: null,
    levels: null,
    shape: { available: true, reason: null, ranges: [], support: null, specials: [] },
    n_points: 1,
    controls: null,
    group_display: null,
    impact: {}
  };
}

/** @param {number} revision @returns {import('../../src/superglm/editor/app/api/contracts.js').EditorSnapshot} */
function snapshot(revision) {
  return {
    model_revision: revision,
    selected_term: "age",
    terms: { age: termPayload() },
    selection: { age: [0] },
    undo_redo: { undo: null, redo: null },
    timeline: [{ kind: "marker" }],
    in_force_is_original: true
  };
}

function transitionEnvelope(revision = 7, source = "in_force") {
  return {
    state: snapshot(revision),
    summary: { available: true, source },
    timing: {
      operation: "collapse_levels",
      fit_ms: 6,
      summary_ms: 2,
      state_ms: 1,
      server_total_ms: 12
    }
  };
}

/**
 * @template T
 * @returns {{promise:Promise<T>, resolve:(value:T)=>void, reject:(reason:unknown)=>void}}
 */
function deferred() {
  /** @type {(value:T|PromiseLike<T>)=>void} */
  let resolvePromise = () => {};
  /** @type {(reason:unknown)=>void} */
  let rejectPromise = () => {};
  const promise = new Promise((resolve, reject) => {
    resolvePromise = resolve;
    rejectPromise = reject;
  });
  return {
    promise,
    resolve: (value) => resolvePromise(value),
    reject: (reason) => rejectPromise(reason)
  };
}

test("nextPaint resolves only after two animation frames", async (t) => {
  const original = globalThis.requestAnimationFrame;
  /** @type {FrameRequestCallback[]} */
  const frames = [];
  /** @type {typeof requestAnimationFrame} */
  const requestFrame = (callback) => {
    frames.push(callback);
    return frames.length;
  };
  Object.defineProperty(globalThis, "requestAnimationFrame", {
    configurable: true,
    writable: true,
    value: requestFrame
  });
  t.after(() => {
    Object.defineProperty(globalThis, "requestAnimationFrame", {
      configurable: true,
      writable: true,
      value: original
    });
  });
  let settled = false;
  const pending = actionsModule.nextPaint().then(() => { settled = true; });

  assert.equal(frames.length, 1);
  const first = frames.shift();
  assert.ok(first);
  first(0);
  await Promise.resolve();
  assert.equal(frames.length, 1);
  assert.equal(settled, false);

  const second = frames.shift();
  assert.ok(second);
  second(16);
  await pending;
  assert.equal(settled, true);
});

test("initialize commits the authoritative snapshot and view patches stay local", async () => {
  const store = createEditorStore(createInitialEditorState());
  const authoritative = snapshot(4);
  const actions = createEditorActions({
    store,
    client: { postJSON: async () => ({}), getState: async () => authoritative }
  });

  assert.strictEqual(await actions.initialize(), authoritative);
  assert.strictEqual(store.getState().remote.snapshot, authoritative);

  const remote = store.getState().remote;
  actions.patchView({ showCi: true });
  assert.equal(store.getState().view.showCi, true);
  assert.strictEqual(store.getState().remote, remote);
});

test("successful mutation commits once and schedules only a new revision", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  /** @type {number[]} */
  const scheduled = [];
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => {
        assert.equal(store.getState().request.mutation.blocking, false);
        return snapshot(1);
      },
      getState: async () => snapshot(1)
    },
    scheduleVisibleEvidence: (revision) => { scheduled.push(revision); }
  });

  const result = await actions.executeStateMutation({
    name: "shift",
    path: "/op",
    payload: { operation: "shift_up" }
  });

  assert.equal(result.ok, true);
  assert.equal(store.getState().remote.snapshot?.model_revision, 1);
  assert.deepEqual(store.getState().request.mutation, {
    status: "idle", operation: null, error: null
  });
  assert.equal(store.getState().request.recovery, null);
  assert.deepEqual(scheduled, [1]);
});

test("an asynchronous scheduling error cannot turn a confirmed mutation into a failure", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  const actions = createEditorActions({
    store,
    client: { postJSON: async () => snapshot(1), getState: async () => snapshot(1) },
    scheduleVisibleEvidence: async () => { throw new Error("scheduler bug"); }
  });

  const result = await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });

  assert.equal(result.ok, true);
  assert.equal(store.getState().remote.snapshot?.model_revision, 1);
  assert.equal(store.getState().request.mutation.status, "idle");
  assert.equal(store.getState().request.recovery, null);
  await Promise.resolve();
});

test("same-revision mutation clears preview without scheduling evidence", async () => {
  const confirmed = snapshot(2);
  let state = createInitialEditorState(confirmed);
  state = setPreviewTerm(state, "age", { ...termPayload(), y: [1.5] });
  const store = createEditorStore(state);
  /** @type {number[]} */
  const scheduled = [];
  const returned = snapshot(2);
  const actions = createEditorActions({
    store,
    client: { postJSON: async () => returned, getState: async () => returned },
    scheduleVisibleEvidence: (revision) => { scheduled.push(revision); }
  });

  const result = await actions.executeStateMutation({
    name: "select",
    path: "/select",
    payload: { term: "age", indices: [0] }
  });

  assert.equal(result.ok, true);
  assert.strictEqual(store.getState().remote.snapshot, returned);
  assert.equal(store.getState().view.preview, null);
  assert.deepEqual(scheduled, []);
});

test("an undo that changes only the waiting list re-requests the stale report", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(2)));
  /** @type {[number, unknown][]} */
  const scheduled = [];
  const undone = snapshot(2);
  undone.pending = [
    { id: "abc1234", operation: "collapse", term: "age", label: "Collapse", params: {}, note: null, time: 0 }
  ];
  const actions = createEditorActions({
    store,
    client: { postJSON: async () => undone, getState: async () => undone },
    scheduleVisibleEvidence: (revision, options) => { scheduled.push([revision, options]); }
  });

  const result = await actions.executeStateMutation({
    name: "redo",
    path: "/op",
    payload: { operation: "redo" }
  });

  assert.equal(result.ok, true);
  assert.deepEqual(scheduled, [[2, { immediate: true, onlyStale: true }]]);
});

test("a running mutation suppresses ordinary and structural duplicate submissions", async () => {
  const pendingResponse = deferred();
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  let calls = 0;
  const actions = createEditorActions({
    store,
    client: {
      postJSON: () => {
        calls += 1;
        return pendingResponse.promise;
      },
      getState: async () => snapshot(0)
    }
  });

  const first = actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  const second = await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  const structural = await actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } }
  });

  assert.equal(second.ok, false);
  assert.equal(second.skipped, true);
  assert.ok(second.error instanceof Error);
  assert.equal(structural.ok, false);
  assert.equal(structural.skipped, true);
  assert.ok(structural.error instanceof Error);
  assert.equal(calls, 1);

  pendingResponse.resolve(snapshot(1));
  assert.equal((await first).ok, true);
});

test("structural mutation commits, paints, becomes idle, then schedules immediate evidence", async () => {
  const envelope = transitionEnvelope();
  const store = createEditorStore(createInitialEditorState(snapshot(2)));
  /** @type {string[]} */
  const events = [];
  let postCalls = 0;
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async (path, payload) => {
        postCalls += 1;
        events.push("post");
        assert.equal(store.getState().request.mutation.blocking, true);
        assert.equal(path, "/stage");
        assert.deepEqual(payload, { operation: "collapse", term: "age", params: { levels: ["1", "2"] } });
        return envelope;
      },
      getState: async () => { throw new Error("success must not recover through /state"); }
    },
    waitForPaint: async () => {
      events.push("paint");
      assert.equal(store.getState().request.mutation.status, "running");
    },
    scheduleVisibleEvidence: (revision, options) => {
      events.push(`evidence:${revision}:${options?.immediate}:${options?.summaryCommitted}`);
      assert.equal(store.getState().request.mutation.status, "idle");
    }
  });
  store.subscribe((state) => state.remote, () => { events.push("commit"); });
  store.subscribe((state) => state.request.mutation.status, (status) => {
    if (status === "idle") events.push("idle");
  });

  const pending = actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } },
    onRequestSettled: () => { events.push("request-settled"); },
    onPrimaryCommitted: () => {
      events.push("primary-committed");
      assert.equal(store.getState().request.mutation.status, "running");
    },
    onPaintSettled: () => {
      events.push("paint-settled");
      assert.equal(store.getState().request.mutation.status, "running");
    }
  });
  const result = await pending;

  assert.deepEqual(result, { ok: true, envelope });
  assert.equal(postCalls, 1);
  assert.strictEqual(store.getState().remote.snapshot, envelope.state);
  assert.strictEqual(store.getState().remote.summary, envelope.summary);
  assert.deepEqual(events, [
    "post",
    "request-settled",
    "commit",
    "primary-committed",
    "paint",
    "paint-settled",
    "idle",
    "evidence:7:true:true"
  ]);
});

for (const hookFailure of ["throw", "reject"]) {
  test(`request-settled hook may ${hookFailure} without changing structural success`, async () => {
    const envelope = transitionEnvelope();
    const store = createEditorStore(createInitialEditorState(snapshot(2)));
    let hookCalls = 0;
    const actions = createEditorActions({
      store,
      client: {
        postJSON: async () => envelope,
        getState: async () => { throw new Error("success must not recover through /state"); }
      },
      waitForPaint: async () => {}
    });

    const onRequestSettled = hookFailure === "throw"
      ? () => {
          hookCalls += 1;
          throw new Error("timing hook failed");
        }
      : async () => {
          hookCalls += 1;
          throw new Error("timing hook failed");
        };
    const result = await actions.executeStructuralMutation({
      name: "collapse levels",
      path: "/stage",
      payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } },
      onRequestSettled
    });

    assert.equal(hookCalls, 1);
    assert.deepEqual(result, { ok: true, envelope });
    assert.strictEqual(store.getState().remote.snapshot, envelope.state);
    assert.equal(store.getState().request.recovery, null);
  });
}

test("subscriber failures after structural commit retain success and notify remaining listeners", async () => {
  const envelope = transitionEnvelope();
  const store = createEditorStore(createInitialEditorState(snapshot(2)));
  /** @type {string[]} */
  const notifications = [];
  store.subscribe((state) => state.remote.snapshot, () => {
    notifications.push("snapshot");
    throw new Error("snapshot listener failed");
  });
  store.subscribe((state) => state.remote.summary, () => {
    notifications.push("summary");
  });
  store.subscribe((state) => state.request.mutation.status, (status) => {
    notifications.push(`mutation:${status}`);
    if (status === "idle") throw new Error("idle listener failed");
  });
  let postCalls = 0;
  let recoveryCalls = 0;
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => {
        postCalls += 1;
        return envelope;
      },
      getState: async () => {
        recoveryCalls += 1;
        return snapshot(99);
      }
    },
    waitForPaint: async () => {}
  });

  const result = await actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } }
  });

  assert.deepEqual(result, { ok: true, envelope });
  assert.equal(postCalls, 1);
  assert.equal(recoveryCalls, 0);
  assert.strictEqual(store.getState().remote.snapshot, envelope.state);
  assert.strictEqual(store.getState().remote.summary, envelope.summary);
  assert.deepEqual(store.getState().request.mutation, {
    status: "idle", operation: null, error: null
  });
  assert.equal(store.getState().request.recovery?.retry, null);
  assert.match(store.getState().request.recovery?.message || "", /refresh.*incomplete/i);
  assert.deepEqual(notifications, [
    "mutation:running", "snapshot", "summary", "mutation:idle"
  ]);
});

test("successful structural finalization cannot reject on an idle listener error", async () => {
  const envelope = transitionEnvelope();
  const store = createEditorStore(createInitialEditorState(snapshot(2)));
  store.subscribe((state) => state.request.mutation.status, (status) => {
    if (status === "idle") throw new Error("idle listener failed");
  });
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => envelope,
      getState: async () => { throw new Error("success must not recover through /state"); }
    },
    waitForPaint: async () => {}
  });

  const result = await actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } }
  });

  assert.deepEqual(result, { ok: true, envelope });
  assert.equal(store.getState().request.mutation.status, "idle");
  assert.equal(store.getState().request.recovery, null);
  assert.strictEqual(store.getState().remote.snapshot, envelope.state);
});

test("structural commit failure before envelope installation stays ambiguous", async () => {
  const baseStore = createEditorStore(createInitialEditorState(snapshot(2)));
  const confirmedRemote = baseStore.getState().remote;
  let updateCalls = 0;
  const store = {
    getState: baseStore.getState,
    subscribe: baseStore.subscribe,
    /** @param {(state:EditorState)=>EditorState} updater */
    update(updater) {
      updateCalls += 1;
      if (updateCalls === 2) {
        updater(baseStore.getState());
        throw new Error("commit did not install");
      }
      baseStore.update(updater);
    }
  };
  let recoveryCalls = 0;
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => transitionEnvelope(),
      getState: async () => {
        recoveryCalls += 1;
        return snapshot(2);
      }
    },
    waitForPaint: async () => {}
  });

  const result = await actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } }
  });

  assert.equal(result.ok, false);
  assert.equal(recoveryCalls, 1);
  assert.strictEqual(baseStore.getState().remote, confirmedRemote);
  assert.equal(baseStore.getState().request.mutation.status, "error");
  assert.equal(baseStore.getState().request.recovery?.retry, null);
});

test("malformed structural response reconciles once and cannot be retried", async () => {
  const confirmedEnvelope = transitionEnvelope(2, "selected");
  const confirmedState = commitStructuralTransition(
    createInitialEditorState(snapshot(1)),
    confirmedEnvelope
  );
  const confirmedRemote = confirmedState.remote;
  const store = createEditorStore(confirmedState);
  const validEnvelope = transitionEnvelope();
  let postCalls = 0;
  /** @type {string[]} */
  const events = [];
  /** @type {number[]} */
  const secondaryRevisions = [];
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => {
        postCalls += 1;
        events.push("post");
        return { state: snapshot(7), timing: validEnvelope.timing };
      },
      getState: async () => {
        events.push("get");
        throw new Error("offline");
      }
    },
    waitForPaint: async () => {}
  });
  const descriptor = {
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } },
    onRequestSettled: () => { events.push("request-settled"); },
    waitForSecondary: (/** @type {number} */ revision) => { secondaryRevisions.push(revision); }
  };

  const failed = await actions.executeStructuralMutation(descriptor);

  assert.equal(failed.ok, false);
  if (failed.ok) assert.fail("malformed envelope unexpectedly succeeded");
  assert.match(failed.error.message, /malformed/i);
  assert.strictEqual(store.getState().remote, confirmedRemote);
  assert.equal(store.getState().request.mutation.status, "error");
  assert.equal(store.getState().request.recovery?.retry, null);
  assert.match(store.getState().request.recovery?.message || "", /outcome.*uncertain/i);
  assert.match(store.getState().request.recovery?.message || "", /not retried/i);
  assert.deepEqual(events, ["post", "request-settled", "get"]);

  const retried = await actions.retryMutation();

  assert.equal(retried.ok, false);
  assert.equal(retried.skipped, true);
  assert.equal(postCalls, 1);
  assert.deepEqual(secondaryRevisions, []);
});

test("structural response validates the state object before committing", async () => {
  const confirmed = snapshot(2);
  const store = createEditorStore(createInitialEditorState(confirmed));
  const envelope = transitionEnvelope();
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => ({ summary: envelope.summary, timing: envelope.timing }),
      getState: async () => { throw new Error("offline"); }
    },
    waitForPaint: async () => {}
  });

  const result = await actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } }
  });

  assert.equal(result.ok, false);
  if (result.ok) assert.fail("missing state unexpectedly succeeded");
  assert.match(result.error.message, /malformed/i);
  assert.strictEqual(store.getState().remote.snapshot, confirmed);
});

test("structural response rejects malformed snapshot and timing contracts", async () => {
  const valid = transitionEnvelope();
  const malformedEnvelopes = [
    {
      ...valid,
      state: { ...valid.state, terms: [] }
    },
    {
      ...valid,
      timing: { ...valid.timing, state_ms: Number.POSITIVE_INFINITY }
    },
    {
      ...valid,
      state: { ...valid.state, undo_redo: { undo: 3, redo: null } }
    }
  ];

  for (const malformed of malformedEnvelopes) {
    const confirmed = snapshot(2);
    const store = createEditorStore(createInitialEditorState(confirmed));
    const actions = createEditorActions({
      store,
      client: {
        postJSON: async () => malformed,
        getState: async () => { throw new Error("offline"); }
      },
      waitForPaint: async () => {}
    });

    const result = await actions.executeStructuralMutation({
      name: "collapse levels",
      path: "/stage",
      payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } }
    });

    assert.equal(result.ok, false);
    if (result.ok) assert.fail("malformed contract unexpectedly succeeded");
    assert.match(result.error.message, /malformed/i);
    assert.strictEqual(store.getState().remote.snapshot, confirmed);
  }
});

test("structural paint failure keeps authoritative success without recovery", async () => {
  const confirmedEnvelope = transitionEnvelope(2, "selected");
  const confirmedState = commitStructuralTransition(
    createInitialEditorState(snapshot(1)),
    confirmedEnvelope
  );
  const confirmedRemote = confirmedState.remote;
  const store = createEditorStore(confirmedState);
  const envelope = transitionEnvelope();
  let postCalls = 0;
  let recoveryCalls = 0;
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => {
        postCalls += 1;
        return envelope;
      },
      getState: async () => {
        recoveryCalls += 1;
        return snapshot(99);
      }
    },
    waitForPaint: async () => { throw new Error("paint failed"); }
  });

  const result = await actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } }
  });

  assert.deepEqual(result, { ok: true, envelope });
  assert.equal(postCalls, 1);
  assert.equal(recoveryCalls, 0);
  assert.strictEqual(store.getState().remote.snapshot, envelope.state);
  assert.strictEqual(store.getState().remote.summary, envelope.summary);
  assert.notStrictEqual(store.getState().remote, confirmedRemote);
  assert.deepEqual(store.getState().request.mutation, {
    status: "idle", operation: null, error: null
  });
  assert.equal(store.getState().request.recovery?.retry, null);
  assert.match(store.getState().request.recovery?.message || "", /change completed/i);
  assert.match(store.getState().request.recovery?.message || "", /refresh.*incomplete/i);
});

test("structural evidence scheduling failure cannot change authoritative success", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(2)));
  const envelope = transitionEnvelope();
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => envelope,
      getState: async () => { throw new Error("success must not recover"); }
    },
    waitForPaint: async () => {},
    scheduleVisibleEvidence: () => { throw new Error("scheduler failed"); }
  });

  const result = await actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } }
  });

  assert.deepEqual(result, { ok: true, envelope });
  assert.strictEqual(store.getState().remote.snapshot, envelope.state);
  assert.equal(store.getState().request.mutation.status, "idle");
  assert.equal(store.getState().request.recovery, null);
});

test("ambiguous structural failure reconciles by current revision and never retries", async () => {
  const cases = [
    { name: "older", getState: async () => snapshot(1), revision: 2, retain: true },
    { name: "equal", getState: async () => snapshot(2), revision: 2, retain: true },
    { name: "newer", getState: async () => snapshot(3), revision: 3, retain: false },
    {
      name: "offline",
      getState: async () => { throw new Error("offline"); },
      revision: 2,
      retain: true
    },
    {
      name: "malformed",
      getState: async () => ({ model_revision: 9 }),
      revision: 2,
      retain: true
    }
  ];

  for (const recoveryCase of cases) {
    const confirmedEnvelope = transitionEnvelope(2, "old");
    const confirmedState = commitStructuralTransition(
      createInitialEditorState(snapshot(1)),
      confirmedEnvelope
    );
    const confirmedRemote = confirmedState.remote;
    const store = createEditorStore(confirmedState);
    let postCalls = 0;
    let recoveryCalls = 0;
    let settledCalls = 0;
    const actions = createEditorActions({
      store,
      client: {
        postJSON: async () => {
          postCalls += 1;
          throw new Error("response lost");
        },
        getState: async () => {
          recoveryCalls += 1;
          return recoveryCase.getState();
        }
      },
      waitForPaint: async () => {}
    });

    const result = await actions.executeStructuralMutation({
      name: "collapse levels",
      path: "/stage",
      payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } },
      onRequestSettled: () => { settledCalls += 1; }
    });

    assert.equal(result.ok, false, recoveryCase.name);
    assert.equal(postCalls, 1, recoveryCase.name);
    assert.equal(recoveryCalls, 1, recoveryCase.name);
    assert.equal(settledCalls, 1, recoveryCase.name);
    assert.equal(store.getState().remote.snapshot?.model_revision, recoveryCase.revision);
    if (recoveryCase.retain) {
      assert.strictEqual(store.getState().remote, confirmedRemote, recoveryCase.name);
    } else {
      assert.equal(store.getState().remote.summary?.available, false, recoveryCase.name);
      assert.match(
        store.getState().remote.summary?.error || "",
        /reconciled.*stale.*refresh/i,
        recoveryCase.name
      );
    }
    assert.equal(store.getState().request.recovery?.retry, null, recoveryCase.name);
    assert.match(
      store.getState().request.recovery?.message || "",
      /outcome.*uncertain.*not retried/i,
      recoveryCase.name
    );

    const retry = await actions.retryMutation();
    assert.equal(retry.ok, false, recoveryCase.name);
    assert.equal(retry.skipped, true, recoveryCase.name);
    assert.equal(postCalls, 1, recoveryCase.name);
    assert.equal(recoveryCalls, 1, recoveryCase.name);
  }
});

test("structural reconciliation uses the current revision after recovery starts", async () => {
  const recovery = deferred();
  const recoveryStarted = deferred();
  const confirmedState = commitStructuralTransition(
    createInitialEditorState(snapshot(1)),
    transitionEnvelope(2, "old")
  );
  const store = createEditorStore(confirmedState);
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw new Error("response lost"); },
      getState: async () => {
        recoveryStarted.resolve(undefined);
        return recovery.promise;
      }
    },
    waitForPaint: async () => {}
  });

  const pending = actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } }
  });
  await recoveryStarted.promise;
  const newerEnvelope = transitionEnvelope(5, "newer");
  store.update((state) => commitStructuralTransition(state, newerEnvelope));
  const newerRemote = store.getState().remote;
  recovery.resolve(snapshot(3));

  const result = await pending;
  assert.equal(result.ok, false);
  assert.strictEqual(store.getState().remote, newerRemote);
  assert.equal(store.getState().request.recovery?.retry, null);
});

test("failed mutation preserves confirmed state, clears preview, and records retry", async () => {
  const confirmed = snapshot(2);
  const confirmedY = confirmed.terms.age.y;
  const confirmedYValues = confirmedY.slice();
  let state = createInitialEditorState(confirmed);
  state = setPreviewTerm(state, "age", { ...termPayload(), y: [1.8] });
  const store = createEditorStore(state);
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw new Error("network down"); },
      getState: async () => { throw new Error("still offline"); }
    }
  });
  const payload = { term: "age" };

  const result = await actions.executeStateMutation({ name: "drag", path: "/drag", payload });

  assert.equal(result.ok, false);
  assert.equal(result.error.message, "network down");
  assert.strictEqual(store.getState().remote.snapshot, confirmed);
  assert.strictEqual(store.getState().remote.snapshot?.terms.age.y, confirmedY);
  assert.deepEqual(store.getState().remote.snapshot?.terms.age.y, confirmedYValues);
  assert.equal(store.getState().view.preview, null);
  assert.deepEqual(store.getState().request.mutation, {
    status: "error", operation: "drag", error: "network down"
  });
  assert.deepEqual(store.getState().request.recovery, {
    message: "network down",
    retry: { name: "drag", path: "/drag", payload }
  });
});

test("mutation retry descriptors snapshot caller-owned payloads", async () => {
  const pendingResponse = deferred();
  const confirmed = snapshot(2);
  const store = createEditorStore(createInitialEditorState(confirmed));
  /** @type {Record<string, unknown>[]} */
  const requests = [];
  const actions = createEditorActions({
    store,
    client: {
      postJSON: (_path, payload) => {
        requests.push(payload);
        return pendingResponse.promise;
      },
      getState: async () => { throw new Error("offline"); }
    }
  });
  const payload = { operation: "drag", point: { index: 3 } };

  const pending = actions.executeStateMutation({ name: "drag", path: "/drag", payload });
  payload.operation = "mutated";
  payload.point.index = 99;
  pendingResponse.reject(new Error("network down"));
  await pending;

  assert.deepEqual(requests[0], { operation: "drag", point: { index: 3 } });
  const retry = store.getState().request.recovery?.retry;
  assert.ok(retry);
  assert.deepEqual(retry.payload, {
    operation: "drag", point: { index: 3 }
  });
});

test("failed mutation commits a newer recovered snapshot with unavailable summary", async () => {
  const initial = commitStructuralTransition(
    createInitialEditorState(snapshot(1)),
    transitionEnvelope(2, "old")
  );
  const store = createEditorStore(initial);
  const recovered = snapshot(3);
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw new Error("response lost"); },
      getState: async () => recovered
    }
  });

  const result = await actions.executeStateMutation({ name: "drag", path: "/drag", payload: {} });

  assert.equal(result.ok, false);
  assert.strictEqual(store.getState().remote.snapshot, recovered);
  assert.equal(store.getState().remote.summary?.available, false);
  assert.match(store.getState().remote.summary?.error || "", /reconciled.*stale.*refresh/i);
  assert.equal(store.getState().request.recovery?.message, "response lost");
});

test("failed ordinary mutation accepts same-revision authoritative UI state", async () => {
  const initial = commitStructuralTransition(
    createInitialEditorState(snapshot(1)),
    transitionEnvelope(2, "selected")
  );
  const confirmedSummary = initial.remote.summary;
  const recovered = snapshot(2);
  recovered.selected_term = "region";
  recovered.terms.region = termPayload();
  recovered.selection.region = [];
  const store = createEditorStore(initial);
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw new Error("response lost"); },
      getState: async () => recovered
    }
  });

  const result = await actions.executeStateMutation({
    name: "term",
    path: "/term",
    payload: { term: "region" }
  });

  assert.equal(result.ok, false);
  assert.strictEqual(store.getState().remote.snapshot, recovered);
  assert.strictEqual(store.getState().remote.summary, confirmedSummary);
  assert.equal(store.getState().remote.snapshot?.selected_term, "region");
});

test("late ordinary recovery cannot rewind or mix a newer authoritative pair", async () => {
  const recovery = deferred();
  const recoveryStarted = deferred();
  const initial = commitStructuralTransition(
    createInitialEditorState(snapshot(1)),
    transitionEnvelope(2, "old")
  );
  const store = createEditorStore(initial);
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw new Error("response lost"); },
      getState: async () => {
        recoveryStarted.resolve(undefined);
        return recovery.promise;
      }
    }
  });

  const pending = actions.executeStateMutation({ name: "drag", path: "/drag", payload: {} });
  await recoveryStarted.promise;
  const newerEnvelope = transitionEnvelope(5, "newer");
  store.update((state) => commitStructuralTransition(state, newerEnvelope));
  const newerRemote = store.getState().remote;
  recovery.resolve(snapshot(3));

  const result = await pending;

  assert.equal(result.ok, false);
  assert.strictEqual(store.getState().remote, newerRemote);
  assert.deepEqual(store.getState().request.recovery?.retry, {
    name: "drag", path: "/drag", payload: {}
  });
});

test("failed recovery never rewinds a newer authoritative commit", async () => {
  const pendingResponse = deferred();
  const store = createEditorStore(createInitialEditorState(snapshot(2)));
  const newer = snapshot(3);
  const actions = createEditorActions({
    store,
    client: {
      postJSON: () => pendingResponse.promise,
      getState: async () => { throw new Error("offline"); }
    }
  });

  const pending = actions.executeStateMutation({ name: "drag", path: "/drag", payload: {} });
  store.update((state) => commitRemote(state, newer));
  pendingResponse.reject(new Error("response lost"));
  await pending;

  assert.strictEqual(store.getState().remote.snapshot, newer);
  assert.equal(store.getState().request.recovery?.message, "response lost");
});

test("evidence reducers retain confirmed payloads and reject stale completions", () => {
  const previousPayload = { value: "confirmed" };
  let state = createInitialEditorState(snapshot(5));
  state = {
    ...state,
    request: {
      ...state.request,
      evidence: {
        ...state.request.evidence,
        metrics: {
          ...state.request.evidence.metrics,
          status: "current",
          revision: 4,
          sequence: 3,
          payload: previousPayload
        }
      }
    }
  };

  const retry = { path: "/metrics", payload: { metric: "deviance" } };
  const updating = beginEvidence(state, "metrics", 5, 4, retry);
  assert.equal(updating.request.evidence.metrics.status, "updating");
  assert.strictEqual(updating.request.evidence.metrics.payload, previousPayload);
  assert.strictEqual(updating.request.evidence.metrics.retry, retry);

  assert.strictEqual(
    completeEvidence(updating, "metrics", 4, 4, { value: "old revision" }),
    updating
  );
  assert.strictEqual(
    completeEvidence(updating, "metrics", 5, 3, { value: "old sequence" }),
    updating
  );

  const failed = failEvidence(updating, "metrics", 5, 4, new Error("offline"));
  assert.equal(failed.request.evidence.metrics.status, "stale");
  assert.strictEqual(failed.request.evidence.metrics.payload, previousPayload);
  assert.equal(failed.request.evidence.metrics.error, "Error: offline");

  const complete = completeEvidence(updating, "metrics", 5, 4, { value: "fresh" });
  assert.equal(complete.request.evidence.metrics.status, "current");
  assert.deepEqual(complete.request.evidence.metrics.payload, { value: "fresh" });
  assert.equal(complete.request.evidence.metrics.retry, null);
});

test("evidence failure without a confirmed payload becomes an error", () => {
  const state = beginEvidence(
    createInitialEditorState(snapshot(2)),
    "summary",
    2,
    1,
    { path: "/summary", payload: {} }
  );

  const failed = failEvidence(state, "summary", 2, 1, "summary unavailable");

  assert.equal(failed.request.evidence.summary.status, "error");
  assert.equal(failed.request.evidence.summary.payload, null);
  assert.equal(failed.request.evidence.summary.error, "summary unavailable");
});

test("per-panel debounce runs only the latest scheduled revision", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(1)));
  /** @type {Map<number, {callback:()=>void, delay:number}>} */
  const timers = new Map();
  let nextTimer = 1;
  /** @type {Array<Record<string, unknown>>} */
  const requests = [];
  const current = deferred();
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async (_path, payload) => {
        requests.push(payload);
        return {
          available: true,
          model_revision: payload.model_revision,
          request_sequence: payload.request_sequence
        };
      },
      getState: async () => snapshot(1)
    },
    setTimer: (callback, delay) => {
      const id = nextTimer;
      nextTimer += 1;
      timers.set(id, { callback, delay });
      return id;
    },
    clearTimer: (id) => { timers.delete(id); }
  });
  store.subscribe(
    (state) => state.request.evidence.metrics.status,
    (status) => { if (status === "current") current.resolve(undefined); }
  );

  actions.schedulePanelEvidence("metrics", "/metrics", { marker: 1 });
  store.update((state) => commitRemote(state, snapshot(2)));
  actions.schedulePanelEvidence("metrics", "/metrics", { marker: 2 });
  store.update((state) => commitRemote(state, snapshot(3)));
  actions.schedulePanelEvidence("metrics", "/metrics", { marker: 3 });

  assert.equal(timers.size, 1);
  const timer = [...timers.values()][0];
  assert.equal(timer.delay, 150);
  timer.callback();
  await current.promise;
  assert.deepEqual(requests, [{ marker: 3, model_revision: 3, request_sequence: 1 }]);
});

test("late evidence cannot replace a newer revision", async () => {
  const pendingEvidence = deferred();
  const store = createEditorStore(createInitialEditorState(snapshot(3)));
  const actions = createEditorActions({
    store,
    client: { postJSON: () => pendingEvidence.promise, getState: async () => snapshot(3) }
  });

  const pending = actions.refreshEvidence("metrics", "/metrics", {});
  store.update((state) => commitRemote(state, snapshot(4)));
  pendingEvidence.resolve({ available: true });

  assert.equal(await pending, false);
  assert.equal(store.getState().request.evidence.metrics.payload, null);
  assert.equal(store.getState().request.evidence.metrics.status, "stale");
  assert.equal(store.getState().request.evidence.metrics.revision, 3);
});

/** @param {number} revision @param {string} inForce */
function snapshotOf(revision, inForce) {
  return { ...snapshot(revision), in_force: inForce };
}

test("evidence asked for before an edit and its undo lands as current", async () => {
  const pendingEvidence = deferred();
  /** @type {Record<string, unknown>[]} */
  const requests = [];
  const store = createEditorStore(createInitialEditorState(snapshotOf(3, "fit-a")));
  const actions = createEditorActions({
    store,
    client: {
      postJSON: (_path, payload) => {
        requests.push(payload);
        return pendingEvidence.promise;
      },
      getState: async () => snapshotOf(5, "fit-a")
    }
  });

  const pending = actions.refreshEvidence("validation", "/report", { report: "validation" });
  store.update((state) => commitRemote(state, snapshotOf(4, "fit-b")));
  store.update((state) => commitRemote(state, snapshotOf(5, "fit-a")));
  pendingEvidence.resolve({
    value: "validation", model_revision: 3, in_force: "fit-a", request_sequence: 1
  });

  assert.equal(await pending, true);
  assert.equal(requests[0].in_force, "fit-a");
  const report = store.getState().request.evidence.validation;
  assert.equal(report.status, "current");
  assert.equal(report.revision, 5);
  assert.equal(/** @type {{value:string}} */ (report.payload).value, "validation");
});

test("evidence for a model no longer in force, or an older request, is still dropped", async () => {
  const responses = [deferred(), deferred(), deferred()];
  const queue = [...responses];
  const store = createEditorStore(createInitialEditorState(snapshotOf(3, "fit-a")));
  const actions = createEditorActions({
    store,
    client: {
      postJSON: () => {
        const response = queue.shift();
        assert.ok(response);
        return response.promise;
      },
      getState: async () => snapshotOf(3, "fit-a")
    }
  });

  // Asked about fit-a, answered after an edit to fit-b that was not undone.
  const edited = actions.refreshEvidence("metrics", "/metrics", {});
  store.update((state) => commitRemote(state, snapshotOf(4, "fit-b")));
  responses[0].resolve({ model_revision: 3, in_force: "fit-a", request_sequence: 1 });
  assert.equal(await edited, false);
  assert.equal(store.getState().request.evidence.metrics.status, "stale");

  // Back on fit-a: two requests, and the older answer arrives last.
  store.update((state) => commitRemote(state, snapshotOf(5, "fit-a")));
  const older = actions.refreshEvidence("metrics", "/metrics", { request: "older" });
  const newer = actions.refreshEvidence("metrics", "/metrics", { request: "newer" });
  responses[2].resolve({ value: "newer", model_revision: 5, in_force: "fit-a", request_sequence: 3 });
  assert.equal(await newer, true);
  responses[1].resolve({ value: "older", model_revision: 5, in_force: "fit-a", request_sequence: 2 });
  assert.equal(await older, false);
  const metrics = store.getState().request.evidence.metrics;
  assert.equal(/** @type {{value:string}} */ (metrics.payload).value, "newer");
});

test("an answer about the model a structural change replaced is dropped", async () => {
  const pendingEvidence = deferred();
  const store = createEditorStore(createInitialEditorState(snapshotOf(3, "fit-a")));
  const actions = createEditorActions({
    store,
    client: { postJSON: () => pendingEvidence.promise, getState: async () => snapshotOf(4, "fit-b") }
  });

  // The summary is asked about fit-a; a Refit installs fit-b's summary, then a change that
  // keeps fit-b moves the revision on, before fit-a's answer arrives.
  const pending = actions.refreshEvidence("summary", "/summary", { source: "in_force" });
  const envelope = { ...transitionEnvelope(4), state: snapshotOf(4, "fit-b") };
  store.update((state) => commitStructuralTransition(state, envelope));
  assert.equal(store.getState().request.evidence.summary.status, "current");
  store.update((state) => commitRemote(state, snapshotOf(5, "fit-b")));
  pendingEvidence.resolve({
    value: "fit-a's coefficients", model_revision: 3, in_force: "fit-a", request_sequence: 1
  });

  assert.equal(await pending, false);
  const summary = store.getState().request.evidence.summary;
  assert.equal(summary.status, "stale");
  assert.strictEqual(summary.payload, envelope.summary);
});

test("only the accepted in-force summary can announce missing statistics", async () => {
  const older = deferred();
  const current = deferred();
  const replies = [older, current];
  const store = createEditorStore(createInitialEditorState(snapshotOf(3, "fit-a")));
  const actions = createEditorActions({
    store,
    client: {
      postJSON: () => {
        const reply = replies.shift();
        assert.ok(reply);
        return reply.promise;
      },
      getState: async () => snapshotOf(4, "fit-b")
    }
  });
  const first = actions.refreshEvidence("summary", "/summary", {});
  store.update((state) => commitRemote(state, snapshotOf(4, "fit-b")));
  const second = actions.refreshEvidence("summary", "/summary", {});
  current.resolve({
    notice: "10 of 30 training rows have no prediction",
    model_revision: 4, in_force: "fit-b", request_sequence: 2
  });
  assert.equal(await second, true);
  older.resolve({
    notice: "2 of 30 training rows have no prediction",
    model_revision: 3, in_force: "fit-a", request_sequence: 1
  });
  assert.equal(await first, false);
  assert.deepEqual(store.getState().request.recovery, {
    message: "10 of 30 training rows have no prediction", retry: null
  });
  assert.equal(store.getState().request.mutation.status, "idle");
});

test("a failure about the model an undo put back is dropped, not shown", async () => {
  const pendingEvidence = deferred();
  const store = createEditorStore(createInitialEditorState(snapshotOf(3, "fit-a")));
  const actions = createEditorActions({
    store,
    client: { postJSON: () => pendingEvidence.promise, getState: async () => snapshotOf(5, "fit-a") }
  });

  // The server checked while the edit was in force; the undo commits before its answer.
  const pending = actions.refreshEvidence("validation", "/report", { report: "validation" });
  store.update((state) => commitRemote(state, snapshotOf(4, "fit-b")));
  store.update((state) => commitRemote(state, snapshotOf(5, "fit-a")));
  pendingEvidence.resolve({
    status: "superseded", model_revision: 3, in_force: "fit-a", request_sequence: 1
  });

  assert.equal(await pending, false);
  const report = store.getState().request.evidence.validation;
  assert.deepEqual([report.status, report.error], ["stale", null]);
});

test("a superseded current evidence request becomes retryable", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(3)));
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async (_path, payload) => ({
        status: "superseded",
        model_revision: payload.model_revision,
        request_sequence: payload.request_sequence
      }),
      getState: async () => snapshot(3)
    }
  });

  assert.equal(await actions.refreshEvidence("metrics", "/metrics", { split: "validation" }), false);
  assert.equal(store.getState().request.evidence.metrics.status, "error");
  assert.match(store.getState().request.evidence.metrics.error || "", /superseded/i);
  assert.deepEqual(store.getState().request.evidence.metrics.retry, {
    path: "/metrics", payload: { split: "validation" }
  });
});

test("only the latest same-revision evidence response is accepted", async () => {
  const firstResponse = deferred();
  const secondResponse = deferred();
  const responses = [firstResponse, secondResponse];
  const store = createEditorStore(createInitialEditorState(snapshot(3)));
  const actions = createEditorActions({
    store,
    client: {
      postJSON: () => {
        const response = responses.shift();
        assert.ok(response);
        return response.promise;
      },
      getState: async () => snapshot(3)
    }
  });

  const first = actions.refreshEvidence("metrics", "/metrics", { request: 1 });
  const second = actions.refreshEvidence("metrics", "/metrics", { request: 2 });
  secondResponse.resolve({ value: "latest", model_revision: 3, request_sequence: 2 });
  assert.equal(await second, true);
  firstResponse.resolve({ value: "old", model_revision: 3, request_sequence: 1 });
  assert.equal(await first, false);
  assert.deepEqual(store.getState().request.evidence.metrics.payload, {
    value: "latest", model_revision: 3, request_sequence: 2
  });
});

test("evidence errors retain payload and can retry from their descriptor", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(5)));
  store.update((state) => ({
    ...state,
    request: {
      ...state.request,
      evidence: {
        ...state.request.evidence,
        metrics: { ...state.request.evidence.metrics, payload: { value: "old" } }
      }
    }
  }));
  let calls = 0;
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async (_path, payload) => {
        calls += 1;
        if (calls === 1) throw new Error("metrics offline");
        return {
          value: "new",
          model_revision: payload.model_revision,
          request_sequence: payload.request_sequence
        };
      },
      getState: async () => snapshot(5)
    }
  });

  assert.equal(await actions.refreshEvidence("metrics", "/metrics", { split: "train" }), false);
  assert.equal(store.getState().request.evidence.metrics.status, "stale");
  assert.deepEqual(store.getState().request.evidence.metrics.payload, { value: "old" });
  assert.equal(store.getState().request.evidence.metrics.error, "metrics offline");
  assert.deepEqual(store.getState().request.evidence.metrics.retry, {
    path: "/metrics", payload: { split: "train" }
  });

  assert.equal(await actions.retryEvidence("metrics"), true);
  assert.equal(store.getState().request.evidence.metrics.status, "current");
  assert.deepEqual(store.getState().request.evidence.metrics.payload, {
    value: "new", model_revision: 5, request_sequence: 2
  });
  assert.equal(store.getState().request.evidence.metrics.retry, null);
});

test("evidence retry descriptors snapshot caller-owned payloads", async () => {
  const pendingResponse = deferred();
  const store = createEditorStore(createInitialEditorState(snapshot(5)));
  /** @type {Record<string, unknown>[]} */
  const requests = [];
  const actions = createEditorActions({
    store,
    client: {
      postJSON: (_path, payload) => {
        requests.push(payload);
        return pendingResponse.promise;
      },
      getState: async () => snapshot(5)
    }
  });
  const payload = { split: "train", options: { weighted: true } };

  const pending = actions.refreshEvidence("metrics", "/metrics", payload);
  payload.split = "test";
  payload.options.weighted = false;
  pendingResponse.reject(new Error("metrics offline"));
  await pending;

  assert.deepEqual(requests[0], {
    split: "train",
    options: { weighted: true },
    model_revision: 5,
    request_sequence: 1
  });
  assert.deepEqual(store.getState().request.evidence.metrics.retry?.payload, {
    split: "train", options: { weighted: true }
  });
});

test("stale evidence failures do not overwrite the newer revision", async () => {
  const pendingEvidence = deferred();
  const store = createEditorStore(createInitialEditorState(snapshot(6)));
  const actions = createEditorActions({
    store,
    client: { postJSON: () => pendingEvidence.promise, getState: async () => snapshot(6) }
  });

  const pending = actions.refreshEvidence("summary", "/summary", {});
  store.update((state) => commitRemote(state, snapshot(7)));
  pendingEvidence.reject(new Error("late failure"));

  assert.equal(await pending, false);
  assert.equal(store.getState().request.evidence.summary.error, null);
  assert.equal(store.getState().request.evidence.summary.status, "stale");
  assert.equal(store.getState().request.evidence.summary.revision, 6);
});

test("non-Error rejections use message properties and safe fallbacks", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(1)));
  let calls = 0;
  const revoked = Proxy.revocable({}, {});
  revoked.revoke();
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => {
        calls += 1;
        if (calls === 1) throw { message: "plain failure" };
        throw revoked.proxy;
      },
      getState: async () => { throw new Error("offline"); }
    }
  });

  const first = await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  assert.equal(first.ok, false);
  if (first.ok) assert.fail("plain rejection unexpectedly succeeded");
  assert.equal(first.error.message, "plain failure");

  actions.dismissRecovery();
  const second = await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  assert.equal(second.ok, false);
  if (second.ok) assert.fail("hostile rejection unexpectedly succeeded");
  assert.equal(second.error.message, "Editor request failed.");
});

test("mutation retry replays its stored descriptor", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(1)));
  let calls = 0;
  /** @type {Array<{path:string, payload:Record<string, unknown>}>} */
  const requests = [];
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async (path, payload) => {
        calls += 1;
        requests.push({ path, payload });
        if (calls === 1) throw new Error("once");
        return snapshot(2);
      },
      getState: async () => { throw new Error("offline"); }
    }
  });

  const payload = { operation: "shift_up" };
  await actions.executeStateMutation({ name: "shift", path: "/op", payload });
  assert.equal(store.getState().request.mutation.status, "error");

  assert.equal((await actions.retryMutation()).ok, true);
  assert.equal(store.getState().remote.snapshot?.model_revision, 2);
  assert.equal(store.getState().request.recovery, null);
  assert.deepEqual(requests, [
    { path: "/op", payload },
    { path: "/op", payload }
  ]);
});

test("dismiss and missing retries are deterministic", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(1)));
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw new Error("offline"); },
      getState: async () => { throw new Error("offline"); }
    }
  });

  const missingMutation = await actions.retryMutation();
  assert.equal(missingMutation.ok, false);
  if (missingMutation.ok) assert.fail("missing retry unexpectedly succeeded");
  assert.equal(missingMutation.skipped, true);
  assert.match(missingMutation.error.message, /No failed/);
  assert.equal(await actions.retryEvidence("validation"), false);

  await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  assert.equal(store.getState().request.mutation.status, "error");
  actions.dismissRecovery();
  assert.equal(store.getState().request.recovery, null);
  assert.deepEqual(store.getState().request.mutation, {
    status: "idle", operation: null, error: null
  });
});

test("action module exposes only the controller factory, paint helper, and exact methods", () => {
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  const actions = createEditorActions({
    store,
    client: { postJSON: async () => snapshot(0), getState: async () => snapshot(0) }
  });

  assert.deepEqual(Object.keys(actionsModule).sort(), ["createEditorActions", "nextPaint"]);
  assert.deepEqual(Object.keys(actions).sort(), [
    "askOnOpen",
    "askShownOnOpen",
    "askVisibleReports",
    "dismissRecovery",
    "executeStateMutation",
    "executeStructuralMutation",
    "holdEditor",
    "initialize",
    "lapseReports",
    "moveSubject",
    "patchView",
    "refreshEvidence",
    "refreshFromPython",
    "refreshFromPythonWhenIdle",
    "retryEvidence",
    "retryMutation",
    "schedulePanelEvidence",
    "scheduleReports",
    "setActiveTerm",
    "setSelection",
    "settleJob",
    "showNotice",
    "takeGraphChoice"
  ]);
});

test("refreshFromPython commits an equal-revision snapshot and re-requests visible evidence", async () => {
  const opened = snapshot(3);
  const store = createEditorStore(createInitialEditorState(opened));
  const refreshed = snapshot(3);
  refreshed.selection.age = [];
  refreshed.undo_redo = { undo: "collapse A + B in age", redo: null };
  /** @type {unknown[]} */
  const scheduled = [];
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw new Error("refresh must not post"); },
      getState: async () => refreshed
    },
    scheduleVisibleEvidence: (revision, options) => { scheduled.push([revision, options]); }
  });

  const result = await actions.refreshFromPython();

  assert.equal(result.ok, true);
  assert.strictEqual(store.getState().remote.snapshot, refreshed);
  assert.deepEqual(selectCurrentSelection(store.getState()), []);
  assert.deepEqual(scheduled, [[3, { immediate: true }]]);
});

test("reports are asked one at a time, in the order given", async () => {
  /** @type {string[]} */
  const sent = [];
  /** @type {{body:Record<string, unknown>, reply:ReturnType<typeof deferred>}[]} */
  const held = [];
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  const actions = createEditorActions({
    store,
    client: {
      postJSON: (path, body) => {
        assert.equal(path, "/report");
        sent.push(String(body.report));
        const reply = deferred();
        held.push({ body, reply });
        return reply.promise;
      },
      getState: async () => snapshot(0)
    }
  });
  /** @param {number} i */
  const answer = async (i) => {
    const { body, reply } = held[i];
    reply.resolve({
      report: body.report, model_revision: 0, request_sequence: body.request_sequence
    });
    await settled();
  };

  actions.scheduleReports(["validation", "cv", "diagnose"], { immediate: true });
  assert.deepEqual(sent, ["validation"]);
  await answer(0);
  assert.deepEqual(sent, ["validation", "cv"]);
  actions.scheduleReports(["cv", "final"], { immediate: true });
  await answer(1);
  assert.deepEqual(sent, ["validation", "cv", "diagnose"]);
  await answer(2);
  assert.deepEqual(sent, ["validation", "cv", "diagnose", "final"]);
});

test("a report asked before a job settled is asked again once its answer lands", async () => {
  /** @type {string[]} */
  const sent = [];
  /** @type {{body:Record<string, unknown>, reply:ReturnType<typeof deferred>}[]} */
  const held = [];
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  const actions = createEditorActions({
    store,
    client: {
      postJSON: (_path, body) => {
        sent.push(String(body.report));
        const reply = deferred();
        held.push({ body, reply });
        return reply.promise;
      },
      getState: async () => snapshot(0)
    }
  });

  actions.scheduleReports(["cv"], { immediate: true });
  assert.deepEqual(sent, ["cv"]);
  // The job settles while that request is held: its reports lapse and the open one is asked.
  actions.lapseReports(["cv", "final", "diagnose"]);
  actions.scheduleReports(["cv"], { immediate: true });
  const { body, reply } = held[0];
  reply.resolve({ report: "cv", model_revision: 0, request_sequence: body.request_sequence });
  await settled();

  assert.deepEqual(sent, ["cv", "cv"]);
});

/**
 * A client whose `/report` replies are held until answered, in the order sent.
 * @param {()=>Promise<unknown>} getState
 */
function heldReportClient(getState) {
  /** @type {string[]} */
  const sent = [];
  /** @type {{body:Record<string, unknown>, reply:ReturnType<typeof deferred>}[]} */
  const held = [];
  const client = {
    /** @param {string} _path @param {Record<string, unknown>} body */
    postJSON: (_path, body) => {
      sent.push(String(body.report));
      const reply = deferred();
      held.push({ body, reply });
      return reply.promise;
    },
    getState
  };
  /** @param {number} i @param {number} revision */
  const answer = async (i, revision) => {
    const { body, reply } = held[i];
    reply.resolve({
      report: body.report, model_revision: revision, request_sequence: body.request_sequence
    });
    await settled();
  };
  return { sent, held, client, answer };
}

test("Retry of a report waits its turn behind the report in flight", async () => {
  const { sent, held, client, answer } = heldReportClient(async () => snapshot(0));
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  const actions = createEditorActions({ store, client });
  actions.scheduleReports(["cv"], { immediate: true });
  held[0].reply.reject(new Error("offline"));
  await settled();
  assert.equal(store.getState().request.evidence.cv.status, "error");

  actions.scheduleReports(["validation"], { immediate: true });
  const retried = actions.retryEvidence("cv");
  assert.deepEqual(sent, ["cv", "validation"]);
  await answer(1, 0);
  assert.deepEqual(sent, ["cv", "validation", "cv"]);
  await answer(2, 0);
  assert.equal(await retried, true);
  assert.equal(store.getState().request.evidence.cv.status, "current");
});

test("a check whose request got no answer says so; one the server refused keeps its sentence", async () => {
  /** @param {Error} error @param {'check_ae'|'validation'} panel */
  const failedWith = async (error, panel) => {
    const { held, client } = heldReportClient(async () => snapshot(0));
    const store = createEditorStore(createInitialEditorState(snapshot(0)));
    const actions = createEditorActions({ store, client });
    actions.scheduleReports([panel], { immediate: true });
    held[0].reply.reject(error);
    await settled();
    return store.getState().request.evidence[panel].error;
  };
  const gone = () => new TypeError("Failed to fetch");
  assert.equal(await failedWith(gone(), "check_ae"), CHECK_UNANSWERED);
  // A gateway that found no server replies in its place.
  assert.equal(await failedWith(Object.assign(new Error("Bad Gateway"), { status: 502 }), "check_ae"), CHECK_UNANSWERED);
  const refused = Object.assign(new Error("internal editor error"), { status: 500 });
  assert.equal(await failedWith(refused, "check_ae"), "internal editor error");
  assert.equal(await failedWith(gone(), "validation"), "Failed to fetch");
});

test("the overview asks its reports and then each offered check, never two at once", async () => {
  const { sent, client, answer } = heldReportClient(async () => snapshot(0));
  let inFlight = 0;
  let most = 0;
  const counted = {
    ...client,
    /** @param {string} path @param {Record<string, unknown>} body */
    postJSON: (path, body) => {
      inFlight += 1;
      most = Math.max(most, inFlight);
      return client.postJSON(path, body).finally(() => { inFlight -= 1; });
    }
  };
  const timers = manualTimers();
  const store = createEditorStore(createInitialEditorState({ ...snapshot(0), checks: [...CHECK_REPORTS] }));
  const actions = createEditorActions({
    store, client: counted, setTimer: timers.setTimer, clearTimer: timers.clearTimer
  });

  actions.patchView({ activeView: "assess" });
  timers.fire();
  for (let i = 0; i < 9; i += 1) {
    assert.equal(sent.length, i + 1);
    await answer(i, 0);
  }
  assert.deepEqual(sent, ["validation", "cv", "diagnose", "check_ae", "check_mean", "check_pit", "check_residuals", "check_calibration", "check_qq"]);
  assert.equal(most, 1);
  for (const name of CHECK_REPORTS) assert.equal(store.getState().request.evidence[name].status, "current");
});

test("Retry of a check waits its turn behind the check in flight", async () => {
  const { sent, held, client, answer } = heldReportClient(async () => snapshot(0));
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  const actions = createEditorActions({ store, client });
  actions.scheduleReports(["check_qq"], { immediate: true });
  held[0].reply.reject(new Error("offline"));
  await settled();
  assert.equal(store.getState().request.evidence.check_qq.status, "error");

  actions.scheduleReports(["check_pit"], { immediate: true });
  const retried = actions.retryEvidence("check_qq");
  assert.deepEqual(sent, ["check_qq", "check_pit"]);
  await answer(1, 0);
  assert.deepEqual(sent, ["check_qq", "check_pit", "check_qq"]);
  await answer(2, 0);
  assert.equal(await retried, true);
});

test("a check asked by refreshEvidence or schedulePanelEvidence waits its turn behind the check in flight", async () => {
  const { sent, client, answer } = heldReportClient(async () => snapshot(0));
  let inFlight = 0;
  let most = 0;
  const counted = {
    ...client,
    /** @param {string} path @param {Record<string, unknown>} body */
    postJSON: (path, body) => {
      inFlight += 1;
      most = Math.max(most, inFlight);
      return client.postJSON(path, body).finally(() => { inFlight -= 1; });
    }
  };
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  const actions = createEditorActions({ store, client: counted });

  actions.scheduleReports(["check_pit"], { immediate: true });
  const refreshed = actions.refreshEvidence("check_qq", "/report", { report: "check_qq" });
  actions.schedulePanelEvidence("check_ae", "/report", { report: "check_ae" }, { immediate: true });
  assert.deepEqual(sent, ["check_pit"]);
  await answer(0, 0);
  assert.deepEqual(sent, ["check_pit", "check_qq"]);
  await answer(1, 0);
  assert.equal(await refreshed, true);
  assert.deepEqual(sent, ["check_pit", "check_qq", "check_ae"]);
  await answer(2, 0);

  assert.equal(most, 1);
  for (const name of /** @type {const} */ (["check_pit", "check_qq", "check_ae"])) {
    assert.equal(store.getState().request.evidence[name].status, "current");
  }
});

test("a refresh queued behind its check's older request is answered by its own turn", async () => {
  const { sent, client, answer } = heldReportClient(async () => snapshot(1));
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  const actions = createEditorActions({ store, client });
  actions.scheduleReports(["check_qq"], { immediate: true });
  store.update((state) => commitRemote(state, snapshot(1)));
  /** @type {boolean|null} */
  let answered = null;
  const refreshed = actions.refreshEvidence("check_qq", "/report", { report: "check_qq" })
    .then((value) => { answered = value; });

  // Revision 0's request ends, and is no answer for revision 1: its caller still waits.
  await answer(0, 0);
  assert.equal(answered, null);
  assert.deepEqual(sent, ["check_qq", "check_qq"]);
  await answer(1, 1);
  await refreshed;
  assert.equal(answered, true);
});

/** Timers that keep each delay asked for, fired by hand. */
function delayedTimers() {
  /** @type {Set<{callback:()=>void, delay:number}>} */
  const timers = new Set();
  /** @type {number[]} */
  const delays = [];
  return {
    /** @param {()=>void} callback @param {number} delay */
    setTimer: (callback, delay) => {
      const timer = { callback, delay };
      timers.add(timer);
      delays.push(delay);
      return timer;
    },
    /** @param {{callback:()=>void, delay:number}} timer */
    clearTimer: (timer) => { timers.delete(timer); },
    fire: () => {
      const due = [...timers];
      timers.clear();
      for (const timer of due) timer.callback();
    },
    delays
  };
}

/**
 * A page showing the Q-Q check, whose replies are held, its timers fired by hand.
 * @param {AppView} [view]
 */
function lanePage(view = "check_qq") {
  const reports = heldReportClient(async () => snapshot(0));
  const timers = delayedTimers();
  const store = createEditorStore(createInitialEditorState({ ...snapshot(0), checks: [...CHECK_REPORTS] }));
  const actions = createEditorActions({
    store, client: reports.client, setTimer: timers.setTimer, clearTimer: timers.clearTimer
  });
  actions.patchView({ activeView: view });
  timers.fire();
  timers.delays.length = 0;
  /** The check lane gave request `i`'s place to another window's check. @param {number} i */
  const displace = async (i) => {
    const { body, reply } = reports.held[i];
    reply.resolve({ status: "displaced", model_revision: 0, request_sequence: body.request_sequence, in_force: null });
    await settled();
  };
  return { ...reports, timers, store, actions, displace };
}

test("a check the lane displaced for another window's is asked again, not left on Retry", async () => {
  const { sent, timers, store, displace, answer } = lanePage();
  assert.deepEqual(sent, ["check_qq"]);
  await displace(0);
  const waiting = store.getState().request.evidence.check_qq;
  assert.equal(waiting.status, "updating");
  assert.equal(waiting.error, null);
  assert.deepEqual(timers.delays, [150]);
  timers.fire();
  assert.deepEqual(sent, ["check_qq", "check_qq"]);
  await answer(1, 0);
  assert.equal(store.getState().request.evidence.check_qq.status, "current");
});

test("a check displaced again and again waits longer each time, and then stops on Retry", async () => {
  const { sent, held, timers, store, displace } = lanePage();
  for (let i = 0; i < 10; i += 1) {
    await displace(i);
    timers.fire();
  }
  assert.deepEqual(timers.delays, [150, 300, 600, 1200, 2400, 4800, 4800, 4800, 4800, 4800]);
  assert.equal(sent.length, 11);
  await displace(10);
  assert.equal(held.length, 11);
  const stopped = store.getState().request.evidence.check_qq;
  assert.equal(stopped.status, "error");
  assert.match(stopped.error ?? "", /Retry/);
});

test("a displaced check the page stopped showing is asked when it is shown again", async () => {
  const { sent, timers, store, actions, displace, answer } = lanePage();
  await displace(0);
  actions.patchView({ activeView: "editor" });
  timers.fire();
  assert.deepEqual(sent, ["check_qq"]);
  const left = store.getState().request.evidence.check_qq;
  assert.equal(left.status, "stale");
  assert.equal(left.error, null);
  assert.equal(selectReportNeedsAsk(store.getState(), "check_qq"), true);
  // A failure is asked again only by Retry; a check left this way is asked when it is shown.
  actions.patchView({ activeView: "check_qq" });
  actions.scheduleReports(["check_qq"], { immediate: true });
  assert.deepEqual(sent, ["check_qq", "check_qq"]);
  await answer(1, 0);
  assert.equal(store.getState().request.evidence.check_qq.status, "current");
});

test("a displaced check whose model moved on is asked once, for the new model", async () => {
  const { sent, held, timers, store, displace, answer } = lanePage();
  await displace(0);
  store.update((state) => commitRemote(state, { ...snapshot(1), checks: [...CHECK_REPORTS] }));
  // The requeue finds another model and leaves; the new model's turn asks after its debounce.
  timers.fire();
  timers.fire();
  assert.deepEqual(sent, ["check_qq", "check_qq"]);
  assert.equal(held[1].body.model_revision, 1);
  await answer(1, 1);
  timers.fire();
  assert.deepEqual(sent, ["check_qq", "check_qq"]);
  assert.equal(store.getState().request.evidence.check_qq.status, "current");
});

/** Revision 0 again, now waiting for a staged change: the model and the one in force are the same. */
function pendingSnapshot() {
  return { ...snapshot(0), checks: [...CHECK_REPORTS], pending: [{ id: "step-1" }] };
}

test("a displaced check still shown is asked again after a staged change at the same model", async () => {
  const { sent, held, timers, store, displace, answer } = lanePage();
  store.update((state) => commitRemote(state, /** @type {any} */ (pendingSnapshot())));
  await displace(0);
  // It waits out the lane's back-off, as a displaced check does, and then asks for the model in force.
  assert.equal(store.getState().request.evidence.check_qq.status, "updating");
  assert.deepEqual(sent, ["check_qq"]);
  assert.deepEqual(timers.delays, [150]);
  timers.fire();
  assert.deepEqual(sent, ["check_qq", "check_qq"]);
  assert.equal(held[1].body.model_revision, 0);
  await answer(1, 0);
  assert.equal(store.getState().request.evidence.check_qq.status, "current");
});

test("a displaced check hidden after a staged change is deferred, and asked when shown again", async () => {
  const { sent, timers, store, actions, displace, answer } = lanePage();
  store.update((state) => commitRemote(state, /** @type {any} */ (pendingSnapshot())));
  actions.patchView({ activeView: "editor" });
  await displace(0);
  timers.fire();
  const left = store.getState().request.evidence.check_qq;
  assert.equal(left.status, "stale");
  assert.equal(left.error, null);
  assert.equal(selectReportNeedsAsk(store.getState(), "check_qq"), true);
  actions.patchView({ activeView: "check_qq" });
  actions.scheduleReports(["check_qq"], { immediate: true });
  assert.deepEqual(sent, ["check_qq", "check_qq"]);
  await answer(1, 0);
  assert.equal(store.getState().request.evidence.check_qq.status, "current");
});

test("a check request that fails still waits for Retry, and the lane's displacement does not", async () => {
  const { sent, held, timers, store } = lanePage();
  held[0].reply.reject(new Error("offline"));
  await settled();
  timers.fire();
  assert.deepEqual(sent, ["check_qq"]);
  assert.equal(store.getState().request.evidence.check_qq.status, "error");
});

test("a check refreshed before the first snapshot answers false at once and sends nothing", async () => {
  const { sent, client } = heldReportClient(async () => snapshot(0));
  const store = createEditorStore(createInitialEditorState());
  const actions = createEditorActions({ store, client });

  assert.equal(await actions.refreshEvidence("check_qq", "/report", { report: "check_qq" }), false);
  assert.deepEqual(sent, []);
});

test("an older snapshot from Refresh from Python leaves the newer model's reports alone", async () => {
  const older = { ...snapshot(3), state_generation: 1 };
  const newer = { ...snapshot(4), state_generation: 2 };
  const reread = deferred();
  const { sent, client, answer } = heldReportClient(() => reread.promise);
  const store = createEditorStore(createInitialEditorState(older));
  const actions = createEditorActions({ store, client });

  const refreshing = actions.refreshFromPython();
  // Undo commits revision 4 and asks for its open report before the re-read answers.
  store.update((state) => commitRemote(state, newer));
  actions.scheduleReports(["cv"], { immediate: true });
  reread.resolve(older);
  await refreshing;
  assert.strictEqual(store.getState().remote.snapshot, newer);
  await answer(0, 4);

  assert.deepEqual(sent, ["cv"]);
  assert.equal(store.getState().request.evidence.cv.status, "current");
});

test("a report opened before the first snapshot is asked once it lands", async () => {
  const initial = deferred();
  const { sent, client } = heldReportClient(() => initial.promise);
  const store = createEditorStore(createInitialEditorState());
  const actions = createEditorActions({ store, client });

  const loading = actions.initialize();
  actions.scheduleReports(["cv"], { immediate: true });
  assert.deepEqual(sent, []);
  initial.resolve(snapshot(0));
  await loading;

  assert.deepEqual(sent, ["cv"]);
});

test("a Final fit re-read that is taken asks for the open report once, though the selection moved", async () => {
  const reread = deferred();
  const { sent, client, answer } = heldReportClient(() => reread.promise);
  const reportsOnly = {
    ...client,
    /** @param {string} path @param {Record<string, unknown>} body */
    postJSON: (path, body) => (path === "/report" ? client.postJSON(path, body) : Promise.resolve({}))
  };
  const opened = snapshot(0);
  opened.terms.age = { ...termPayload(), x: [1, 2], y: [1, 1], original_y: [1, 1], n_points: 2 };
  const store = createEditorStore(patchViewState(createInitialEditorState(opened), { activeView: "cv" }));
  /** @type {ReturnType<typeof createEditorActions>} */
  let actions;
  actions = createEditorActions({
    store,
    client: reportsOnly,
    // The page's scheduler: the open report is Cross-validation.
    scheduleVisibleEvidence: (_revision, options) => actions.scheduleReports(["cv"], options),
    setTimer: () => 0,
    clearTimer: () => {}
  });

  const settling = actions.settleJob("final_fit", ["cv", "final", "diagnose"]);
  // The analyst moves the selection while the re-read is held, so the page keeps its view.
  actions.setSelection("age", [1]);
  const python = snapshot(0);
  python.terms.age = opened.terms.age;
  reread.resolve(python);
  await settled();
  assert.deepEqual(sent, ["cv"]);
  // The page holds a copy that keeps its selection, not the object Python sent.
  assert.notStrictEqual(store.getState().remote.snapshot, python);
  assert.deepEqual(store.getState().remote.snapshot?.selection.age, [1]);
  await answer(0, 0);
  await settling;

  assert.deepEqual(sent, ["cv"]);
  assert.equal(store.getState().request.evidence.cv.status, "current");
});

test("a Run CV that settles lapses its reports and asks for the open one", async () => {
  // The re-read shows the job's published result.
  const { sent, client, answer } = heldReportClient(async () => ({ ...snapshot(0), results_generation: 1 }));
  const retry = { path: "/report", payload: { report: "cv" } };
  let state = patchViewState(createInitialEditorState(snapshot(0)), { activeView: "cv" });
  state = completeEvidence(beginEvidence(state, "cv", 0, 1, retry), "cv", 0, 1, { report: "cv" });
  state = { ...state, request: { ...state.request, nextSequence: 2 } };
  const store = createEditorStore(state);
  /** @type {ReturnType<typeof createEditorActions>} */
  let actions;
  actions = createEditorActions({
    store,
    client,
    // The page's scheduler: the open report is Cross-validation.
    scheduleVisibleEvidence: (_revision, options) => actions.scheduleReports(["cv"], options)
  });

  const settling = actions.settleJob("cv", ["cv", "final", "diagnose"]);
  await settled();
  assert.deepEqual(sent, ["cv"]);
  await answer(0, 0);
  await settling;
  assert.equal(store.getState().request.evidence.cv.status, "current");
});

test("Refresh from Python lapses the job reports only when a job's result moved", async () => {
  let state = createInitialEditorState({ ...snapshot(3), results_generation: 4 });
  for (const [sequence, report] of /** @type {ReportName[]} */ (["validation", "cv"]).entries()) {
    const retry = { path: "/report", payload: { report } };
    state = beginEvidence(state, report, 3, sequence + 1, retry);
    state = completeEvidence(state, report, 3, sequence + 1, { report });
  }
  const read = [{ ...snapshot(3), results_generation: 4 }, { ...snapshot(3), results_generation: 5 }];
  const store = createEditorStore(state);
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw new Error("refresh must not post"); },
      getState: async () => read.shift()
    }
  });
  /** @returns {string[]} */
  const statuses = () => /** @type {ReportName[]} */ (["validation", "cv"]).map((name) => store.getState().request.evidence[name].status);

  // The session is as this page holds it: every report stays.
  await actions.refreshFromPython();
  assert.deepEqual(statuses(), ["current", "current"]);
  // A job published a result meanwhile: its reports lapse, and Validation stays.
  await actions.refreshFromPython();
  assert.deepEqual(statuses(), ["current", "stale"]);
});

test("refreshFromPython is skipped while a mutation is running", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(3)));
  store.update((state) => ({
    ...state,
    request: {
      ...state.request,
      mutation: { status: "running", operation: "shift", error: null, blocking: false }
    }
  }));
  let stateCalls = 0;
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => ({}),
      getState: async () => { stateCalls += 1; return snapshot(3); }
    }
  });

  const result = await actions.refreshFromPython();

  assert.equal(result.ok, false);
  if (result.ok) assert.fail("refresh ran during a mutation");
  assert.equal(result.skipped, true);
  assert.equal(stateCalls, 0);
});

test("refreshFromPythonWhenIdle waits for a running mutation, then refreshes", async () => {
  // A Final fit that publishes while a staging request runs is missing from
  // that request's snapshot, and a plain refresh is skipped while it runs.
  const store = createEditorStore(createInitialEditorState(snapshot(3)));
  store.update((state) => ({
    ...state,
    request: {
      ...state.request,
      mutation: { status: "running", operation: "stage", error: null, blocking: false }
    }
  }));
  const published = snapshot(3);
  let stateCalls = 0;
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => ({}),
      getState: async () => { stateCalls += 1; return published; }
    }
  });

  const pending = actions.refreshFromPythonWhenIdle();
  await Promise.resolve();
  assert.equal(stateCalls, 0);
  store.update((state) => ({
    ...state,
    request: { ...state.request, mutation: { status: "idle", operation: null, error: null } }
  }));
  const result = await pending;

  assert.equal(result.ok, true);
  assert.equal(stateCalls, 1);
  assert.strictEqual(store.getState().remote.snapshot, published);
});

test("refreshFromPython leaves state unchanged on a malformed snapshot", async () => {
  const opened = snapshot(3);
  const store = createEditorStore(createInitialEditorState(opened));
  const before = store.getState();
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => ({}),
      getState: async () => ({ model_revision: 3, terms: {} })
    },
    scheduleVisibleEvidence: () => { throw new Error("nothing to schedule"); }
  });

  const result = await actions.refreshFromPython();

  assert.equal(result.ok, false);
  if (result.ok) assert.fail("malformed snapshot unexpectedly refreshed");
  assert.match(result.error.message, /cannot read/);
  assert.strictEqual(store.getState(), before);
});

test("a staged change runs without blocking the page and, at an unchanged revision, asks for no evidence", async () => {
  const envelope = transitionEnvelope(2);
  envelope.state.pending = [{
    id: "a1b2c3d",
    operation: "collapse",
    term: "age",
    label: "Collapse 1 + 2",
    params: { levels: ["1", "2"] },
    note: null,
    time: 1
  }];
  const store = createEditorStore(createInitialEditorState(snapshot(2)));
  /** @type {boolean|undefined} */
  let blockingSeen;
  /** @type {number[]} */
  const scheduled = [];
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async (path, payload) => {
        blockingSeen = store.getState().request.mutation.blocking;
        assert.equal(path, "/stage");
        assert.deepEqual(payload, {
          operation: "collapse", term: "age", params: { levels: ["1", "2"] }
        });
        return envelope;
      },
      getState: async () => { throw new Error("success must not recover through /state"); }
    },
    waitForPaint: async () => {},
    scheduleVisibleEvidence: (revision) => { scheduled.push(revision); }
  });

  const result = await actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } },
    blocking: false
  });

  assert.deepEqual(result, { ok: true, envelope });
  assert.equal(blockingSeen, false);
  assert.strictEqual(store.getState().remote.snapshot, envelope.state);
  assert.equal(store.getState().request.mutation.status, "idle");
  assert.deepEqual(scheduled, []);
});

test("a report opened while a staged change is answered is asked again, not left loading", async () => {
  /** @param {string} id @returns {PendingStep} */
  const step = (id) => ({
    id, operation: "collapse", term: "age", label: "Collapse", params: {}, note: null, time: 0
  });
  // Refit is staged: one change waits.
  const opened = snapshot(2);
  opened.pending = [step("a1b2c3d")];
  const envelope = transitionEnvelope(2);
  envelope.state.pending = [step("a1b2c3d"), step("e4f5a6b")];
  const stage = deferred();
  const { sent, client, answer } = heldReportClient(async () => envelope.state);
  // Assess is open on Validation.
  const store = createEditorStore(patchViewState(createInitialEditorState(opened), { activeView: "validation" }));
  /** @type {ReturnType<typeof createEditorActions>} */
  let actions;
  actions = createEditorActions({
    store,
    client: {
      ...client,
      /** @param {string} path @param {Record<string, unknown>} body */
      postJSON: (path, body) => (path === "/stage" ? stage.promise : client.postJSON(path, body))
    },
    waitForPaint: async () => {},
    // The page's scheduler: the open report is Validation.
    scheduleVisibleEvidence: (_revision, options) => actions.scheduleReports(
      /** @type {ReportName[]} */ (["validation"]).filter(
        (panel) => !options?.onlyStale || selectReportNeedsAsk(store.getState(), panel)
      ),
      options
    )
  });

  // Collapse, then open Assess while /stage is still answering.
  const staging = actions.executeStructuralMutation({
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "age", params: { levels: ["1", "2"] } },
    blocking: false
  });
  await settled();
  actions.scheduleReports(["validation"], { immediate: true });
  assert.deepEqual(sent, ["validation"]);
  stage.resolve(envelope);
  assert.equal((await staging).ok, true);
  await settled();
  // The waiting list moved under the request in flight, so its answer is dropped.
  await answer(0, 2);
  assert.deepEqual(sent, ["validation", "validation"]);
  await answer(1, 2);

  const validation = store.getState().request.evidence.validation;
  assert.equal(validation.status, "current");
  assert.notEqual(validation.payload, null);
});

test("a refused structural request shows Python's fixed sentence, not an uncertain outcome", async () => {
  const refusal = "The refit was refused. Undo the last waiting change and try again.";
  const store = createEditorStore(createInitialEditorState(snapshot(4)));
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw Object.assign(new Error(refusal), { status: 400 }); },
      getState: async () => snapshot(4)
    },
    waitForPaint: async () => {}
  });

  const result = await actions.executeStructuralMutation({
    name: "refit 2 waiting changes",
    path: "/refit_pending",
    payload: {}
  });

  assert.equal(result.ok, false);
  assert.equal(store.getState().request.recovery?.message, refusal);
  assert.equal(store.getState().request.recovery?.retry, null);
  assert.equal(store.getState().remote.snapshot?.model_revision, 4);
});

test("a Refit still running is asked after, with every other change held, until it lands or is stopped", async () => {
  /** @param {number} place @param {Record<string, unknown>} [its] */
  const at = (place, its = {}) => ({
    job: { job_id: "refit-1", kind: "refit", status: "running", progress: [{ place, places: 28 }], ...its }
  });
  for (const [last, revision] of /** @type {const} */ ([[transitionEnvelope(), 7], [at(2, { cancel_requested: true }), 4]])) {
    const answers = [at(1), new TypeError("Failed to fetch"), at(2), last];
    /** @type {unknown[]} */
    const asked = [];
    let held = 0;
    const store = createEditorStore(createInitialEditorState(snapshot(4)));
    const actions = createEditorActions({
      store,
      client: {
        postJSON: async (_path, payload) => {
          asked.push([payload.job_id, store.getState().request.mutation.job?.progress[0].place]);
          await actions.executeStateMutation({ name: "undo", path: "/op", payload: {} });
          const answer = answers.shift();
          if (answer instanceof Error) throw answer;
          return answer;
        },
        getState: async () => snapshot(4)
      },
      onHeld: () => { held += 1; },
      setTimer: (callback) => { callback(); },
      waitForPaint: async () => {}
    });

    const result = await actions.executeStructuralMutation({
      name: "refit 1 waiting change", path: "/refit_pending", payload: {}, blocking: false
    });

    assert.equal(result.ok, revision === 7);
    // The network lost the second, which was asked again.
    assert.deepEqual(asked, [[undefined, undefined], ["refit-1", 1], ["refit-1", 1], ["refit-1", 2]]);
    assert.equal(held, 4, "no Undo was sent, and the page said so");
    const { remote, request } = store.getState();
    assert.equal(remote.snapshot?.model_revision, revision);
    assert.deepEqual(request.mutation, { status: "idle", operation: null, error: null });
    assert.equal(request.recovery, null);
  }
});

test("a Run CV result a note's answer brings first is asked for, never left at the old score", async () => {
  // Python's state and its Cross-validation score, which a finished Run CV moves.
  const python = { results: 0, score: 10 };
  const state = () => ({ ...snapshot(0), results_generation: python.results });
  /** @type {string[]} */
  const sent = [];
  const store = createEditorStore(patchViewState(createInitialEditorState(state()), { activeView: "cv" }));
  /** @type {ReturnType<typeof createEditorActions>} */
  let actions;
  actions = createEditorActions({
    store,
    client: {
      /** @param {string} path @param {Record<string, unknown>} body */
      postJSON: async (path, body) => {
        sent.push(path === "/report" ? String(body.report) : path);
        if (path === "/note") return { ok: true, state: state() };
        return { report: "cv", model_revision: 0, request_sequence: body.request_sequence, score: python.score };
      },
      getState: async () => state()
    },
    // The page's scheduler: the open report is Cross-validation.
    scheduleVisibleEvidence: (_revision, options) => actions.scheduleReports(
      /** @type {ReportName[]} */ (["cv"]).filter(
        (panel) => !options?.onlyStale || selectReportNeedsAsk(store.getState(), panel)
      ),
      options
    )
  });
  const cv = () => store.getState().request.evidence.cv;
  const cvScore = () => /** @type {{score: number}} */ (cv().payload).score;
  actions.scheduleReports(["cv"], { immediate: true });
  await settled();
  assert.deepEqual([cv().status, cvScore()], ["current", 10]);

  // Run CV publishes, and a note's answer carries the new state before the poll sees the end.
  python.results += 1;
  python.score = 20;
  const noted = await actions.executeStateMutation({
    name: "note", path: "/note", payload: { id: "a1b2c3d", note: "Thin exposure" }
  });
  assert.equal(noted.ok, true);
  await settled();
  await actions.settleJob("cv", ["cv", "final", "diagnose"]);
  await settled();
  await actions.refreshFromPython();
  await settled();

  assert.deepEqual([cv().status, cvScore()], ["current", 20]);
  assert.deepEqual(sent, ["cv", "/note", "cv"]);
});

test("a report a failed note's recovery superseded is asked again, not left loading", async () => {
  // Another view ran and cancelled a Run CV this page never saw: only the count moved.
  const recovered = { ...snapshot(0), results_generation: 1 };
  const { sent, client, answer } = heldReportClient(async () => recovered);
  const store = createEditorStore(patchViewState(createInitialEditorState(snapshot(0)), { activeView: "cv" }));
  const actions = createEditorActions({
    store,
    client: {
      ...client,
      /** @param {string} path @param {Record<string, unknown>} body */
      postJSON: (path, body) => (path === "/note"
        ? Promise.reject(new Error("The note was not saved."))
        : client.postJSON(path, body))
    }
  });

  actions.scheduleReports(["cv"], { immediate: true });
  assert.deepEqual(sent, ["cv"]);
  const noted = await actions.executeStateMutation({
    name: "note", path: "/note", payload: { id: "a1b2c3d", note: "Thin exposure" }
  });
  assert.equal(noted.ok, false);
  assert.strictEqual(store.getState().remote.snapshot, recovered);
  // The answer to the superseded request lands last and is dropped; the report is asked again.
  await answer(0, 0);
  assert.deepEqual(sent, ["cv", "cv"]);
  await answer(1, 0);

  assert.equal(store.getState().request.evidence.cv.status, "current");
});

/**
 * A page open on Cross-validation, its report current, with Python's answers held and the
 * report debounce run by hand.
 */
function openCrossValidation() {
  const { sent, held, client, answer } = heldReportClient(async () => snapshot(0));
  const timers = manualTimers();
  const retry = { path: "/report", payload: { report: "cv" } };
  let state = patchViewState(createInitialEditorState(snapshot(0)), { activeView: "cv" });
  state = completeEvidence(beginEvidence(state, "cv", 0, 1, retry), "cv", 0, 1, { report: "cv" });
  state = { ...state, request: { ...state.request, nextSequence: 2 } };
  const store = createEditorStore(state);
  const actions = createEditorActions({ store, client, ...timers });
  return { sent, held, answer, timers, store, actions };
}

test("a report the page shows, left stale with nothing asked, is asked exactly once", async () => {
  const { sent, answer, timers, store, actions } = openCrossValidation();
  const otherView = snapshot(1);
  store.update((state) => commitRemote(state, otherView));
  assert.equal(store.getState().request.evidence.cv.status, "stale");
  // Every later change finds it queued, then asked, and adds nothing.
  actions.patchView({ inspectorOpen: true });
  actions.patchView({ inspectorOpen: false });
  timers.fire();
  await settled();
  actions.patchView({ inspectorOpen: true });
  timers.fire();
  assert.deepEqual(sent, ["cv"]);
  await answer(0, 1);
  timers.fire();
  await settled();

  assert.deepEqual(sent, ["cv"]);
  assert.equal(store.getState().request.evidence.cv.status, "current");
  // Lapsed again at the key it was asked at, it is not asked again by itself.
  actions.lapseReports(["cv"]);
  timers.fire();
  await settled();
  assert.deepEqual(sent, ["cv"]);
});

test("a report whose request failed is left to Retry, not asked again by itself", async () => {
  const { sent, held, timers, store, actions } = openCrossValidation();
  store.update((state) => commitRemote(state, snapshot(1)));
  timers.fire();
  await settled();
  held[0].reply.reject(new Error("Python stopped answering."));
  await settled();
  // A payload kept over a failure, then a failure with nothing to keep.
  assert.deepEqual(
    [store.getState().request.evidence.cv.status, store.getState().request.evidence.cv.error],
    ["stale", "Python stopped answering."]
  );
  actions.patchView({ activeView: "validation" });
  timers.fire();
  await settled();
  held[1].reply.reject(new Error("Python stopped answering."));
  await settled();
  assert.equal(store.getState().request.evidence.validation.status, "error");
  for (const view of /** @type {AppView[]} */ (["cv", "validation", "cv", "validation"])) {
    actions.patchView({ activeView: view });
    timers.fire();
    await settled();
  }
  // A job's end moves the session's key, and Validation's failure still waits for Retry.
  store.update((state) => commitRemote(state, { ...snapshot(1), results_generation: 1 }));
  timers.fire();
  await settled();

  assert.deepEqual(sent, ["cv", "validation"]);
  assert.equal(store.getState().request.evidence.validation.status, "error");
});

test("a note's answer, the state wrapped as {ok, state}, commits the state it carries", async () => {
  const noted = snapshot(3);
  noted.timeline = [
    {
      kind: "pending", status: "waiting", id: "a1b2c3d", note: "Thin exposure",
      label: "collapse 1 + 2 in age", redo: false
    },
    { kind: "marker" }
  ];
  const store = createEditorStore(createInitialEditorState(snapshot(3)));
  /** @type {number[]} */
  const scheduled = [];
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async (path, payload) => {
        assert.equal(path, "/note");
        assert.deepEqual(payload, { id: "a1b2c3d", note: "Thin exposure" });
        return { ok: true, state: noted };
      },
      getState: async () => { throw new Error("success must not recover through /state"); }
    },
    scheduleVisibleEvidence: (revision) => { scheduled.push(revision); }
  });

  const result = await actions.executeStateMutation({
    name: "note", path: "/note", payload: { id: "a1b2c3d", note: "Thin exposure" }
  });

  assert.deepEqual(result, { ok: true, snapshot: noted });
  assert.strictEqual(store.getState().remote.snapshot, noted);
  assert.deepEqual(scheduled, []);
});

/** Let every queued promise reaction run. */
async function settle() {
  for (let i = 0; i < 20; i += 1) await Promise.resolve();
}

/**
 * A client whose /note answers when the test says, and whose other routes
 * answer at once with the next revision.
 * @param {number} revision
 */
function noteClient(revision) {
  /** @type {string[]} */
  const posted = [];
  /** @type {ReturnType<typeof deferred>[]} */
  const notes = [];
  const client = {
    /** @param {string} path */
    postJSON: async (path) => {
      posted.push(path);
      if (path === "/note") {
        const answer = deferred();
        notes.push(answer);
        return answer.promise;
      }
      if (path === "/refit_pending") return transitionEnvelope(revision + 1);
      return snapshot(revision + 1);
    },
    getState: async () => snapshot(revision)
  };
  return { client, posted, notes };
}

test("an action asked for while a note saves waits for the save, then runs", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(3)));
  const { client, posted, notes } = noteClient(3);
  const actions = createEditorActions({ store, client, waitForPaint: async () => {} });

  const note = actions.executeStateMutation({
    name: "note", path: "/note", payload: { id: "a1b2c3d", note: "Thin exposure" }
  });
  // Saving a note does not hold the editor, so nothing reads as busy.
  assert.equal(store.getState().request.mutation.status, "idle");
  // The click that took the focus from the note lands now.
  const undo = actions.executeStateMutation({
    name: "undo", path: "/op", payload: { operation: "undo" }
  });
  const refit = actions.executeStructuralMutation({
    name: "refit", path: "/refit_pending", payload: {}, blocking: false
  });
  await settle();
  assert.deepEqual(posted, ["/note"]);

  notes[0].resolve({ ok: true, state: snapshot(3) });
  assert.deepEqual(await note, { ok: true, snapshot: snapshot(3) });
  // Undo runs first, as it was asked for first; Refit then finds it running,
  // as a second click during any mutation does.
  assert.equal((await undo).ok, true);
  const second = await refit;
  assert.equal(second.ok, false);
  assert.equal(second.skipped, true);
  assert.deepEqual(posted, ["/note", "/op"]);
  assert.equal(store.getState().remote.snapshot?.model_revision, 4);
});

test("a structural action asked for while a note saves runs after it", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(3)));
  const { client, posted, notes } = noteClient(3);
  const actions = createEditorActions({ store, client, waitForPaint: async () => {} });

  void actions.executeStateMutation({
    name: "note", path: "/note", payload: { id: "a1b2c3d", note: "Thin exposure" }
  });
  const refit = actions.executeStructuralMutation({
    name: "refit", path: "/refit_pending", payload: {}
  });
  await settle();
  assert.deepEqual(posted, ["/note"]);
  notes[0].resolve({ ok: true, state: snapshot(3) });
  assert.equal((await refit).ok, true);
  assert.deepEqual(posted, ["/note", "/refit_pending"]);
  assert.equal(store.getState().remote.snapshot?.model_revision, 4);
});

test("notes saved back to back post one after the other", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(3)));
  const { client, posted, notes } = noteClient(3);
  const actions = createEditorActions({ store, client });

  const first = actions.executeStateMutation({
    name: "note", path: "/note", payload: { id: "a1b2c3d", note: "one" }
  });
  const second = actions.executeStateMutation({
    name: "note", path: "/note", payload: { id: "e4f5a6b", note: "two" }
  });
  await settle();
  assert.equal(notes.length, 1);
  notes[0].resolve({ ok: true, state: snapshot(3) });
  assert.equal((await first).ok, true);
  await settle();
  assert.equal(notes.length, 2);
  notes[1].resolve({ ok: true, state: snapshot(3) });
  assert.equal((await second).ok, true);
  assert.deepEqual(posted, ["/note", "/note"]);
});

test("a note that fails keeps its alert, and the action that waited for it does not run", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(3)));
  const { client, posted, notes } = noteClient(3);
  const actions = createEditorActions({ store, client });

  const note = actions.executeStateMutation({
    name: "note", path: "/note", payload: { id: "a1b2c3d", note: "Thin exposure" }
  });
  const undo = actions.executeStateMutation({
    name: "undo", path: "/op", payload: { operation: "undo" }
  });
  await settle();
  notes[0].reject(new Error("Python is not answering."));
  assert.equal((await note).ok, false);
  const result = await undo;
  assert.equal(result.ok, false);
  assert.equal(result.skipped, true);
  assert.deepEqual(posted, ["/note"]);
  // The note's own alert stays, with its Retry.
  assert.equal(store.getState().request.recovery?.retry?.path, "/note");
});

/** Timers the test fires by hand. */
function manualTimers() {
  /** @type {Set<{callback:()=>void}>} */
  const timers = new Set();
  return {
    /** @param {()=>void} callback */
    setTimer: (callback) => {
      const timer = { callback };
      timers.add(timer);
      return timer;
    },
    /** @param {{callback:()=>void}} timer */
    clearTimer: (timer) => { timers.delete(timer); },
    fire: () => {
      const due = [...timers];
      timers.clear();
      for (const timer of due) timer.callback();
    },
    pending: () => timers.size
  };
}

const settled = () => new Promise((resolve) => setImmediate(resolve));

/** @param {number} [revision] */
function twoTermSnapshot(revision = 2) {
  const value = snapshot(revision);
  value.terms.age = { ...termPayload(), n_points: 6 };
  value.terms.region = { ...termPayload(), n_points: 6 };
  value.selection.region = [1];
  return value;
}

/**
 * @param {ReturnType<typeof twoTermSnapshot>} confirmed
 * @param {(path:string, payload:Record<string, unknown>)=>unknown} [answer]
 * @param {()=>unknown} [read]
 */
function viewHarness(confirmed, answer = () => ({ ok: true }), read = () => confirmed) {
  const timers = manualTimers();
  const store = createEditorStore(createInitialEditorState(confirmed));
  /** @type {Array<{path:string, payload:Record<string, unknown>}>} */
  const requests = [];
  let stateReads = 0;
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async (path, payload) => {
        requests.push({ path, payload });
        return answer(path, payload);
      },
      getState: async () => {
        stateReads += 1;
        return read();
      }
    },
    setTimer: timers.setTimer,
    clearTimer: timers.clearTimer
  });
  return { actions, store, requests, timers, stateReads: () => stateReads };
}

test("a selection shows at once and Python hears the newest, quietly, after the delay", async () => {
  const { actions, store, requests, timers, stateReads } = viewHarness(twoTermSnapshot());

  actions.setSelection("age", [2, 1, 2]);
  assert.deepEqual(selectCurrentSelection(store.getState()), [1, 2]);
  assert.equal(store.getState().remote.chartEpoch, 0);
  assert.deepEqual(requests, []);

  actions.setSelection("age", [3]);
  assert.deepEqual(selectCurrentSelection(store.getState()), [3]);
  timers.fire();
  await settled();

  assert.deepEqual(requests, [
    { path: "/select", payload: { term: "age", indices: [3], quiet: true } }
  ]);
  assert.equal(stateReads(), 0);
  assert.equal(store.getState().request.mutation.status, "idle");
});

test("a selection already shown sends nothing", async () => {
  const { actions, requests, timers } = viewHarness(twoTermSnapshot());

  actions.setSelection("age", [0, 0]);

  assert.equal(timers.pending(), 0);
  await settled();
  assert.deepEqual(requests, []);
});

test("switching feature shows it and its selection with no state request", async () => {
  const { actions, store, requests, timers, stateReads } = viewHarness(twoTermSnapshot());

  actions.setActiveTerm("region");

  assert.equal(selectActiveTermName(store.getState()), "region");
  assert.deepEqual(selectCurrentSelection(store.getState()), [1]);
  assert.equal(store.getState().remote.chartEpoch, 0);
  assert.deepEqual(requests, []);
  timers.fire();
  await settled();
  assert.deepEqual(requests, [
    { path: "/select", payload: { term: "region", indices: [1], quiet: true } }
  ]);
  assert.equal(stateReads(), 0);
});

test("switching feature inside the delay still tells Python the first feature's selection", async () => {
  const { actions, requests, timers } = viewHarness(twoTermSnapshot());

  actions.setSelection("age", [3]);
  actions.setActiveTerm("region");
  timers.fire();
  await settled();

  assert.deepEqual(requests, [
    { path: "/select", payload: { term: "age", indices: [3], quiet: true } },
    { path: "/select", payload: { term: "region", indices: [1], quiet: true } }
  ]);
});

test("an edit waits until Python has the view it was made on", async () => {
  const held = deferred();
  const confirmed = twoTermSnapshot();
  const { actions, requests, timers } = viewHarness(
    confirmed,
    (path) => (path === "/select" ? held.promise : twoTermSnapshot(3))
  );

  actions.setSelection("age", [3]);
  timers.fire();
  actions.setSelection("age", [4]);
  const edit = actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  await settled();

  assert.deepEqual(requests.map(({ path }) => path), ["/select"]);
  held.resolve({ ok: true });
  assert.equal((await edit).ok, true);
  assert.deepEqual(requests.map(({ path, payload }) => [path, payload.indices]), [
    ["/select", [3]],
    ["/select", [4]],
    ["/op", undefined]
  ]);
  assert.equal(timers.pending(), 0);
});

test("a view that did not arrive stops the edit, and Retry sends the view and then the edit", async () => {
  let online = false;
  const { actions, store, requests } = viewHarness(
    twoTermSnapshot(),
    () => {
      if (!online) throw new Error("offline");
      return twoTermSnapshot(3);
    },
    () => { throw new Error("offline"); }
  );

  actions.setSelection("age", [3]);
  const failed = await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });

  assert.equal(failed.ok, false);
  assert.deepEqual(requests.map(({ path }) => path), ["/select"]);
  assert.match(store.getState().request.recovery?.message ?? "", /could not be sent/);
  assert.deepEqual(selectCurrentSelection(store.getState()), [3]);

  online = true;
  requests.length = 0;
  assert.equal((await actions.retryMutation()).ok, true);
  assert.deepEqual(requests.map(({ path }) => path), ["/select", "/op"]);
});

test("a structural edit that could not send its view says so, not that its outcome is uncertain", async () => {
  const { actions, store, requests } = viewHarness(
    twoTermSnapshot(),
    () => { throw new Error("offline"); },
    () => { throw new Error("offline"); }
  );

  actions.setSelection("age", [3]);
  const result = await actions.executeStructuralMutation({
    name: "collapse levels", path: "/stage", payload: {}
  });

  assert.equal(result.ok, false);
  assert.deepEqual(requests.map(({ path }) => path), ["/select"]);
  assert.match(store.getState().request.recovery?.message ?? "", /could not be sent/);
});

test("a selection made during an edit survives its reply and is sent again", async () => {
  const reply = deferred();
  const { actions, store, requests, timers } = viewHarness(
    twoTermSnapshot(),
    (path) => (path === "/op" ? reply.promise : { ok: true })
  );

  const edit = actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  await settled();
  assert.equal(store.getState().request.mutation.status, "running");
  actions.setSelection("age", [5]);
  assert.deepEqual(selectCurrentSelection(store.getState()), [5]);
  timers.fire();
  await settled();

  reply.resolve(twoTermSnapshot(3));
  assert.equal((await edit).ok, true);

  assert.equal(store.getState().remote.snapshot?.model_revision, 3);
  assert.deepEqual(selectCurrentSelection(store.getState()), [5]);
  timers.fire();
  await settled();
  assert.deepEqual(
    requests.filter(({ path }) => path === "/select").map(({ payload }) => payload.indices),
    [[5], [5]]
  );
});

test("an interaction shown during an edit stays shown when the reply replays the term's selection", async () => {
  const reply = deferred();
  const viewed = (/** @type {number} */ revision) => /** @type {any} */ ({ ...twoTermSnapshot(revision), interactions: { "age:region": {} } });
  const { actions, store } = viewHarness(viewed(2), (path) => (path === "/op" ? reply.promise : { ok: true }));
  const edit = actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  await settled();
  actions.setSelection("age", [5]);
  store.update((state) => showFeature(state, { kind: "interaction", name: "age:region" }));
  reply.resolve(viewed(3));
  await edit;
  assert.deepEqual(store.getState().view.feature, { kind: "interaction", name: "age:region" });
});

test("a selection made during an edit keeps only the points the term still has", async () => {
  const reply = deferred();
  const { actions, store, requests, timers } = viewHarness(
    twoTermSnapshot(),
    (path) => (path === "/op" ? reply.promise : { ok: true })
  );

  const edit = actions.executeStateMutation({ name: "collapse", path: "/op", payload: {} });
  await settled();
  actions.setSelection("age", [1, 5]);
  const shrunk = twoTermSnapshot(3);
  shrunk.terms.age = { ...shrunk.terms.age, n_points: 3 };
  reply.resolve(shrunk);
  await edit;

  assert.deepEqual(selectCurrentSelection(store.getState()), [1]);
  timers.fire();
  await settled();
  assert.deepEqual(requests.at(-1)?.payload.indices, [1]);
});

test("a view Python refuses is dropped, and the page re-reads Python's selection", async () => {
  const confirmed = twoTermSnapshot();
  const { actions, store, requests, timers, stateReads } = viewHarness(
    confirmed,
    () => { throw Object.assign(new Error("Selection indices out of range"), { status: 400 }); }
  );

  actions.setSelection("age", [3]);
  timers.fire();
  await settled();
  await settled();

  assert.deepEqual(requests.map(({ path }) => path), ["/select"]);
  assert.equal(stateReads(), 1);
  assert.deepEqual(selectCurrentSelection(store.getState()), [0]);
  assert.equal(timers.pending(), 0);
  assert.equal(store.getState().request.recovery?.message, "Selection indices out of range");
  assert.equal(store.getState().request.recovery?.retry, null);
});

test("a newer view replaces one that did not arrive, which is never sent again", async () => {
  const { actions, requests, timers } = viewHarness(twoTermSnapshot(), (path, payload) => {
    if (path === "/select" && /** @type {number[]} */ (payload.indices)[0] === 3) {
      throw new Error("lost");
    }
    return path === "/select" ? { ok: true } : twoTermSnapshot(3);
  });

  actions.setSelection("age", [3]);
  timers.fire();
  actions.setSelection("age", [4]);
  timers.fire();
  await settled();
  await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });

  assert.deepEqual(requests.map(({ path, payload }) => [path, payload.indices]), [
    ["/select", [3]],
    ["/select", [4]],
    ["/op", undefined]
  ]);
});

test("a failed edit that adopts Python's state forgets the view it could not send", async () => {
  let online = false;
  const confirmed = twoTermSnapshot();
  const { actions, store, requests, timers } = viewHarness(
    confirmed,
    () => {
      if (!online) throw new Error("offline");
      return twoTermSnapshot(3);
    }
  );

  actions.setSelection("age", [3]);
  await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  assert.deepEqual(selectCurrentSelection(store.getState()), [0]);
  assert.equal(timers.pending(), 0);

  online = true;
  requests.length = 0;
  await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  assert.deepEqual(requests.map(({ path }) => path), ["/op"]);
});

test("a new selection takes back the Retry offered for an edit on the old one", async () => {
  const { actions, store } = viewHarness(
    twoTermSnapshot(),
    () => { throw new Error("offline"); },
    () => { throw new Error("offline"); }
  );

  await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  assert.ok(store.getState().request.recovery?.retry);

  actions.setSelection("age", [3]);

  assert.equal(store.getState().request.recovery, null);
  assert.equal(store.getState().request.mutation.status, "idle");
});

test("work that holds the editor runs under the busy overlay and lets no other change start", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(4)));
  /** @type {string[]} */
  const posted = [];
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async (path) => {
        posted.push(path);
        return snapshot(5);
      },
      getState: async () => snapshot(4)
    }
  });
  /** @type {ReturnType<typeof deferred<string>>} */
  const work = deferred();

  actions.showNotice("an earlier refusal");
  const holding = actions.holdEditor(
    { name: "Fitting free levels", detail: "Refitting the model with age's levels free" },
    () => work.promise
  );
  await Promise.resolve();
  assert.deepEqual(store.getState().request.mutation, {
    status: "running",
    operation: "Fitting free levels",
    error: null,
    blocking: true,
    detail: "Refitting the model with age's levels free"
  });
  assert.equal(store.getState().request.recovery, null);

  // Undo's shortcut, a History note and a second fit all reach the controller past the overlay.
  const undo = await actions.executeStateMutation({
    name: "undo", path: "/op", payload: { operation: "undo" }
  });
  const note = await actions.executeStateMutation({
    name: "note", path: "/note", payload: { id: "abc1234", note: "why" }
  });
  const second = await actions.holdEditor({ name: "again" }, async () => "unused");
  for (const result of [undo, note, second]) {
    assert.equal(result.ok, false);
    assert.equal(result.ok === false && result.skipped, true);
  }
  assert.deepEqual(posted, []);
  assert.equal(store.getState().request.mutation.status, "running");
  assert.equal(store.getState().request.mutation.blocking, true);

  work.resolve("fitted");
  assert.deepEqual(await holding, { ok: true, value: "fitted" });
  assert.deepEqual(store.getState().request.mutation, {
    status: "idle", operation: null, error: null
  });
  assert.equal(store.getState().remote.snapshot?.model_revision, 4);
});

test("work that fails while it holds the editor releases it and reports the failure", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(4)));
  const actions = createEditorActions({
    store,
    client: { postJSON: async () => snapshot(4), getState: async () => snapshot(4) }
  });

  const result = await actions.holdEditor({ name: "Fitting free levels" }, async () => {
    throw new Error("The term has too few levels to fit free.");
  });

  assert.equal(result.ok, false);
  assert.equal(result.ok === false && result.skipped, undefined);
  assert.equal(result.ok === false && result.error.message, "The term has too few levels to fit free.");
  // The caller words the alert; the hold itself leaves no failed change behind.
  assert.deepEqual(store.getState().request.mutation, {
    status: "idle", operation: null, error: null
  });
  assert.equal(store.getState().request.recovery, null);
});

test("work that would hold the editor waits for a change already running", async () => {
  const store = createEditorStore(createInitialEditorState(snapshot(4)));
  /** @type {ReturnType<typeof deferred<unknown>>} */
  const post = deferred();
  const actions = createEditorActions({
    store,
    client: { postJSON: () => post.promise, getState: async () => snapshot(4) }
  });
  let worked = false;

  const running = actions.executeStateMutation({ name: "shift", path: "/op", payload: {} });
  await Promise.resolve();
  const result = await actions.holdEditor({ name: "Fitting free levels" }, async () => {
    worked = true;
  });

  assert.equal(result.ok === false && result.skipped, true);
  assert.equal(worked, false);
  assert.equal(store.getState().request.mutation.operation, "shift");
  post.resolve(snapshot(5));
  await running;
});

test("a notice a state carries, such as edits a refit in place dropped, goes in the alert", async () => {
  const notice = "The model was refitted in place and the grid of x changed.";
  const answered = { ...snapshot(1), notice };
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  const actions = createEditorActions({
    store,
    client: { postJSON: async () => answered, getState: async () => ({ ...snapshot(2), notice }) },
    scheduleVisibleEvidence: () => {}
  });

  assert.equal((await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} })).ok, true);
  assert.equal(store.getState().request.mutation.status, "idle");
  assert.deepEqual(store.getState().request.recovery, { message: notice, retry: null });

  actions.dismissRecovery();
  assert.equal((await actions.refreshFromPython()).ok, true);
  assert.deepEqual(store.getState().request.recovery, { message: notice, retry: null });
});

test("a change refused after a restart says first why the restart happened", async () => {
  const notice = "The model was refitted in place and the grid of x changed.";
  const refusal = Object.assign(new Error("No points selected for term 'x'."), { status: 400 });
  const store = createEditorStore(createInitialEditorState(snapshot(0)));
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw refusal; },
      getState: async () => ({ ...snapshot(1), notice })
    },
    scheduleVisibleEvidence: () => {}
  });

  assert.equal((await actions.executeStateMutation({ name: "shift", path: "/op", payload: {} })).ok, false);
  assert.equal(store.getState().remote.snapshot?.model_revision, 1);
  assert.equal(
    store.getState().request.recovery?.message, `${notice} No points selected for term 'x'.`
  );
});

// The bodies asked on open (api/contracts.js `ON_OPEN_REPORTS`): Calibration by threshold's card,
// and Edit against fit's By threshold facet.
const CARD = /** @type {import('../../src/superglm/editor/app/api/contracts.js').AddedGraphKey} */ (graphKey("check_threshold_calibration", []));
const PAIR = /** @type {import('../../src/superglm/editor/app/api/contracts.js').AddedGraphKey} */ (graphKey("check_compare", []));
const FACET = facetKey("check_compare_threshold", PAIR);

/**
 * A page whose model offers every check and both threshold views, with the card and Edit against
 * fit added, on `view`; its /report replies are held until answered, and `sent` names each
 * request by its kind.
 * @param {import('../../src/superglm/editor/app/api/contracts.js').AppView} view
 */
function onOpenPage(view) {
  const reports = heldReportClient(async () => snapshot(0));
  const timers = manualTimers();
  /** @type {import('../../src/superglm/editor/app/api/contracts.js').GraphKind[]} */
  const checks = [...CHECK_REPORTS, "check_threshold_calibration", "check_compare"];
  const offered = { ...snapshot(0), checks };
  let state = createInitialEditorState(offered);
  state = withGraphChoice(state, { type: "add", kind: "check_threshold_calibration", inputs: [] });
  state = withGraphChoice(state, { type: "add", kind: "check_compare", inputs: [] });
  const store = createEditorStore(patchViewState(state, { activeView: view }));
  const actions = createEditorActions({ store, client: reports.client, setTimer: timers.setTimer, clearTimer: timers.clearTimer });
  /** @param {number} i @param {number} revision */
  const answer = async (i, revision) => {
    const { body, reply } = reports.held[i];
    reply.resolve({ report: body.report, model_revision: revision, request_sequence: body.request_sequence, available: true });
    await settled();
  };
  return { ...reports, answer, timers, store, actions };
}

test("the overview and an open card's generic asks never ask a body asked on open", async () => {
  const { sent, answer, timers, store, actions } = onOpenPage("assess");
  actions.askVisibleReports();
  for (let i = 0; i < 20 && sent.length > i; i += 1) await answer(i, 0);
  timers.fire();
  await settled();
  assert.equal(sent.includes("check_threshold_calibration"), false);
  assert.ok(sent.includes("check_compare"));
  // Its own view open, the page's own asks still leave it to the analyst's act.
  actions.patchView({ activeView: CARD });
  actions.askVisibleReports();
  timers.fire();
  await settled();
  assert.equal(sent.includes("check_threshold_calibration"), false);
  assert.equal(store.getState().request.graphEvidence[CARD], undefined);
});

test("askOnOpen asks once, and nothing while its body is asked or current for this model", async () => {
  const { sent, answer, store, actions } = onOpenPage(CARD);
  const first = actions.askOnOpen(CARD);
  const again = actions.askOnOpen(CARD);
  await settled();
  assert.deepEqual(sent, ["check_threshold_calibration"]);
  await answer(0, 0);
  assert.equal(await first, true);
  assert.equal(await again, true);
  assert.equal(store.getState().request.graphEvidence[CARD]?.status, "current");
  assert.equal(await actions.askOnOpen(CARD), true);
  assert.deepEqual(sent, ["check_threshold_calibration"]);
  // A key not asked on open is never asked through it.
  assert.equal(await actions.askOnOpen(PAIR), false);
  assert.deepEqual(sent, ["check_threshold_calibration"]);
});

test("an edit leaves an open threshold view stale and asks nothing until Update asks it once", async () => {
  const { sent, answer, timers, store, actions } = onOpenPage(CARD);
  void actions.askOnOpen(CARD);
  await settled();
  await answer(0, 0);
  store.update((state) => commitRemote(state, snapshot(1)));
  assert.equal(store.getState().request.graphEvidence[CARD]?.status, "stale");
  for (let i = 0; i < 3; i += 1) {
    actions.askVisibleReports({ onlyStale: true });
    actions.patchView({ inspectorOpen: i % 2 === 0 });
    timers.fire();
    await settled();
  }
  assert.deepEqual(sent, ["check_threshold_calibration"]);
  void actions.askOnOpen(CARD);
  await settled();
  assert.deepEqual(sent, ["check_threshold_calibration", "check_threshold_calibration"]);
  await answer(1, 1);
  assert.equal(store.getState().request.graphEvidence[CARD]?.status, "current");
});

test("By threshold's facet is shown and asked on open by its parent's arguments; the parent alone by the page", async () => {
  const { sent, held, answer, store, actions } = onOpenPage(PAIR);
  assert.deepEqual(selectVisibleEvidencePanelsOf(store.getState()), [PAIR]);
  store.update((state) => withCompareView(state, { type: "threshold" }));
  assert.deepEqual(selectVisibleEvidencePanelsOf(store.getState()), [PAIR, FACET]);
  actions.askVisibleReports();
  await settled();
  assert.deepEqual(sent, ["check_compare"]);
  await answer(0, 0);
  void actions.askOnOpen(FACET);
  await settled();
  assert.deepEqual(sent, ["check_compare", "check_compare_threshold"]);
  assert.deepEqual(held[1].body.inputs, []);
  await answer(1, 0);
  assert.equal(store.getState().request.graphEvidence[FACET]?.status, "current");
  // Back to the mean and to By threshold again: the page holds it, and nothing is sent.
  store.update((state) => withCompareView(state, { type: "mean" }));
  store.update((state) => withCompareView(state, { type: "threshold" }));
  actions.askVisibleReports();
  assert.equal(await actions.askOnOpen(FACET), true);
  assert.deepEqual(sent, ["check_compare", "check_compare_threshold"]);
});

test("the drain sends a body asked on open and moves on: a check queued after it is asked while it computes", async () => {
  const { sent, answer, store, actions } = onOpenPage(CARD);
  void actions.askOnOpen(CARD);
  actions.scheduleReports(["check_qq"], { immediate: true });
  await settled();
  // The threshold request never answers here; the check behind it went at once.
  assert.deepEqual(sent, ["check_threshold_calibration", "check_qq"]);
  await answer(1, 0);
  assert.equal(store.getState().request.evidence.check_qq.status, "current");
  assert.equal(store.getState().request.graphEvidence[CARD]?.status, "updating");
});

test("a pick clears the point selection, and a point selection clears the pick", () => {
  const { actions, store } = viewHarness(twoTermSnapshot());
  actions.setSelection("age", [2, 3]);
  actions.moveSubject({ type: "pick", term: "age", index: 1 });
  assert.deepEqual(selectCurrentSelection(store.getState()), []);
  assert.deepEqual(store.getState().view.subject, { kind: "rule", term: "age", index: 1 });
  actions.setSelection("age", [0]);
  assert.deepEqual(store.getState().view.subject, { kind: "points" });
  actions.moveSubject({ type: "pick", term: "age", index: 1 });
  actions.setSelection("age", []);
  assert.deepEqual(store.getState().view.subject, { kind: "none" });
});

test("each snapshot moves the pick: a selection it brings selects, and new declared rules clear it", () => {
  const { actions, store } = viewHarness(twoTermSnapshot());
  const arrive = (/** @type {(value: any) => void} */ change) => {
    const value = /** @type {any} */ (structuredClone(store.getState().remote.snapshot));
    change(value);
    store.update((state) => commitRemote(state, value));
    return store.getState().view.subject.kind;
  };
  actions.moveSubject({ type: "pick", term: "age", index: 0 });
  assert.equal(arrive(() => {}), "rule");
  assert.equal(arrive((value) => { value.selection.age = [1, 2]; }), "points");
  actions.moveSubject({ type: "pick", term: "age", index: 0 });
  const declared = { rules: [{ kind: "cap", bounds: [0.5, 2] }], points: [] };
  assert.equal(arrive((value) => { value.terms.age.marks = { declared }; }), "none");
});
