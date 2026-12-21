// @ts-check

import {
  beginEvidence,
  commitLocalView,
  commitRemote,
  commitStructuralTransition,
  completeEvidence,
  deferEvidence,
  failEvidence,
  lapseReports as lapseReportEvidence,
  normalizeSelectionIndices,
  patchView as patchViewState,
  queueEvidence,
  sessionKey,
  waitingListChanged
} from "./store.js";
import { CHECK_UNANSWERED } from "./assess.js";
import { showFeature } from "./feature_view.js";
import { holdsGraph, withGraphChoice } from "./graph_choice.js";
import { isHeld, moveMutation } from "./mutation.js";
import { followSnapshot, withSubject } from "./subject.js";
import {
  isAddedGraphKey, isCheckReport, isGraphEvidenceKey, isOnOpenKey, isReportName, parseFacetKey, parseGraphKey
} from "../api/contracts.js";
import {
  drawnKey,
  evidenceAt,
  selectModelRevision,
  selectReportNeedsAsk,
  selectSummaryLevelDisplay,
  selectVisibleEvidencePanels
} from "./selectors.js";

/** @typedef {import('../api/contracts.js').ActionResult} ActionResult */
/**
 * A re-read of Python; `taken` says whether the page took its snapshot, which it refuses when
 * it already holds a newer one.
 * @typedef {{ok:true, snapshot:EditorSnapshot, taken:boolean}|
 * {ok:false, skipped?:boolean, error:Error}} RereadResult
 */
/** @typedef {import('../api/contracts.js').EditorSnapshot} EditorSnapshot */
/** @typedef {import('../api/contracts.js').EditorState} EditorState */
/** @typedef {import('../api/contracts.js').EvidencePanel} EvidencePanel */
/** @typedef {import('../api/contracts.js').MutationDescriptor} MutationDescriptor */
/** @typedef {import('../api/contracts.js').RefitJob} RefitJob */
/** @typedef {import('../api/contracts.js').ReportName} ReportName */
/** @typedef {import('../api/contracts.js').EvidenceKey} EvidenceKey */
/**
 * What the report queue asks: a report or default check by its name, or an added graph or a
 * facet by its key.
 * @typedef {ReportName|import('../api/contracts.js').AddedGraphKey|import('../api/contracts.js').FacetKey} ReportKey
 */
/**
 * A report's turn in the queue: who waits for it to end, and how many times the check lane
 * gave its request away to another window's check.
 * @typedef {{waiters: ((current:boolean)=>void)[], displaced: number}} ReportTurn
 */
/** @typedef {import('./mutation.js').MutationEvent} MutationEvent */
/** @typedef {import('../api/contracts.js').SummaryPayload} SummaryPayload */
/** @typedef {import('../api/contracts.js').StructuralActionResult} StructuralActionResult */
/** @typedef {import('../api/contracts.js').StructuralMutationDescriptor} StructuralMutationDescriptor */
/** @typedef {import('../api/contracts.js').StructuralTransitionEnvelope} StructuralTransitionEnvelope */
/**
 * @typedef {Object} EditorStore
 * @property {()=>EditorState} getState
 * @property {(updater:(state:EditorState)=>EditorState)=>void} update
 * @property {<T>(selector:(state:EditorState)=>T, listener:(next:T, previous:T)=>void, equals?:(next:T, previous:T)=>boolean)=>()=>void} subscribe
 */
/**
 * @typedef {Object} ActionClient
 * @property {(path:string, payload:Record<string, unknown>)=>Promise<unknown>} postJSON
 * @property {()=>Promise<unknown>} getState
 */
/**
 * @typedef {Object} EditorActionOptions
 * @property {EditorStore} store
 * @property {ActionClient} client
 * @property {(revision:number, options?:{immediate?:boolean, summaryCommitted?:boolean, onlyStale?:boolean})=>void|Promise<void>} [scheduleVisibleEvidence]
 * @property {()=>void|Promise<void>} [waitForPaint]
 * @property {()=>void} [onHeld] a change was asked for while another runs, and is not sent
 * @property {(callback:()=>void, delay:number)=>any} [setTimer]
 * @property {(timer:any)=>void} [clearTimer]
 */

/** @returns {Promise<void>} */
export function nextPaint() {
  return new Promise((resolve) => {
    requestAnimationFrame(() => requestAnimationFrame(() => resolve()));
  });
}

/** @param {unknown} value @returns {Error} */
function normalizeError(value) {
  if (typeof value === "string" && value) return new Error(value);
  try {
    if (value instanceof Error) return value;
    if (value && typeof value === "object" && "message" in value) {
      const message = value.message;
      if (typeof message === "string" && message) return new Error(message);
    }
  } catch {
    // Hostile proxies and null-prototype values still receive a safe message.
  }
  return new Error("Editor request failed.");
}

// A gateway's reply in place of a server that gave it none.
const GATEWAY_FAILURES = new Set([502, 503, 504]);

/** @param {Error} error @returns {boolean} whether the request it ended got no answer */
function unanswered(error) {
  return !("status" in error) || GATEWAY_FAILURES.has(Number(error.status));
}

/** @param {Record<string, unknown>} payload @returns {Record<string, unknown>} */
function snapshotPayload(payload) {
  return structuredClone(payload);
}

/** @param {string} message @returns {{ok:false, skipped:true, error:Error}} */
function skippedMutation(message) {
  return {
    ok: false,
    skipped: true,
    error: new Error(message)
  };
}

/** @param {unknown} value @returns {value is Record<string, unknown>} */
function isRecord(value) {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

/** @param {unknown} value @returns {value is number} */
function isNonnegativeFiniteNumber(value) {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

/**
 * A 4xx answer is a refusal: Python checked the request and changed nothing,
 * and its message is one of the editor's fixed sentences.
 * @param {unknown} value
 */
function isRefusal(value) {
  if (!(value instanceof Error) || !("status" in value)) return false;
  const status = value.status;
  return typeof status === "number" && status >= 400 && status < 500;
}

/** @param {unknown} value @returns {boolean} */
function isEditorSnapshot(value) {
  if (!isRecord(value) || !Number.isInteger(value.model_revision)) return false;
  if (typeof value.selected_term !== "string") return false;
  if (!isRecord(value.terms) || !isRecord(value.selection)) return false;
  if (!isUndoRedo(value.undo_redo)) return false;
  return Array.isArray(value.timeline);
}

/** @param {unknown} value @returns {boolean} */
function isUndoRedo(value) {
  return isRecord(value) &&
    (value.undo === null || typeof value.undo === "string") &&
    (value.redo === null || typeof value.redo === "string");
}

/** @param {unknown} value @returns {boolean} */
function isStructuralTiming(value) {
  return isRecord(value) &&
    typeof value.operation === "string" &&
    isNonnegativeFiniteNumber(value.fit_ms) &&
    isNonnegativeFiniteNumber(value.summary_ms) &&
    isNonnegativeFiniteNumber(value.state_ms) &&
    isNonnegativeFiniteNumber(value.server_total_ms);
}

/** @param {unknown} value @returns {StructuralTransitionEnvelope} */
function structuralEnvelope(value) {
  if (
    !isRecord(value) ||
    !isEditorSnapshot(value.state) ||
    !isRecord(value.summary) ||
    typeof value.summary.available !== "boolean" ||
    !isStructuralTiming(value.timing)
  ) {
    throw new Error("Structural transition response is malformed.");
  }
  return /** @type {StructuralTransitionEnvelope} */ (value);
}

/**
 * The Refit a structural request's answer says is still running, or was stopped, if it does.
 * @param {unknown} response @returns {RefitJob|null}
 */
function refitJob(response) {
  return isRecord(response) && isRecord(response.job) ? /** @type {any} */ (response.job) : null;
}

/**
 * A state mutation answers with the snapshot itself, or, as /note does, with
 * `{ok: true, state}`.
 * @param {unknown} response
 * @returns {EditorSnapshot}
 */
function stateOf(response) {
  if (isRecord(response) && response.ok === true && isEditorSnapshot(response.state)) {
    return /** @type {EditorSnapshot} */ (response.state);
  }
  return /** @type {EditorSnapshot} */ (response);
}

const ALREADY_RUNNING = "An editor mutation is already running.";
const STRUCTURAL_OUTCOME_UNCERTAIN =
  "The model change outcome is uncertain. The operation was not retried.";
const STRUCTURAL_REFRESH_INCOMPLETE =
  "The model change completed, but browser refresh was incomplete.";
const EVIDENCE_DEBOUNCE_MS = 150;
/** @param {'accepted'|'refused'|'displaced'} outcome whether the answer is the panel's now */
const accepted = (outcome) => outcome === "accepted";
// A check the lane gave away to another window's is asked again after a wait that doubles from
// the debounce up to this, at most this many times, and then waits for Retry.
const DISPLACED_WAIT_MAX_MS = 4800;
const DISPLACED_ASKS = 10;
const DISPLACED_GAVE_UP = "Checks asked by other windows kept this check waiting. Retry to ask again.";
const NOTE_PATH = "/note";
const NOTE_NOT_SAVED = "A History note did not save, so the next action did not run.";
const VIEW_SEND_DELAY_MS = 250;
const VIEW_NOT_SENT =
  "The current selection could not be sent, so this action did not run. Check the connection and try again.";

/** @param {()=>void|Promise<void>} hook @returns {Promise<void>} */
async function notifyTimingHook(hook) {
  try {
    await hook();
  } catch {
    // Timing hooks cannot change the mutation outcome.
  }
}

/** @returns {SummaryPayload} */
function reconciledSummaryPayload() {
  return {
    available: false,
    label: "Summary unavailable",
    error: "The model state was reconciled, but its summary is stale. Refresh the summary."
  };
}

/** @param {unknown} panel @returns {panel is import('../api/contracts.js').GraphKey} a check, asked in the report queue */
const isCheckKey = (panel) => isCheckReport(panel) || isGraphEvidenceKey(panel);

/** @param {unknown} panel @returns {panel is ReportKey} a panel asked through /report */
const isReportKey = (panel) => isReportName(panel) || isGraphEvidenceKey(panel);

/**
 * What /report is asked for `panel`: a report or default check by its name, an added graph or a
 * facet by its kind and its inputs (a facet's are its parent's).
 * @param {ReportKey} panel @returns {Record<string, unknown>}
 */
function reportRequest(panel) {
  const graph = isGraphEvidenceKey(panel) ? parseGraphKey(panel) ?? parseFacetKey(panel) : null;
  return graph ? { report: graph.kind, inputs: graph.inputs } : { report: panel };
}

/**
 * Whether `panel` is one the page still has: every report and default check, and an added
 * graph, or a facet of one, while the choice holds it.
 * @param {EditorState} state @param {ReportKey} panel
 */
function choiceHolds(state, panel) {
  return !isGraphEvidenceKey(panel) || holdsGraph(state.view.graphChoice, panel);
}

/** @param {EditorActionOptions} options */
export function createEditorActions({
  store,
  client,
  scheduleVisibleEvidence = () => {},
  waitForPaint = nextPaint,
  onHeld = () => {},
  setTimer = globalThis.setTimeout.bind(globalThis),
  clearTimer = globalThis.clearTimeout.bind(globalThis)
}) {
  const evidenceTimers = new Map();
  // Reports wait here in the order asked, and Python answers them one at a time. Each queued
  // turn holds who waits for it to end; a turn taken from the queue is in flight, and a report
  // asked again meanwhile queues a turn of its own.
  /** @type {Map<ReportKey, ReportTurn>} */
  const reportQueue = new Map();
  /** @type {any} */
  let reportTimer = null;
  let reportsDraining = false;
  /** The session key each report was last asked at. @type {Map<ReportKey, string>} */
  const reportAskedAt = new Map();
  // The callers of askOnOpen waiting on a body: one answer per body, given when a turn of it ends
  // with the body neither queued nor computing (`answerOnOpen`).
  /** @type {Map<ReportKey, {ended: Promise<boolean>, end: (current:boolean)=>void}>} */
  const onOpenAsks = new Map();

  /** @returns {boolean} whether a change is running and the next must wait for it */
  const held = () => isHeld(store.getState().request);

  /**
   * The answer to a question about a job, asked again each second, half a minute at most, while
   * the network loses it.
   * @param {()=>Promise<unknown>} ask @returns {Promise<unknown>}
   */
  async function answered(ask, tries = 30) {
    try {
      return await ask();
    } catch (value) {
      if ((value instanceof Error && "status" in value) || tries === 0) throw value;
      await new Promise((resolve) => setTimer(() => resolve(undefined), 1000));
      return answered(ask, tries - 1);
    }
  }

  /** A change that finds another running is not sent, and the page says so. */
  function heldMutation() {
    onHeld();
    return skippedMutation(ALREADY_RUNNING);
  }

  /**
   * One move of the editor's hold and its alert (state/mutation.js).
   * @param {EditorState} state @param {MutationEvent} event @returns {EditorState}
   */
  function moved(state, event) {
    const request = moveMutation(state.request, event);
    return request === state.request ? state : { ...state, request };
  }
  // A History note changes no model, so saving one does not hold the editor.
  // Leaving the note's field saves it, so the click that took the focus, on
  // Undo, Refit or any other action, lands while the note saves: that action
  // waits for the save and then runs, where it would find the editor busy and
  // be dropped. A note that fails keeps its alert, and the action does not run.
  /** @type {Promise<ActionResult>|null} */
  let noteSave = null;

  /**
   * Wait for one note's save; a failed save leaves the mutation status "error".
   * @param {Promise<ActionResult>} save @returns {Promise<boolean>} whether it saved
   */
  async function noteSaved(save) {
    try {
      await save;
    } catch {
      // The save reports its own failure.
    }
    return store.getState().request.mutation.status !== "error";
  }

  /** @returns {Promise<boolean>} whether every note being saved saved */
  async function afterNoteSave() {
    let saved = true;
    while (noteSave && saved) saved = await noteSaved(noteSave);
    return saved;
  }

  /**
   * Save a note after any note still saving, as one queue.
   * @param {MutationDescriptor} descriptor @returns {Promise<ActionResult>}
   */
  function saveNote(descriptor) {
    const previous = noteSave;
    const saving = (async () => {
      if (previous && !(await noteSaved(previous))) return skippedMutation(NOTE_NOT_SAVED);
      return runStateMutation(descriptor, false);
    })();
    noteSave = saving;
    const release = () => {
      if (noteSave === saving) noteSave = null;
    };
    saving.then(release, release);
    return saving;
  }

  // The term a page shows and its selection are the page's: a click draws them at
  // once and Python hears in the background, the newest view after any on their way.
  // Python reads them for an edit and for a reload, so an edit first waits until it
  // has the view the edit was made on, and a reply older than the page's latest view
  // keeps that view (optimistic replication, last writer wins).
  /** @type {{term:string, indices:number[]}|null} */
  let latestView = null;
  /** @type {{term:string, indices:number[]}|null} */
  let unsentView = null;
  let viewsMade = 0;
  /** @type {any} */
  let viewTimer = null;
  /** @type {Promise<boolean>} */
  let viewSends = Promise.resolve(true);

  function forgetUnsentView() {
    unsentView = null;
    if (viewTimer !== null) clearTimer(viewTimer);
    viewTimer = null;
  }

  /** @param {{term:string, indices:number[]}} view */
  function holdUnsentView(view) {
    // A view of another term holds that term's selection, which this one would lose.
    if (unsentView !== null && unsentView.term !== view.term) void sendUnsentView();
    forgetUnsentView();
    unsentView = view;
    viewTimer = setTimer(() => {
      viewTimer = null;
      void sendUnsentView();
    }, VIEW_SEND_DELAY_MS);
  }

  /**
   * A view Python refuses names something it no longer has, so the page re-reads it. One
   * that did not arrive is sent again by the next edit, unless a newer view replaces it.
   * @returns {Promise<boolean>} whether Python has the page's latest view
   */
  function sendUnsentView() {
    const view = unsentView;
    if (view === null) return viewSends;
    forgetUnsentView();
    const send = viewSends.then(async () => {
      try {
        await client.postJSON("/select", { ...view, quiet: true });
        return true;
      } catch (value) {
        if (isRefusal(value)) {
          showNotice(normalizeError(value).message);
          void refreshFromPythonWhenIdle();
        } else if (view === latestView) {
          unsentView = view;
        }
        return false;
      }
    });
    viewSends = send;
    // A failure stops the edits waiting on this send, and no later one.
    void send.then(() => {
      if (viewSends === send) viewSends = Promise.resolve(true);
    });
    return send;
  }

  /**
   * A reply to a request older than the page's latest view still shows that view, and
   * Python hears it again in case the same reply moved the selection.
   * @param {EditorState} state @param {number} made `viewsMade` when the request began
   * @returns {EditorState}
   */
  function withLatestView(state, made) {
    if (latestView === null || (viewsMade === made && unsentView === null)) return state;
    const term = state.remote.snapshot?.terms[latestView.term];
    if (!term) {
      forgetUnsentView();
      return state;
    }
    const size = term.n_points ?? Infinity;
    latestView = {
      term: latestView.term,
      indices: latestView.indices.filter((index) => index < size)
    };
    holdUnsentView(latestView);
    // The view replayed is the term's selection; an interaction chosen since stays shown.
    const replayed = showFeature(commitLocalView(state, latestView.term, latestView.indices), state.view.feature);
    return followSnapshot(replayed, state);
  }

  /** @param {string} term @param {number[]} indices */
  function setSelection(term, indices) {
    const before = store.getState().remote.snapshot;
    const selection = normalizeSelectionIndices(indices);
    store.update((state) => withSubject(commitLocalView(state, term, selection), { type: selection.length ? "select" : "clear" }));
    if (store.getState().remote.snapshot === before) return;
    latestView = { term, indices: selection };
    viewsMade += 1;
    holdUnsentView(latestView);
    // A Retry offered for an edit would now apply to another selection.
    dismissRecovery();
  }

  /** @param {string} term */
  function setActiveTerm(term) {
    setSelection(term, store.getState().remote.snapshot?.selection[term] ?? []);
  }

  /**
   * A snapshot's notice, such as edits a refit in place could not carry over, goes in the alert.
   * @param {EditorState} state @param {EditorSnapshot} snapshot @returns {EditorState}
   */
  function withNotice(state, snapshot) {
    return snapshot.notice ? moved(state, { type: "notice", message: snapshot.notice }) : state;
  }

  /** @param {EditorSnapshot} snapshot @returns {MutationEvent} */
  function settled(snapshot) {
    return snapshot.notice ? { type: "settle", notice: snapshot.notice } : { type: "settle" };
  }

  /** @param {string|null} notice what the alert says of a change that settled, if anything */
  function finishStructuralMutation(notice) {
    try {
      store.update((state) => moved(
        state, notice === null ? { type: "settle" } : { type: "settle", notice }
      ));
    } catch {
      // The store installs the final request state before reporting listener failures.
    }
  }

  /**
   * Reconciles one state-only recovery response against the current remote revision. Structural
   * recovery advances only to a newer revision. Ordinary recovery also accepts an equal revision
   * because UI-only state, such as the selected term, does not increment the model revision.
   * A refusal's message is shown as sent; any other failed structural request leaves its outcome
   * uncertain and says so.
   *
   * @param {unknown} error
   * @param {string} operation
   * @param {MutationDescriptor|null} retry
   * @param {boolean} [refused]
   * @returns {Promise<{ok:false, error:Error}>}
   */
  async function recoverMutation(error, operation, retry, refused = false) {
    const normalizedError = normalizeError(error);
    /** @type {EditorSnapshot|null} */
    let recovered = null;
    try {
      const candidate = await client.getState();
      if (isEditorSnapshot(candidate)) {
        recovered = /** @type {EditorSnapshot} */ (candidate);
      }
    } catch {
      // The current remote pair remains authoritative while offline.
    }
    store.update((state) => {
      const currentRevision = state.remote.snapshot?.model_revision ?? -1;
      let restored;
      if (recovered && recovered.model_revision > currentRevision) {
        forgetUnsentView();
        restored = commitRemote(
          {
            ...state,
            remote: {
              ...state.remote,
              snapshot: state.remote.snapshot,
              summary: reconciledSummaryPayload()
            }
          },
          recovered
        );
      } else if (
        recovered && retry !== null && recovered.model_revision === currentRevision
      ) {
        forgetUnsentView();
        restored = commitRemote(state, recovered);
      } else {
        restored = {
          ...state,
          view: { ...state.view, preview: null }
        };
      }
      const message = retry || refused ? normalizedError.message : STRUCTURAL_OUTCOME_UNCERTAIN;
      return moved(restored, {
        type: "fail",
        operation,
        error: normalizedError.message,
        // A notice the recovered state carries says why the change failed: it comes first.
        message: recovered?.notice ? `${recovered.notice} ${message}` : message,
        retry
      });
    });
    return { ok: false, error: normalizedError };
  }

  /**
   * Re-read the Python session without refitting. A notebook-side change may leave the
   * revision equal while the selection or structure moved, so the snapshot is accepted at an
   * equal revision and the visible evidence is re-requested at once.
   *
   * @returns {Promise<RereadResult>}
   */
  async function refreshFromPython() {
    if (noteSave && !(await afterNoteSave())) return skippedMutation(NOTE_NOT_SAVED);
    if (held()) return skippedMutation(ALREADY_RUNNING);
    const made = viewsMade;
    await sendUnsentView();
    let candidate;
    try {
      candidate = await client.getState();
    } catch (value) {
      return { ok: false, error: normalizeError(value) };
    }
    if (!isEditorSnapshot(candidate)) {
      return { ok: false, error: new Error("Python returned an editor state this page cannot read.") };
    }
    const snapshot = /** @type {EditorSnapshot} */ (candidate);
    // commitRemote lapses what moved: a new model or waiting list its reports, a job result the
    // job reports. A re-read of an unchanged session keeps every report. An older snapshot is
    // not taken.
    let taken = false;
    store.update((state) => {
      const committed = commitRemote(state, snapshot);
      taken = committed.remote.snapshot === snapshot;
      return withNotice(withLatestView(committed, made), snapshot);
    });
    void Promise.resolve(scheduleVisibleEvidence(snapshot.model_revision, { immediate: true }))
      .catch(() => {});
    return { ok: true, snapshot, taken };
  }

  /**
   * Re-read the Python session once no mutation is running. A job that
   * publishes while a mutation runs is missing from that mutation's snapshot,
   * and refreshFromPython is skipped while it runs, so this waits for the
   * mutation to settle first.
   *
   * @returns {Promise<RereadResult>}
   */
  async function refreshFromPythonWhenIdle() {
    if (held()) {
      await new Promise((resolve) => {
        const unsubscribe = store.subscribe(
          (state) => state.request.mutation.status,
          (status) => {
            if (status === "running") return;
            unsubscribe();
            resolve(undefined);
          }
        );
      });
    }
    return refreshFromPython();
  }

  /** @returns {Promise<EditorSnapshot>} */
  async function initialize() {
    const snapshot = /** @type {EditorSnapshot} */ (await client.getState());
    store.update((state) => withNotice(commitRemote(state, snapshot), snapshot));
    // A report opened before the first snapshot waited for it.
    void drainReports();
    return snapshot;
  }

  /** @param {MutationDescriptor} descriptor @returns {Promise<ActionResult>} */
  async function executeStateMutation(descriptor) {
    if (descriptor.path === NOTE_PATH) return saveNote(descriptor);
    if (noteSave && !(await afterNoteSave())) return skippedMutation(NOTE_NOT_SAVED);
    return runStateMutation(descriptor, true);
  }

  /**
   * Post a state mutation and commit the snapshot it answers with. One that
   * holds the editor runs alone; a note's save leaves the editor idle.
   * @param {MutationDescriptor} descriptor @param {boolean} holdsEditor
   * @returns {Promise<ActionResult>}
   */
  async function runStateMutation({ name, path, payload }, holdsEditor) {
    if (held()) return heldMutation();

    const previousSnapshot = store.getState().remote.snapshot;
    const previousRevision = previousSnapshot?.model_revision ?? -1;
    const descriptor = { name, path, payload: snapshotPayload(payload) };
    store.update((state) => moved(
      state, holdsEditor ? { type: "hold", operation: name, blocking: false } : { type: "pass" }
    ));

    const made = viewsMade;
    if (holdsEditor && !(await sendUnsentView())) {
      return recoverMutation(new Error(VIEW_NOT_SENT), name, descriptor);
    }

    /** @type {EditorSnapshot} */
    let snapshot;
    try {
      snapshot = stateOf(await client.postJSON(path, descriptor.payload));
    } catch (value) {
      return recoverMutation(value, name, descriptor);
    }

    store.update(
      (state) => moved(withLatestView(commitRemote(state, snapshot), made), settled(snapshot))
    );
    try {
      if (snapshot.model_revision !== previousRevision) {
        void Promise.resolve(scheduleVisibleEvidence(snapshot.model_revision)).catch(() => {});
      } else if (waitingListChanged(previousSnapshot, snapshot)) {
        // Undo or Redo of a waiting change: the model is as it was, but a
        // report showing the waiting list went stale (commitRemote).
        void Promise.resolve(
          scheduleVisibleEvidence(snapshot.model_revision, { immediate: true, onlyStale: true })
        ).catch(() => {});
      }
    } catch {
      // Evidence refresh is independent of the already-confirmed mutation.
    }
    return { ok: true, snapshot };
  }

  /**
   * Hold the editor, under the busy overlay, for work that runs outside the standard mutation
   * path (such as Free levels, fixed-offset refits and distribution profiling): no other change
   * starts until it is answered.
   * @template T
   * @param {{name:string, detail?:string}} what the overlay's title and the line beneath it
   * @param {()=>Promise<T>} work
   * @returns {Promise<{ok:true, value:T}|{ok:false, skipped?:boolean, error:Error}>}
   */
  async function holdEditor({ name, detail }, work) {
    if (noteSave && !(await afterNoteSave())) return skippedMutation(NOTE_NOT_SAVED);
    if (held()) return heldMutation();
    /** @type {{ok:true, value:T}|{ok:false, error:Error}} */
    let result;
    try {
      store.update((state) => moved(state, { type: "hold", operation: name, blocking: true, detail }));
      result = { ok: true, value: await work() };
    } catch (value) {
      result = { ok: false, error: normalizeError(value) };
    }
    try {
      store.update((state) => moved(state, { type: "settle" }));
    } catch {
      // The store installs the settled state before reporting listener failures.
    }
    return result;
  }

  /**
   * @param {StructuralMutationDescriptor} descriptor
   * @returns {Promise<StructuralActionResult>}
   */
  async function executeStructuralMutation({
    name,
    path,
    payload,
    blocking = true,
    onRequestSettled = () => {},
    onPrimaryCommitted = () => {},
    onPaintSettled = () => {}
  }) {
    if (noteSave && !(await afterNoteSave())) return skippedMutation(NOTE_NOT_SAVED);
    if (held()) return heldMutation();

    const previousRevision = store.getState().remote.snapshot?.model_revision ?? -1;
    const requestPayload = snapshotPayload(payload);
    store.update((state) => moved(state, { type: "hold", operation: name, blocking }));

    const made = viewsMade;
    if (!(await sendUnsentView())) {
      await notifyTimingHook(onRequestSettled);
      return recoverMutation(new Error(VIEW_NOT_SENT), name, null, true);
    }

    /** @type {StructuralTransitionEnvelope} */
    let envelope;
    /** @type {unknown} */
    let response;
    try {
      response = await client.postJSON(path, requestPayload);
      for (let job = refitJob(response); job?.status === "running" && !job.cancel_requested; job = refitJob(response)) {
        const news = job;
        store.update((state) => moved(state, { type: "job", job: news }));
        const level_display = selectSummaryLevelDisplay(store.getState());
        response = await answered(() => client.postJSON(path, { ...requestPayload, level_display, job_id: news.job_id }));
      }
    } catch (value) {
      await notifyTimingHook(onRequestSettled);
      return recoverMutation(value, name, null, isRefusal(value));
    }
    await notifyTimingHook(onRequestSettled);
    if (refitJob(response)) {
      finishStructuralMutation(null);
      return skippedMutation("The refit was stopped.");
    }
    try {
      envelope = structuralEnvelope(response);
    } catch (value) {
      return recoverMutation(value, name, null);
    }

    const stateBeforeCommit = store.getState();
    try {
      store.update((state) => withLatestView(commitStructuralTransition(state, envelope), made));
    } catch (value) {
      if (store.getState() === stateBeforeCommit) return recoverMutation(value, name, null);
      finishStructuralMutation(STRUCTURAL_REFRESH_INCOMPLETE);
      return { ok: true, envelope };
    }
    await notifyTimingHook(onPrimaryCommitted);
    try {
      await waitForPaint();
    } catch {
      finishStructuralMutation(STRUCTURAL_REFRESH_INCOMPLETE);
      return { ok: true, envelope };
    }
    await notifyTimingHook(onPaintSettled);
    finishStructuralMutation(envelope.state.notice ?? null);
    // A staged change leaves the model, so its evidence, as it was.
    if (envelope.state.model_revision !== previousRevision) {
      try {
        void Promise.resolve(scheduleVisibleEvidence(envelope.state.model_revision, {
          immediate: true,
          summaryCommitted: true
        })).catch(() => {});
      } catch {
        // Evidence refresh cannot change an authoritative structural success.
      }
    }
    return { ok: true, envelope };
  }

  /**
   * Refresh one evidence panel. Returns true only when the latest success is accepted.
   * Errors and stale responses resolve false and never throw. A check takes its turn in the
   * report queue, asked as `/report` names it, so Python answers one check at a time.
   *
   * @param {EvidenceKey} panel
   * @param {string} path
   * @param {Record<string, unknown>} payload
   * @returns {Promise<boolean>}
   */
  function refreshEvidence(panel, path, payload) {
    return isCheckKey(panel) ? queueReport(panel) : askEvidence(panel, path, payload).then(accepted);
  }

  /**
   * Send one evidence request now and settle its answer; every panel's request ends here. A
   * check the lane gave away to another window's check (`displaced`) is left waiting, for the
   * queue to ask again.
   *
   * @param {EvidenceKey} panel
   * @param {string} path
   * @param {Record<string, unknown>} payload
   * @returns {Promise<'accepted'|'refused'|'displaced'>}
   */
  async function askEvidence(panel, path, payload) {
    const requestPayload = snapshotPayload(payload);
    let revision = -1;
    /** @type {string|null} */
    let inForce = null;
    let sequence = 0;
    store.update((state) => {
      revision = selectModelRevision(state);
      inForce = state.remote.snapshot?.in_force ?? null;
      sequence = state.request.nextSequence;
      const begun = beginEvidence(
        state,
        panel,
        revision,
        sequence,
        { path, payload: requestPayload },
        inForce
      );
      return {
        ...begun,
        request: {
          ...begun.request,
          nextSequence: sequence + 1
        }
      };
    });
    const requestBody = {
      ...requestPayload,
      model_revision: revision,
      ...(inForce === null ? {} : { in_force: inForce }),
      request_sequence: sequence
    };

    try {
      const response = await client.postJSON(path, requestBody);
      // The answer names the model it describes; without a token, its revision.
      const forAnotherModel = !isRecord(response) || (
        inForce === null
          ? Number(response.model_revision) !== revision
          : response.in_force !== inForce
      );
      if (
        isCheckKey(panel) && isRecord(response) && response.status === "displaced" &&
        !forAnotherModel && Number(response.request_sequence) === sequence
      ) {
        return "displaced";
      }
      if (
        !isRecord(response) ||
        response.status === "superseded" ||
        forAnotherModel ||
        Number(response.request_sequence) !== sequence
      ) {
        const message = isRecord(response) && response.status === "superseded"
          ? "Evidence request was superseded. Retry to refresh this panel."
          : "Evidence response did not match the current request. Retry to refresh this panel.";
        store.update((state) => failEvidence(state, panel, revision, sequence, message));
        return "refused";
      }
      let accepted = false;
      store.update((state) => {
        const completed = completeEvidence(state, panel, revision, sequence, response, inForce);
        accepted = completed !== state;
        if (
          accepted && panel === "summary" && typeof response.notice === "string" &&
          completed.request.mutation.status === "idle"
        ) {
          return moved(completed, { type: "notice", message: response.notice });
        }
        return completed;
      });
      return accepted ? "accepted" : "refused";
    } catch (value) {
      const error = normalizeError(value);
      const message = isCheckKey(panel) && unanswered(error) ? CHECK_UNANSWERED : error.message;
      store.update((state) => failEvidence(state, panel, revision, sequence, message));
      return "refused";
    }
  }

  /**
   * Debounce cacheable evidence independently for each panel. A check joins the report queue
   * after its shared debounce instead.
   *
   * @param {EvidenceKey} panel
   * @param {string} path
   * @param {Record<string, unknown>} payload
   * @param {{immediate?:boolean}} [options]
   */
  function schedulePanelEvidence(panel, path, payload, { immediate = false } = {}) {
    if (isCheckKey(panel)) {
      scheduleReports([panel], { immediate });
      return;
    }
    const requestPayload = snapshotPayload(payload);
    if (evidenceTimers.has(panel)) {
      clearTimer(evidenceTimers.get(panel));
      evidenceTimers.delete(panel);
    }
    const invoke = () => {
      evidenceTimers.delete(panel);
      void askEvidence(panel, path, requestPayload);
    };
    if (immediate) {
      invoke();
      return;
    }
    evidenceTimers.set(panel, setTimer(invoke, EVIDENCE_DEBOUNCE_MS));
  }

  /**
   * The queued report to ask next: the first the page shows, else the first queued.
   * @returns {[ReportKey, ReportTurn]}
   */
  function nextQueued() {
    const shown = selectVisibleEvidencePanels(store.getState());
    for (const entry of reportQueue) if (shown.includes(entry[0])) return entry;
    return /** @type {[ReportKey, ReportTurn]} */ (reportQueue.entries().next().value);
  }

  /**
   * Ask `panel` for its `turn`, whose request takes `sequence`, and end the turn: settled, or
   * deferred where the lane gave the request away.
   * @param {ReportKey} panel @param {ReportTurn} turn @param {number} sequence
   */
  async function serveTurn(panel, turn, sequence) {
    const outcome = await askEvidence(panel, "/report", reportRequest(panel));
    if (outcome === "displaced") deferTurn(panel, turn, sequence);
    else settleTurn(panel, turn);
  }

  /**
   * Whether `panel`'s `turn` sends a request now: a turn the lane displaced, while its request
   * still waits; a body asked on open only while it is `queued`, which an edit lapses
   * (state/store.js `EVIDENCE`), so the request asks about the model it was queued for; and any
   * other report while the page holds nothing current for it.
   * @param {EditorState} state @param {ReportKey} panel @param {ReportTurn} turn
   */
  function turnDue(state, panel, turn) {
    const { status } = evidenceAt(state, panel);
    if (turn.displaced > 0 && status === "updating") return true;
    return isOnOpenKey(panel) ? status === "queued" : selectReportNeedsAsk(state, panel);
  }

  /**
   * Ask each queued report in turn, those the page shows first, skipping one whose turn is not
   * due (`turnDue`); a turn the lane displaced asks again for the request it still waits on.
   * A report asked on open runs on Python's own lane for it, so the drain sends it and moves on
   * without waiting for its answer. Before the first snapshot the queue waits, and `initialize`
   * resumes it; every caller waiting on a turn the drain cannot serve is answered false, as a
   * direct request that cannot ask is.
   */
  async function drainReports() {
    if (reportsDraining) return;
    reportsDraining = true;
    try {
      while (reportQueue.size > 0 && store.getState().remote.snapshot !== null) {
        const [panel, turn] = nextQueued();
        reportQueue.delete(panel);
        const state = store.getState();
        // An added graph the choice no longer holds has nothing left to ask for.
        if (!choiceHolds(state, panel) || !turnDue(state, panel, turn)) {
          settleTurn(panel, turn);
          continue;
        }
        reportAskedAt.set(panel, sessionKey(state.remote.snapshot));
        // askEvidence gives its request the next sequence as it begins, before its first await.
        const served = serveTurn(panel, turn, state.request.nextSequence);
        if (!isOnOpenKey(panel)) await served;
      }
      if (store.getState().remote.snapshot === null) {
        for (const turn of reportQueue.values()) turn.waiters.splice(0).forEach((resolve) => resolve(false));
      }
    } finally {
      reportsDraining = false;
    }
  }

  /**
   * Answer each caller waiting on `panel`'s `turn` once it is over: whether it is now current.
   * @param {ReportKey} panel @param {ReportTurn} turn
   */
  function settleTurn(panel, turn) {
    const current = evidenceAt(store.getState(), panel).status === "current";
    for (const resolve of turn.waiters.splice(0)) resolve(current);
    answerOnOpen(panel);
  }

  /**
   * Whether request `sequence` is still `panel`'s and still waits: no answer, failure, lapse or
   * newer request has ended it.
   * @param {ReportKey} panel @param {number} sequence
   */
  function stillOwned(panel, sequence) {
    const { status, sequence: held } = evidenceAt(store.getState(), panel);
    return held === sequence && status === "updating";
  }

  /**
   * Whether `panel`, whose request `sequence` the check lane gave away, is still to be asked: the
   * request is still the panel's and the page shows it.
   * @param {ReportKey} panel @param {number} sequence
   */
  function stillWaiting(panel, sequence) {
    return stillOwned(panel, sequence) && selectVisibleEvidencePanels(store.getState()).includes(panel);
  }

  /**
   * The check lane gave `panel`'s request `sequence` to another window's check. While that
   * request is still the panel's and the page shows the check, its turn is queued again, for the
   * model then in force, after a wait that doubles each time, and after `DISPLACED_ASKS` waits
   * the check waits for Retry. A check the page no longer shows is deferred, to be asked once it
   * is shown. A request something else ended (a lapse, an answer, a newer request) leaves the
   * check to whatever ended it. What a snapshot changes beside the model (a staged change, a job)
   * does not end the request, so the check is never left waiting with nothing to ask it.
   * @param {ReportKey} panel @param {ReportTurn} turn @param {number} sequence
   */
  function deferTurn(panel, turn, sequence) {
    const leave = () => {
      if (stillOwned(panel, sequence)) {
        const { revision } = evidenceAt(store.getState(), panel);
        store.update((state) => deferEvidence(state, panel, revision ?? -1, sequence));
      }
      settleTurn(panel, turn);
    };
    if (!stillWaiting(panel, sequence)) return leave();
    if (turn.displaced >= DISPLACED_ASKS) {
      const { revision } = evidenceAt(store.getState(), panel);
      store.update((state) => failEvidence(state, panel, revision ?? -1, sequence, DISPLACED_GAVE_UP));
      return settleTurn(panel, turn);
    }
    const wait = Math.min(EVIDENCE_DEBOUNCE_MS * 2 ** turn.displaced, DISPLACED_WAIT_MAX_MS);
    setTimer(() => {
      if (!stillWaiting(panel, sequence)) return leave();
      const queued = reportQueue.get(panel);
      const displaced = turn.displaced + 1;
      if (queued) {
        queued.waiters.push(...turn.waiters);
        queued.displaced = displaced;
      } else {
        reportQueue.set(panel, { waiters: turn.waiters, displaced });
      }
      void drainReports();
    }, wait);
  }

  /**
   * Queue reports to ask of Python, after one shared debounce unless `immediate`. A report
   * already queued keeps its place, and one queued while others are asked waits its turn.
   *
   * @param {readonly ReportKey[]} panels
   * @param {{immediate?:boolean}} [options]
   */
  function scheduleReports(panels, { immediate = false } = {}) {
    for (const panel of panels) queuedTurn(panel);
    if (reportTimer !== null) {
      clearTimer(reportTimer);
      reportTimer = null;
    }
    const start = () => {
      reportTimer = null;
      void drainReports();
    };
    if (immediate) {
      start();
      return;
    }
    reportTimer = setTimer(start, EVIDENCE_DEBOUNCE_MS);
  }

  /**
   * Ask every report and graph the page shows, an added graph's as a default check's, at once or
   * after the shared debounce: one the page holds for this model, and one asked on open
   * (`ON_OPEN_REPORTS`) that `askOnOpen` has not queued, is skipped by its turn (`turnDue`). With
   * `onlyStale`, only those `selectReportNeedsAsk` names are queued, a failed one among them.
   * @param {{immediate?:boolean, onlyStale?:boolean}} [options]
   * @returns {void}
   */
  function askVisibleReports({ immediate = true, onlyStale = false } = {}) {
    const state = store.getState();
    const reports = selectVisibleEvidencePanels(state)
      .filter(isReportKey)
      .filter((panel) => !onlyStale || selectReportNeedsAsk(state, panel));
    // An empty ask at once still drains the queue now; an empty debounced one leaves its timer.
    if (reports.length > 0 || immediate) scheduleReports(reports, { immediate });
  }

  /**
   * `panel`'s queued turn, queued now when it has none.
   * @param {ReportKey} panel @returns {ReportTurn}
   */
  function queuedTurn(panel) {
    const held = reportQueue.get(panel);
    if (held) return held;
    /** @type {ReportTurn} */
    const turn = { waiters: [], displaced: 0 };
    reportQueue.set(panel, turn);
    return turn;
  }

  /**
   * Queue `panel` at once and answer, when its queued turn is over, whether it is current.
   * @param {ReportKey} panel @returns {Promise<boolean>}
   */
  function queueReport(panel) {
    return new Promise((resolve) => {
      queuedTurn(panel).waiters.push(resolve);
      scheduleReports([panel], { immediate: true });
    });
  }

  /**
   * Ask a body asked on open (`ON_OPEN_REPORTS`), as the analyst opening its view, Update or
   * Retry does. One queued or computing is joined; any other is queued for the model in force
   * (state/store.js `EVIDENCE`, where one the page holds for this model takes no `queue`), and the
   * queue sends it only while it is still queued (`turnDue`), so a current one is not asked again
   * and an edit before then leaves it for Update. Answers, when a turn of it ends with it neither
   * queued nor computing, whether it is current (`answerOnOpen`); a key not asked on open, one the
   * choice does not hold, or any before the first snapshot is answered false and sends nothing.
   * @param {ReportKey} key @returns {Promise<boolean>}
   */
  function askOnOpen(key) {
    const state = store.getState();
    if (!isOnOpenKey(key) || !choiceHolds(state, key) || state.remote.snapshot === null) {
      return Promise.resolve(false);
    }
    const { status } = evidenceAt(state, key);
    const ended = onOpenEnd(key);
    if (status !== "queued" && status !== "updating") {
      store.update((next) => queueEvidence(next, key));
      scheduleReports([key], { immediate: true });
    }
    return ended;
  }

  /**
   * The answer the callers of askOnOpen for `key` wait on, made by the first of them.
   * @param {ReportKey} key @returns {Promise<boolean>}
   */
  function onOpenEnd(key) {
    const held = onOpenAsks.get(key);
    if (held) return held.ended;
    /** @type {(current:boolean)=>void} */
    let end = () => {};
    const ended = new Promise((resolve) => { end = resolve; });
    onOpenAsks.set(key, { ended, end });
    return ended;
  }

  /**
   * Answer the callers of askOnOpen for `key`, as a turn of it ends: whether it is current, once
   * it is neither queued nor computing. A turn lapsed in the queue ends there; one sent ends with
   * its reply, which an undo may let land; a newer ask still out answers them when it ends.
   * @param {ReportKey} key
   */
  function answerOnOpen(key) {
    const asked = onOpenAsks.get(key);
    const { status } = evidenceAt(store.getState(), key);
    if (asked === undefined || status === "queued" || status === "updating") return;
    onOpenAsks.delete(key);
    asked.end(status === "current");
  }

  /**
   * Ask the body the view on screen draws, where it is asked on open (`askOnOpen`): the analyst
   * opening the view, choosing a mode that draws one, Update, or a retarget of the graph shown,
   * made here or in another window (`takeGraphChoice`).
   * @returns {Promise<boolean>}
   */
  function askShownOnOpen() {
    const state = store.getState();
    const view = state.view.activeView;
    return isAddedGraphKey(view) ? askOnOpen(drawnKey(state, view)) : Promise.resolve(false);
  }

  /**
   * Take the graph choice another window stored. A load that moves the view on screen is that
   * window's retarget of the graph shown here (state/graph_choice.js), and asks the body the view
   * then draws on open, as a retarget made here does; any other load asks nothing.
   * @param {unknown} value the choice as stored
   */
  function takeGraphChoice(value) {
    const before = store.getState().view.activeView;
    store.update((state) => withGraphChoice(state, { type: "load", value }));
    if (store.getState().view.activeView !== before) void askShownOnOpen();
  }

  /** @param {readonly ReportName[]} [names] every report by default @returns {void} */
  function lapseReports(names) {
    store.update((state) => lapseReportEvidence(state, names));
  }

  /**
   * The reports the page shows that hold nothing current and wait for nothing: `idle`, or
   * `stale` with no request in flight (a request a lapse superseded is not), not queued, and not
   * yet asked at the session's key. A report whose request failed (an error, or a payload kept
   * over one) is left to Retry, so a failing report is never asked in a loop. One asked on open
   * is queued with the rest, and its turn sends nothing until the analyst asks it (`turnDue`).
   * @param {EditorState} state
   * @returns {ReportKey[]}
   */
  function reportsLeftStale(state) {
    const snapshot = state.remote.snapshot;
    if (snapshot === null) return [];
    const waiting = selectVisibleEvidencePanels(state).filter(isReportKey).filter((panel) => {
      const { status, error } = evidenceAt(state, panel);
      return (status === "idle" || (status === "stale" && error === null)) && !reportQueue.has(panel);
    });
    if (waiting.length === 0) return waiting;
    const key = sessionKey(snapshot);
    return waiting.filter((panel) => reportAskedAt.get(panel) !== key);
  }

  // A graph the choice no longer holds has lost its evidence, so its last ask goes too: added
  // again, it is asked afresh.
  store.subscribe(
    (state) => state.view.graphChoice,
    () => {
      const state = store.getState();
      for (const panel of reportAskedAt.keys()) if (!choiceHolds(state, panel)) reportAskedAt.delete(panel);
    }
  );

  // Whatever change left a report the page shows stale with nothing asked (a staged change, an
  // answer or a recovery at the same revision that superseded its request), it joins the queue
  // after the shared debounce, which a change that asks at once overtakes.
  store.subscribe(
    reportsLeftStale,
    (panels) => {
      if (panels.length > 0) scheduleReports(panels);
    },
    (/** @type {ReportKey[]} */ next, /** @type {ReportKey[]} */ previous) =>
      next.join() === previous.join()
  );

  /**
   * A background job finished, and `reports` show what it changed. The page re-reads Python,
   * so its snapshot holds the job's result as the other windows' do. Whichever snapshot first
   * brought that result, this re-read's or an earlier answer's, lapsed the job reports as it
   * was committed (commitRemote), so a re-read the page took needs no other invalidation. A
   * re-read that failed, was skipped or was refused lapses `reports` here and asks for the open
   * one.
   *
   * @param {string} _kind the job's kind, `cv` or `final_fit`
   * @param {readonly ReportName[]} reports
   * @returns {Promise<void>}
   */
  async function settleJob(_kind, reports) {
    const reread = await refreshFromPythonWhenIdle();
    if (reread.ok && reread.taken) return;
    lapseReports(reports);
    const open = selectVisibleEvidencePanels(store.getState()).filter(isReportName);
    scheduleReports(open, { immediate: true });
  }

  /** @returns {Promise<ActionResult>} */
  function retryMutation() {
    const retry = store.getState().request.recovery?.retry;
    if (!retry) {
      return Promise.resolve(skippedMutation("No failed editor mutation is available to retry."));
    }
    return executeStateMutation(retry);
  }

  /**
   * Ask a failed or lapsed panel again. A report takes its turn in the queue, so Python
   * still answers one report at a time; a body asked on open is asked as Update asks it.
   *
   * @param {EvidenceKey} panel @returns {Promise<boolean>}
   */
  function retryEvidence(panel) {
    if (isOnOpenKey(panel)) return askOnOpen(/** @type {ReportKey} */ (panel));
    const retry = evidenceAt(store.getState(), panel).retry;
    if (!retry) return Promise.resolve(false);
    return isReportKey(panel) ? queueReport(panel) : askEvidence(panel, retry.path, retry.payload).then(accepted);
  }

  /** @returns {void} */
  function dismissRecovery() {
    store.update((state) => moved(state, { type: "dismiss" }));
  }

  /**
   * A refusal, or a note, that changed nothing, in the alert with no Retry.
   * @param {string} message @returns {void}
   */
  function showNotice(message) {
    store.update((state) => moved(state, { type: "notice", message }));
  }

  /**
   * Picks a rule or an end with the point selection cleared, or clears the pick.
   * @param {import('./subject.js').SubjectEvent} event @returns {void}
   */
  function moveSubject(event) {
    const term = "term" in event ? event.term : null;
    if (term !== null) setSelection(term, []);
    store.update((state) => withSubject(state, event));
  }

  /** @param {Partial<EditorState['view']>} patch @returns {void} */
  function patchView(patch) {
    store.update((state) => patchViewState(state, patch));
  }

  return {
    initialize,
    refreshFromPython,
    refreshFromPythonWhenIdle,
    setSelection,
    moveSubject,
    setActiveTerm,
    settleJob,
    executeStateMutation,
    executeStructuralMutation,
    holdEditor,
    refreshEvidence,
    schedulePanelEvidence,
    scheduleReports,
    askVisibleReports,
    askOnOpen,
    askShownOnOpen,
    takeGraphChoice,
    lapseReports,
    retryMutation,
    retryEvidence,
    dismissRecovery,
    showNotice,
    patchView
  };
}
