// @ts-check
import {
  EVIDENCE_PANELS, REPORT_NAMES, REPORT_VIEWS, createEmptyEvidenceState, isGraphEvidenceKey
} from "../api/contracts.js";
import { initialCompareView } from "./compare_view.js";
import { NO_SUBJECT, followSnapshot } from "./subject.js";
import { holdsGraph, initialGraphView } from "./graph_choice.js";
import { defineMachine } from "./machine.js";
import { createRiskProfiles } from "./risk.js";
import { followFeature, showFeature } from "./feature_view.js";
import { evidenceAt } from "./selectors.js";

/** @typedef {import('../api/contracts.js').EditorSnapshot} EditorSnapshot */
/** @typedef {import('../api/contracts.js').EditorState} EditorState */
/** @typedef {import('../api/contracts.js').EvidencePanel} EvidencePanel */
/** @typedef {import('../api/contracts.js').EvidenceKey} EvidenceKey */
/** @typedef {import('../api/contracts.js').AddedGraphKey} AddedGraphKey */
/** @typedef {import('../api/contracts.js').EvidenceState} EvidenceState */
/** @typedef {import('../api/contracts.js').EvidenceStatus} EvidenceStatus */
/** @typedef {import('../api/contracts.js').ReportName} ReportName */
/** @typedef {import('../api/contracts.js').StructuralTransitionEnvelope} StructuralTransitionEnvelope */
/** @typedef {import('../api/contracts.js').TermPayload} TermPayload */

/** @param {EditorSnapshot|null} snapshot @returns {EditorState} */
export function createInitialEditorState(snapshot = null) {
  return {
    remote: { snapshot, summary: null, chartEpoch: 0 },
    view: {
      feature: { kind: "term", name: snapshot?.selected_term || "" },
      activeView: "editor",
      mode: "select",
      termView: "chart",
      showCi: false,
      showContrib: false,
      freeLevels: null,
      showFreeLevels: false,
      showUnsmoothed: false,
      compareOriginal: false,
      highlightOutside: false,
      thresholdReading: "luck",
      checkViewport: {},
      risks: createRiskProfiles(),
      unsmoothed: {},
      summaryLevelDisplay: "expanded",
      zoomByTerm: {},
      groupModeByTerm: {},
      inspectorPane: "summary",
      inspectorOpen: true,
      preview: null,
      selectionAnchor: null,
      selectionSpan: null,
      subject: NO_SUBJECT,
      ...initialGraphView(),
      ...initialCompareView()
    },
    request: {
      mutation: { status: "idle", operation: null, error: null },
      evidence: /** @type {Record<EvidencePanel, EvidenceState>} */ (Object.fromEntries(
        EVIDENCE_PANELS.map((panel) => [panel, createEmptyEvidenceState()])
      )),
      graphEvidence: {},
      recovery: null,
      nextSequence: 1
    }
  };
}

/**
 * Creates a synchronous store for immutable editor state. Update callbacks must treat their
 * input as immutable and return that same reference for a no-op. State commits, selector
 * comparisons, and listener notifications all finish before `update` returns. Listener-driven
 * nested updates run immediately, after the triggering subscription's cached value is updated.
 * A listener failure does not starve later subscriptions; the first failure is rethrown after
 * all remaining notifications have been attempted.
 *
 * @param {EditorState} initialState
 */
export function createEditorStore(initialState) {
  let state = initialState;
  /** @type {Set<any>} Internal erasure; the public subscribe method remains generic. */
  const subscriptions = new Set();

  /**
   * Applies an immutable state update and synchronously notifies changed subscriptions.
   *
   * @param {(state: EditorState) => EditorState} updater Treat state as immutable and return it
   * unchanged when the update is a no-op.
   */
  function update(updater) {
    const previous = state;
    const next = updater(previous);
    if (next === previous) return;
    state = next;
    let firstListenerError;
    let listenerFailed = false;
    for (const subscription of subscriptions) {
      const selected = subscription.selector(state);
      if (!subscription.equals(selected, subscription.value)) {
        const oldValue = subscription.value;
        subscription.value = selected;
        try {
          subscription.listener(selected, oldValue);
        } catch (error) {
          if (!listenerFailed) {
            listenerFailed = true;
            firstListenerError = error;
          }
        }
      }
    }
    if (listenerFailed) throw firstListenerError;
  }

  /**
   * Subscribes synchronously to one selected value. Equality receives the next selected value
   * followed by the previous one. The cached value is replaced before the listener runs, so a
   * listener-triggered nested update runs immediately against current state without replaying the
   * outer value. Subscriptions added or removed by a listener take effect immediately.
   *
   * @template T
   * @param {(state: EditorState) => T} selector
   * @param {(nextSelected: T, previousSelected: T) => void} listener
   * @param {(nextSelected: T, previousSelected: T) => boolean} [equals]
   * @returns {() => void}
   */
  function subscribe(selector, listener, equals = Object.is) {
    const subscription = { selector, listener, equals, value: selector(state) };
    subscriptions.add(subscription);
    return () => {
      subscriptions.delete(subscription);
    };
  }

  return {
    getState: () => state,
    update,
    subscribe
  };
}

/** @param {EditorState} state @param {Partial<EditorState['view']>} patch */
export function patchView(state, patch) {
  return { ...state, view: { ...state.view, ...patch } };
}

/**
 * @param {EditorState} state
 * @param {string} term
 * @param {TermPayload} payload
 * @param {number[]} [selection]
 */
export function setPreviewTerm(state, term, payload, selection = []) {
  return patchView(state, { preview: { term, payload, selection: selection.slice() } });
}

/** @param {number[]} indices @returns {number[]} */
export function normalizeSelectionIndices(indices) {
  return [...new Set(indices)].sort((left, right) => left - right);
}

/** @param {number[]} left @param {number[]} right @returns {boolean} */
export function selectionIndicesEqual(left, right) {
  if (left.length !== right.length) return false;
  return left.every((value, index) => value === right[index]);
}

/**
 * The share of a term's weight that a selection holds, as Python computes it: from the
 * term's weights where any is positive, else from one per point.
 * @param {TermPayload} term @param {number} total @param {number[]} indices
 */
function selectedWeightShare(term, total, indices) {
  if (!(total > 0)) return 0;
  const weights = term.weights;
  const usable = weights?.length === term.n_points && weights.some((weight) => weight > 0);
  let selected = 0;
  for (const index of indices) selected += usable ? weights[index] : 1;
  return selected / total;
}

/** @param {TermPayload} term @param {number[]} indices @returns {TermPayload} */
function withSelectedShare(term, indices) {
  const { impact } = term;
  if (!impact) return term;
  const share = selectedWeightShare(term, impact.total_weight ?? 0, indices);
  if (impact.selected_weight_share === share) return term;
  return { ...term, impact: { ...impact, selected_weight_share: share } };
}

/**
 * Show a term and its selection. These are the page's to decide and need no reply: the
 * chart keeps its epoch, and createEditorActions tells Python in the background.
 * @param {EditorState} state @param {string} term @param {number[]} indices
 */
export function commitLocalView(state, term, indices) {
  const snapshot = state.remote.snapshot;
  const payload = snapshot?.terms[term];
  if (!snapshot || !payload) return state;
  const selection = normalizeSelectionIndices(indices);
  if (
    snapshot.selected_term === term &&
    state.view.feature.kind === "term" && state.view.feature.name === term &&
    selectionIndicesEqual(snapshot.selection[term] ?? [], selection)
  ) {
    return state;
  }
  return showFeature({
    ...state,
    remote: {
      ...state.remote,
      snapshot: {
        ...snapshot,
        selected_term: term,
        selection: { ...snapshot.selection, [term]: selection },
        terms: { ...snapshot.terms, [term]: withSelectedShare(payload, selection) }
      }
    }
  }, { kind: "term", name: term });
}

/** @param {EditorSnapshot|null} current @param {EditorSnapshot} incoming */
function isOlderGeneratedSnapshot(current, incoming) {
  const currentGeneration = current?.state_generation;
  const incomingGeneration = incoming.state_generation;
  return typeof currentGeneration === "number" &&
    typeof incomingGeneration === "number" &&
    Number.isInteger(currentGeneration) &&
    Number.isInteger(incomingGeneration) &&
    incomingGeneration < currentGeneration;
}

/** @param {EditorState} state */
function clearRemotePreviews(state) {
  return {
    ...state,
    view: { ...state.view, preview: null }
  };
}

/** @param {EditorState} state @param {number} revision */
function invalidatePriorEvidence(state, revision) {
  const evidence = { ...state.request.evidence };
  const graphEvidence = { ...state.request.graphEvidence };
  let changed = false;
  for (const panel of EVIDENCE_PANELS) {
    const current = evidence[panel];
    evidence[panel] = moveEvidence(current, { type: "lapse", revision }, state.remote.snapshot);
    changed ||= evidence[panel] !== current;
  }
  for (const key of /** @type {Array<AddedGraphKey|import('../api/contracts.js').FacetKey>} */ (Object.keys(graphEvidence))) {
    // A graph the choice no longer holds, or a facet of one, was kept only for its request,
    // which this lapses.
    if (!holdsGraph(state.view.graphChoice, key)) {
      delete graphEvidence[key];
      changed = true;
      continue;
    }
    const current = /** @type {EvidenceState} */ (graphEvidence[key]);
    graphEvidence[key] = moveEvidence(current, { type: "lapse", revision }, state.remote.snapshot);
    changed ||= graphEvidence[key] !== current;
  }
  if (!changed) return state.request;
  return { ...state.request, evidence, graphEvidence };
}


/**
 * Whether two snapshots wait for different changes. Undo and Redo of a
 * waiting change keep the model revision, so this is how a report that shows
 * the waiting list (the Cross-validation tab's chip and Run CV's reason)
 * learns it is out of date. A check reads only the model in force, so it stays.
 *
 * @param {EditorSnapshot|null} previous @param {EditorSnapshot} next
 */
export function waitingListChanged(previous, next) {
  /** @param {EditorSnapshot|null} snapshot */
  const ids = (snapshot) => (snapshot?.pending ?? []).map((step) => step.id).join(" ");
  return previous !== null && ids(previous) !== ids(next);
}

/**
 * The reports a background job changes: Cross-validation, Final fit and Smoothing search.
 * @type {readonly ReportName[]}
 */
export const JOB_REPORTS = Object.freeze(["cv", "final", "diagnose"]);

/**
 * What the job reports read beside the model, as a snapshot shows it: the jobs running, the
 * Final fit's state, and how many jobs have ended. A Run CV that ended, done, failed or
 * cancelled, shows only in the last, so a page that missed its end still sees this move.
 * @param {EditorSnapshot|null} snapshot
 * @returns {string}
 */
export function jobResultsKey(snapshot) {
  if (!snapshot) return "";
  return [
    (snapshot.jobs_running ?? []).map((job) => job.job_id).join(),
    snapshot.final_fit?.available ?? "",
    snapshot.final_fit?.stale ?? "",
    snapshot.results_generation ?? "",
  ].join("|");
}

/**
 * What two windows must agree on to show the same session: the model and the
 * one in force, what waits for Refit, and what the job reports read (the jobs
 * running, the Final fit, the jobs that ended). A selection is not in
 * it, so moving through the Editor tells nobody anything.
 * @param {EditorSnapshot|null} snapshot
 * @returns {string}
 */
export function sessionKey(snapshot) {
  if (!snapshot) return "";
  return [
    snapshot.model_revision,
    snapshot.in_force ?? "",
    (snapshot.pending ?? []).map((step) => step.id).join(),
    jobResultsKey(snapshot),
  ].join("|");
}

/**
 * Whether the job reports' part of the snapshot moved between two snapshots: a job started or
 * ended, or the Final fit's state changed.
 * @param {EditorSnapshot|null} previous @param {EditorSnapshot} next
 */
export function jobResultsMoved(previous, next) {
  return previous !== null && jobResultsKey(previous) !== jobResultsKey(next);
}

/**
 * Lapse the reports `names`, every report by default: what they show may have moved
 * though the model revision did not (a finished job, a waiting change undone).
 *
 * @param {EditorState} state @param {readonly ReportName[]} [names]
 * @returns {EditorState} `state` itself where no report moves
 */
export function lapseReports(state, names = REPORT_NAMES) {
  return names.reduce((next, name) => movePanel(next, name, { type: "lapse" }), state);
}

/**
 * The anchor is a source index, and a level reorder (a drag, its Undo or Redo,
 * Reset order) renumbers its term's levels. The anchor follows its level, as
 * the selection does, and goes when that level is gone.
 *
 * @param {EditorState['view']['selectionAnchor']} anchor
 * @param {EditorSnapshot|null} previous
 * @param {EditorSnapshot} next
 */
function anchorFollowingItsLevel(anchor, previous, next) {
  if (!anchor) return anchor;
  const before = previous?.terms?.[anchor.term]?.levels;
  const after = next.terms?.[anchor.term]?.levels;
  if (!Array.isArray(before) || !Array.isArray(after)) return anchor;
  const level = before[anchor.index];
  if (after[anchor.index] === level) return anchor;
  const index = after.indexOf(level);
  return index >= 0 ? { term: anchor.term, index } : null;
}

/** @param {EditorState} state @param {EditorSnapshot} snapshot */
export function commitRemote(state, snapshot) {
  if (isOlderGeneratedSnapshot(state.remote.snapshot, snapshot)) {
    return clearRemotePreviews(state);
  }
  const previousRevision = state.remote.snapshot?.model_revision;
  const modelRequest = previousRevision !== undefined && previousRevision !== snapshot.model_revision
    ? invalidatePriorEvidence(state, snapshot.model_revision)
    : waitingListChanged(state.remote.snapshot, snapshot)
      ? lapseReports(state, REPORT_VIEWS).request
      : state.request;
  // Whatever response carries it, a snapshot whose job results moved lapses the job reports.
  const request = jobResultsMoved(state.remote.snapshot, snapshot)
    ? lapseReports({ ...state, request: modelRequest }, JOB_REPORTS).request
    : modelRequest;
  const selectionAnchor = anchorFollowingItsLevel(
    state.view.selectionAnchor, state.remote.snapshot, snapshot
  );
  /** @type {EditorState} */
  const candidate = {
    ...state,
    remote: {
      snapshot,
      summary: state.remote.summary,
      chartEpoch: state.remote.chartEpoch + 1
    },
    view: { ...state.view, preview: null, selectionAnchor },
    request
  };
  return followSnapshot(followFeature(candidate), state);
}

/** @param {EditorState} state @param {StructuralTransitionEnvelope} envelope */
export function commitStructuralTransition(state, envelope) {
  const committed = commitRemote(state, envelope.state);
  if (committed.remote.snapshot !== envelope.state) return committed;
  const installed = movePanel(committed, "summary", {
    type: "install",
    revision: envelope.state.model_revision,
    inForce: envelope.state.in_force ?? null,
    payload: envelope.summary
  });
  return {
    ...installed,
    remote: { ...installed.remote, snapshot: envelope.state, summary: envelope.summary }
  };
}

/**
 * Whether evidence asked for at `revision`, about the model `inForce` names, describes `snapshot`.
 * Where the server names the model, the model decides: an undo gives back the token its edit
 * replaced, so evidence asked for before the edit describes the snapshot again. A snapshot
 * without a token is matched by its revision.
 *
 * @param {EditorSnapshot|null} snapshot @param {number} revision @param {string|null} inForce
 */
function describesSnapshot(snapshot, revision, inForce) {
  if (inForce !== null && typeof snapshot?.in_force === "string") {
    return inForce === snapshot.in_force;
  }
  return revision === snapshot?.model_revision;
}

/**
 * What happens to an evidence panel. `queue` holds a body asked on open for the model in force,
 * `revision` and `inForce`, until the report queue sends its request; `ask` sends a request,
 * which the panel then waits for;
 * `answer` and `fail` end the request they name by its `sequence` and by what it asked about;
 * `defer` ends one the check lane gave away to another window's check while the page no longer
 * shows the panel, which is asked again once it is shown;
 * `lapse` is a snapshot the panel no longer describes, by a new `revision` (a panel already at
 * that revision keeps its state) or, with none, by what moved at the same revision (a waiting
 * list, a finished job), which supersedes any request in flight; `install` puts in a
 * payload that came with the snapshot, as a structural change's summary does.
 * @typedef {{type:'queue', revision:number, inForce:string|null}
 *   |{type:'ask', revision:number, inForce:string|null, sequence:number,
 *     retry:{path:string, payload:Record<string, unknown>}}
 *   |{type:'answer', revision:number, inForce:string|null, sequence:number, payload:unknown}
 *   |{type:'fail', revision:number, sequence:number, error:unknown}
 *   |{type:'defer', revision:number, sequence:number}
 *   |{type:'lapse', revision?:number}
 *   |{type:'install', revision:number, inForce:string|null, payload:unknown}} EvidenceEvent
 */

/**
 * An evidence panel's lifecycle. A failure leaves a panel that shows nothing in `error`, and one
 * that shows an earlier payload `stale` with that payload kept (`fail_kept`). An answer lands
 * only while the panel waits for it, `updating`, or after the snapshot moved under it, `stale`:
 * an edit and its undo put back the model it was asked about. A panel `current` from a
 * structural change's summary takes no answer from the request that change overtook. A request
 * the check lane gave away is no failure: it is asked again while the page shows the panel, and
 * `defer` leaves it `stale`, with nothing to Retry, once it does not.
 *
 * A body asked on open (api/contracts.js `ON_OPEN_REPORTS`) waits `queued` for the model it was
 * asked about until its request is sent, and is sent only from there: an edit first lapses it
 * `stale`, so no later model is read without Update. It is never queued while `current`, since
 * the page holds it for this model, nor while `updating`, whose request it joins.
 */
export const EVIDENCE = defineMachine({
  name: "evidence",
  initial: /** @type {EvidenceStatus} */ ("idle"),
  moves: {
    idle: { queue: "queued", ask: "updating", install: "current" },
    queued: { ask: "updating", lapse: "stale" },
    updating: {
      ask: "updating", answer: "current", fail: "error", fail_kept: "stale", lapse: "stale",
      defer: "stale", install: "current"
    },
    current: { ask: "updating", lapse: "stale", install: "current" },
    stale: {
      queue: "queued", ask: "updating", answer: "current", fail: "error", fail_kept: "stale",
      lapse: "stale", install: "current"
    },
    error: { queue: "queued", ask: "updating", lapse: "stale", install: "current" }
  }
});

/**
 * The table's name for `event` on `evidence`: a failure over a payload the panel keeps is
 * `fail_kept`.
 * @param {EvidenceState} evidence @param {EvidenceEvent} event
 */
function evidenceMove(evidence, event) {
  return event.type === "fail" && evidence.payload !== null ? "fail_kept" : event.type;
}

/**
 * Make one move of an evidence panel.
 *
 * An answer lands only for the newest request (`sequence`) and only while the model that
 * request asked about, its own `inForce` captured when it was sent, describes `snapshot`. A
 * failure lands only for the newest request and only at the revision it was asked at: a
 * request overtaken by an edit, even one since undone, is asked again rather than shown as
 * failed.
 *
 * @param {EvidenceState} evidence @param {EvidenceEvent} event @param {EditorSnapshot|null} snapshot
 * @returns {EvidenceState} `evidence` itself where its state does not take the event, or the
 *   event is about another request or model
 */
export function moveEvidence(evidence, event, snapshot) {
  const target = EVIDENCE.next(evidence.status, evidenceMove(evidence, event));
  if (target === null) return evidence;
  switch (event.type) {
    case "queue":
      // A request still out keeps its sequence: queued, the panel takes no answer from it.
      return { ...evidence, status: target, revision: event.revision, inForce: event.inForce, error: null };
    case "ask":
      return {
        ...evidence,
        status: target,
        revision: event.revision,
        inForce: event.inForce,
        sequence: event.sequence,
        error: null,
        retry: event.retry
      };
    case "answer":
      if (
        event.sequence !== evidence.sequence ||
        !describesSnapshot(snapshot, event.revision, event.inForce)
      ) {
        return evidence;
      }
      return {
        ...evidence,
        status: target,
        // An answer asked for before an edit and its undo is current for the revision now held.
        revision: snapshot?.model_revision ?? event.revision,
        inForce: event.inForce,
        payload: event.payload,
        error: null,
        retry: null
      };
    case "fail":
      if (event.sequence !== evidence.sequence || event.revision !== snapshot?.model_revision) {
        return evidence;
      }
      return { ...evidence, status: target, error: String(event.error) };
    case "defer":
      if (event.sequence !== evidence.sequence || event.revision !== snapshot?.model_revision) {
        return evidence;
      }
      return { ...evidence, status: target, error: null };
    case "lapse":
      if (event.revision !== undefined && evidence.revision === event.revision) return evidence;
      // At the same revision a request in flight was asked about what moved, so its answer is
      // dropped: no request has sequence 0. Across revisions an undo can put back its model.
      return {
        ...evidence,
        status: target,
        sequence: event.revision === undefined ? 0 : evidence.sequence,
        error: null
      };
    case "install":
      return {
        ...evidence,
        status: target,
        revision: event.revision,
        inForce: event.inForce,
        payload: event.payload,
        error: null,
        retry: null
      };
  }
}

/**
 * Move one panel's evidence, or an added graph's, which is made on its first ask. An added graph
 * the choice no longer holds is never asked, and its evidence, kept only while its request is
 * out (state/graph_choice.js), goes once that request ends: its answer never lands.
 * @param {EditorState} state @param {EvidenceKey} panel @param {EvidenceEvent} event
 * @returns {EditorState} `state` itself where the panel does not move
 */
function movePanel(state, panel, event) {
  const current = evidenceAt(state, panel);
  const next = moveEvidence(current, event, state.remote.snapshot);
  if (next === current) return state;
  if (!isGraphEvidenceKey(panel)) {
    return { ...state, request: { ...state.request, evidence: { ...state.request.evidence, [panel]: next } } };
  }
  if (holdsGraph(state.view.graphChoice, panel)) {
    return { ...state, request: { ...state.request, graphEvidence: { ...state.request.graphEvidence, [panel]: next } } };
  }
  if (!(panel in state.request.graphEvidence) || next.status === "updating") return state;
  const { [panel]: _ended, ...graphEvidence } = state.request.graphEvidence;
  return { ...state, request: { ...state.request, graphEvidence } };
}

/**
 * Queue `panel`, a body asked on open, for the model in force: the report queue sends it only
 * while it is still `queued`.
 * @param {EditorState} state @param {EvidenceKey} panel
 * @returns {EditorState} `state` itself where the panel does not move, or there is no model yet
 */
export function queueEvidence(state, panel) {
  const snapshot = state.remote.snapshot;
  if (snapshot === null) return state;
  return movePanel(state, panel, {
    type: "queue", revision: snapshot.model_revision, inForce: snapshot.in_force ?? null
  });
}

/**
 * @param {EditorState} state
 * @param {EvidenceKey} panel
 * @param {number} revision
 * @param {number} sequence
 * @param {{path:string, payload:Record<string, unknown>}} retry
 * @param {string|null} [inForce] the snapshot's `in_force` when the request was made
 */
export function beginEvidence(state, panel, revision, sequence, retry, inForce = null) {
  return movePanel(state, panel, { type: "ask", revision, inForce, sequence, retry });
}

/**
 * @param {EditorState} state
 * @param {EvidenceKey} panel
 * @param {number} revision the revision the request was made at
 * @param {number} sequence
 * @param {unknown} payload
 * @param {string|null} [inForce] the `in_force` the request was made about
 */
export function completeEvidence(state, panel, revision, sequence, payload, inForce = null) {
  return movePanel(state, panel, { type: "answer", revision, inForce, sequence, payload });
}

/**
 * @param {EditorState} state
 * @param {EvidenceKey} panel
 * @param {number} revision the revision the request was made at
 * @param {number} sequence
 * @param {unknown} error
 */
export function failEvidence(state, panel, revision, sequence, error) {
  return movePanel(state, panel, { type: "fail", revision, sequence, error });
}

/**
 * End the request `sequence`, which the check lane gave away, with nothing failed: the panel
 * holds what it held, and is asked again once shown.
 * @param {EditorState} state @param {EvidenceKey} panel
 * @param {number} revision the revision the request was made at @param {number} sequence
 */
export function deferEvidence(state, panel, revision, sequence) {
  return movePanel(state, panel, { type: "defer", revision, sequence });
}
