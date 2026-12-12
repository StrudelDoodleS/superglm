// @ts-check
import {
  createEmptyEvidenceState, facetKey, isAddedGraphKey, isCheckReport, isGraphEvidenceKey, isGraphKind, isReportName,
  parseGraphKey
} from "../api/contracts.js";
import { overviewReports } from "./assess.js";
import { fallbackTerm } from "./feature_view.js";
import { shownGraphs } from "./graph_choice.js";

/** @typedef {import('../api/contracts.js').EditorState} EditorState */
/** @typedef {import('../api/contracts.js').EvidencePanel} EvidencePanel */
/** @typedef {import('../api/contracts.js').EvidenceState} EvidenceState */
/** @typedef {import('../api/contracts.js').ReportName} ReportName */
/** @typedef {import('../api/contracts.js').CheckReport} CheckReport */
/** @typedef {import('../api/contracts.js').GraphKind} GraphKind */
/** @typedef {import('../api/contracts.js').GraphKey} GraphKey */
/** @typedef {import('../api/contracts.js').EvidenceKey} EvidenceKey */
/** @typedef {import('../api/contracts.js').CheckInput} CheckInput */

/** @type {number[]} */
const EMPTY_SELECTION = [];
Object.freeze(EMPTY_SELECTION);

/** @param {EditorState} state */
export const selectSnapshot = (state) => state.remote.snapshot;

/** @param {EditorState} state */
export const selectModelRevision = (state) => state.remote.snapshot?.model_revision ?? -1;

/**
 * The term the chart shows, which the term tools, the selection, the summary's follow, the rating
 * table and the distribution panel act on; "" while an interaction is shown, when they act on none.
 * @param {EditorState} state
 */
export function selectActiveTermName(state) {
  const snapshot = selectSnapshot(state);
  const { kind, name } = state.view.feature;
  return !snapshot || kind === "interaction" ? "" : fallbackTerm(snapshot, name);
}

/** @param {EditorState} state */
export function selectCurrentTerm(state) {
  const snapshot = selectSnapshot(state);
  return snapshot?.terms[selectActiveTermName(state)] ?? null;
}

/** @param {EditorState} state */
export function selectCurrentSelection(state) {
  const active = selectActiveTermName(state);
  const snapshot = selectSnapshot(state);
  return snapshot?.selection[active] ?? EMPTY_SELECTION;
}

/** @param {EditorState} state */
export function selectRenderableTerm(state) {
  const active = selectActiveTermName(state);
  return state.view.preview?.term === active
    ? state.view.preview.payload
    : selectCurrentTerm(state);
}

/** @type {readonly import('../api/contracts.js').PendingStep[]} */
const NO_PENDING = Object.freeze([]);

/** @type {readonly CheckReport[]} */
const NO_CHECKS = Object.freeze([]);

/**
 * The checks the model in force offers, as the snapshot names them: none before the first
 * snapshot, for a SuperGLM, or by a name this page does not know.
 * @param {EditorState} state
 * @returns {readonly CheckReport[]}
 */
export function selectOfferedChecks(state) {
  // The snapshot is the server's word, so its list is read as unknown until each name is checked.
  const checks = /** @type {unknown} */ (selectSnapshot(state)?.checks);
  if (!Array.isArray(checks) || checks.length === 0) return NO_CHECKS;
  return checks.every(isCheckReport) ? checks : checks.filter(isCheckReport);
}

/** @type {readonly GraphKind[]} */
const NO_GRAPHS = Object.freeze([]);
/** @type {readonly CheckInput[]} */
const NO_INPUTS = Object.freeze([]);

/**
 * Every graph kind the model in force offers, the checks of inputs included, as the snapshot
 * names them.
 * @param {EditorState} state
 * @returns {readonly GraphKind[]}
 */
export function selectOfferedGraphs(state) {
  const checks = /** @type {unknown} */ (selectSnapshot(state)?.checks);
  if (!Array.isArray(checks) || checks.length === 0) return NO_GRAPHS;
  return checks.every(isGraphKind) ? checks : checks.filter(isGraphKind);
}

/** @param {unknown} value @returns {value is CheckInput} */
const isCheckInput = (value) => value !== null && typeof value === "object"
  && typeof (/** @type {CheckInput} */ (value)).name === "string"
  && ["number", "levels"].includes((/** @type {CheckInput} */ (value)).kind);

/**
 * The inputs a check of inputs can read, in term order, as the snapshot lists them.
 * @param {EditorState} state
 * @returns {readonly CheckInput[]}
 */
export function selectCheckInputs(state) {
  const inputs = /** @type {unknown} */ (selectSnapshot(state)?.check_inputs);
  if (!Array.isArray(inputs) || inputs.length === 0) return NO_INPUTS;
  return inputs.every(isCheckInput) ? inputs : inputs.filter(isCheckInput);
}

/**
 * The columns of the default split's rows, as the snapshot lists them, which Edit against fit's
 * "Split the gap by" offers.
 * @param {EditorState} state
 * @returns {readonly CheckInput[]}
 */
export function selectSplitColumns(state) {
  const columns = /** @type {unknown} */ (selectSnapshot(state)?.split_columns);
  if (!Array.isArray(columns) || columns.length === 0) return NO_INPUTS;
  return columns.every(isCheckInput) ? columns : columns.filter(isCheckInput);
}

/** @type {{choice: unknown, offered: unknown, inputs: unknown, keys: readonly GraphKey[]}} */
let shownMemo = { choice: null, offered: null, inputs: null, keys: Object.freeze([]) };

/**
 * The graphs Assess shows, by key in list order (state/graph_choice.js), the same array for as
 * long as the choice, the offer and the inputs are the same.
 * @param {EditorState} state
 * @returns {readonly GraphKey[]}
 */
export function selectShownGraphs(state) {
  const choice = state.view.graphChoice;
  const offered = selectOfferedGraphs(state);
  const inputs = selectCheckInputs(state);
  if (shownMemo.choice !== choice || shownMemo.offered !== offered || shownMemo.inputs !== inputs) {
    const keys = Object.freeze(shownGraphs(choice, offered, inputs.map((input) => input.name)));
    shownMemo = { choice, offered, inputs, keys };
  }
  return shownMemo.keys;
}

/** @type {Readonly<EvidenceState>} */
const NEVER_ASKED = Object.freeze(createEmptyEvidenceState());

/**
 * The evidence of a panel, an added graph or a facet; an added graph or a facet never asked has
 * none yet.
 * @param {EditorState} state @param {EvidenceKey} key @returns {EvidenceState}
 */
export function evidenceAt(state, key) {
  return isGraphEvidenceKey(key) ? state.request.graphEvidence[key] ?? NEVER_ASKED : state.request.evidence[key];
}

/**
 * The key whose evidence a graph's large view draws: Edit against fit in By threshold mode draws
 * its facet (api/contracts.js `GRAPH_FACETS`), every other view its own key.
 * @param {EditorState} state @param {GraphKey} view
 * @returns {GraphKey|import('../api/contracts.js').FacetKey}
 */
export function drawnKey(state, view) {
  if (state.view.compareView.state !== "threshold" || !isAddedGraphKey(view)) return view;
  return parseGraphKey(view)?.kind === "check_compare" ? facetKey("check_compare_threshold", view) : view;
}

/**
 * Edit against fit's answer on screen, which its view's mode follows (state/compare_view.js
 * `syncCompareView`): the payload of the Edit against fit graph the view shows, a refusal
 * included, or null where none is shown or it has not answered.
 * @param {EditorState} state @returns {import('../api/contracts.js').CheckPayload|null}
 */
export function selectShownCompare(state) {
  const view = state.view.activeView;
  if (!isAddedGraphKey(view) || parseGraphKey(view)?.kind !== "check_compare") return null;
  return /** @type {import('../api/contracts.js').CheckPayload|null} */ (evidenceAt(state, view).payload);
}

/**
 * The structural changes waiting for Refit, oldest first.
 * @param {EditorState} state
 * @returns {readonly import('../api/contracts.js').PendingStep[]}
 */
export function selectPendingSteps(state) {
  return selectSnapshot(state)?.pending ?? NO_PENDING;
}

/**
 * Each term with a change waiting for Refit, once, in the order first staged.
 * @param {EditorState} state
 * @returns {string[]}
 */
export function selectWaitingTerms(state) {
  return [...new Set(selectPendingSteps(state).map((step) => step.term))];
}

/** @param {EditorState} state */
export function selectGroupDisplayMode(state) {
  const active = selectActiveTermName(state);
  const term = selectCurrentTerm(state);
  return state.view.groupModeByTerm[active]
    || term?.group_display?.default_mode
    || "expanded";
}

/** @param {EditorState} state */
export const selectSummaryLevelDisplay = (state) => state.view.summaryLevelDisplay;

/** @param {EditorState} state */
export const selectMutation = (state) => state.request.mutation;

/** @param {EvidencePanel} panel @returns {(state: EditorState) => EvidenceState} */
export const selectEvidence = (panel) => (state) => state.request.evidence[panel];

/** @param {EditorState} state @param {EvidencePanel} panel */
export function selectEvidenceNeedsRefresh(state, panel) {
  const revision = state.remote.snapshot?.model_revision;
  if (revision === undefined) return false;
  const evidence = state.request.evidence[panel];
  return evidence.revision !== revision || evidence.status === "stale";
}

/**
 * Whether report `panel`, once shown, must be asked of Python: the page holds no answer
 * for this model, or the one it holds lapsed or failed. A failure is asked again here,
 * where `selectEvidenceNeedsRefresh` leaves it for Retry.
 *
 * @param {EditorState} state @param {ReportName|GraphKey|EvidenceKey} panel
 */
export function selectReportNeedsAsk(state, panel) {
  const revision = state.remote.snapshot?.model_revision;
  if (revision === undefined) return false;
  const { revision: held, status } = evidenceAt(state, panel);
  return held !== revision || status === "idle" || status === "stale" || status === "error";
}

/**
 * Return only evidence panels currently presented to the user.
 *
 * @param {EditorState} state
 * @param {{summaryCommitted?:boolean}} [options]
 * @returns {EvidenceKey[]}
 */
export function selectVisibleEvidencePanels(state, { summaryCommitted = false } = {}) {
  const view = state.view.activeView;
  // A report or check shows its own evidence, the overview the reports its cards read and
  // each graph it shows; the Explain tab asks for its own risks and shows none.
  if (view === "assess") {
    // The cv report feeds the Cross-validation and Final fit cards: asked while either is offered.
    const off = state.remote.snapshot?.unavailable ?? {};
    const reports = overviewReports(selectShownGraphs(state));
    return off.cv && off.final_fit ? reports.filter((name) => name !== "cv") : reports;
  }
  // A graph drawn from a facet shows the facet's evidence beside its own.
  if (isAddedGraphKey(view)) {
    const drawn = drawnKey(state, view);
    return drawn === view ? [view] : [view, drawn];
  }
  if (view !== "editor") return isReportName(view) ? [view] : [];
  // A panel whose tool the session does not offer is never requested.
  const off = state.remote.snapshot?.unavailable ?? {};
  const panels = /** @type {EvidenceKey[]} */ (off.metrics ? [] : ["metrics"]);
  // A splice's threshold card reads the share in force from the summary, so the
  // Editor view asks for it whether or not the inspector shows it.
  const summaryShown = state.remote.snapshot?.splice !== undefined ||
    (state.view.inspectorOpen && state.view.inspectorPane === "summary");
  if (!summaryCommitted && !off.summary && summaryShown) {
    panels.push("summary");
  }
  return panels;
}

/**
 * The sentence that says why the session offers no change that refits (a
 * splice's), or null where those changes are offered. While it is set, the
 * page hides every tool that refits.
 * @param {EditorState} state
 * @returns {string|null}
 */
export function selectStructuralOff(state) {
  return state.remote.snapshot?.unavailable?.structural ?? null;
}

/**
 * The splice's share above the threshold for the model in force, as its threshold card may
 * give it, or null where the session is not a splice's.
 *
 * - `current`: the summary's payload names (`in_force`) the model in force, so its share is that
 *   model's. The opened fit's share counts only by that answer too: `in_force_is_original`
 *   compares model objects, and a splice session's edits leave it true.
 * - `updating`: the summary held is another model's and a newer one is asked or about to be;
 *   `share` is the one held, or null before any answer.
 * - `unread`: the summary held is another model's and no request is out, as after a failure;
 *   the page has no share for the model in force.
 *
 * @param {EditorState} state
 * @returns {{share:number|null, status:"current"|"updating"|"unread"}|null}
 */
export function selectThresholdShare(state) {
  const snapshot = state.remote.snapshot;
  if (!snapshot?.splice) return null;
  const evidence = state.request.evidence.summary;
  const held = /** @type {{kind?:unknown, available?:unknown, in_force?:unknown, in_force_share?:unknown}|null} */ (
    evidence.payload
  );
  const payload = held?.kind === "splice" && held.available !== false && typeof held.in_force_share === "number"
    ? held
    : null;
  const share = /** @type {number|null} */ (payload?.in_force_share ?? null);
  // A payload names its model; without both names, a current answer is for the revision it holds.
  const describes = payload !== null && (
    typeof payload.in_force === "string" && typeof snapshot.in_force === "string"
      ? payload.in_force === snapshot.in_force
      : evidence.status === "current" && evidence.revision === snapshot.model_revision
  );
  if (describes) return { share, status: "current" };
  if (evidence.status === "idle" || evidence.status === "queued" || evidence.status === "updating") {
    return { share, status: "updating" };
  }
  return { share: null, status: "unread" };
}
