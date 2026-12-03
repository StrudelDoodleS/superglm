// @ts-check
import {
  createEmptyEvidenceState, isAddedGraphKey, isCheckReport, isGraphKind, isReportName
} from "../api/contracts.js";
import { overviewReports } from "./assess.js";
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

/** @param {EditorState} state */
export function selectActiveTermName(state) {
  const snapshot = selectSnapshot(state);
  if (!snapshot) return "";
  if (snapshot.terms[state.view.activeTerm]) return state.view.activeTerm;
  if (snapshot.terms[snapshot.selected_term]) return snapshot.selected_term;
  return Object.keys(snapshot.terms)[0] || "";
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

/**
 * Whether the model's outcome is a count of events or an amount, as the snapshot says; null where
 * it says neither.
 * @param {EditorState} state
 * @returns {import('../api/contracts.js').ResponseKind|null}
 */
export function selectResponseKind(state) {
  const kind = selectSnapshot(state)?.response_kind;
  return kind === "count" || kind === "amount" ? kind : null;
}

/** @type {{choice: unknown, offered: unknown, inputs: unknown, columns: unknown, keys: readonly GraphKey[]}} */
let shownMemo = { choice: null, offered: null, inputs: null, columns: null, keys: Object.freeze([]) };

/**
 * The graphs Assess shows, by key in list order (state/graph_choice.js), the same array for as
 * long as the choice, the offer, the inputs and the split's columns are the same.
 * @param {EditorState} state
 * @returns {readonly GraphKey[]}
 */
export function selectShownGraphs(state) {
  const choice = state.view.graphChoice;
  const offered = selectOfferedGraphs(state);
  const inputs = selectCheckInputs(state);
  const columns = selectSplitColumns(state);
  const same = shownMemo.choice === choice && shownMemo.offered === offered && shownMemo.inputs === inputs;
  if (!same || shownMemo.columns !== columns) {
    const names = columns.map((column) => column.name);
    const keys = Object.freeze(shownGraphs(choice, offered, inputs.map((input) => input.name), names));
    shownMemo = { choice, offered, inputs, columns, keys };
  }
  return shownMemo.keys;
}

/** @type {Readonly<EvidenceState>} */
const NEVER_ASKED = Object.freeze(createEmptyEvidenceState());

/**
 * The evidence of a panel or an added graph; an added graph never asked has none yet.
 * @param {EditorState} state @param {EvidenceKey} key @returns {EvidenceState}
 */
export function evidenceAt(state, key) {
  return isAddedGraphKey(key) ? state.request.graphEvidence[key] ?? NEVER_ASKED : state.request.evidence[key];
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
 * @param {EditorState} state @param {ReportName|GraphKey} panel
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
  if (view === "assess") return overviewReports(selectShownGraphs(state));
  if (view !== "editor") return isReportName(view) || isAddedGraphKey(view) ? [view] : [];
  // A panel whose tool the session does not offer is never requested.
  const off = state.remote.snapshot?.unavailable ?? {};
  const panels = /** @type {EvidenceKey[]} */ (off.metrics ? [] : ["metrics"]);
  if (
    !summaryCommitted &&
    !off.summary &&
    state.view.inspectorOpen &&
    state.view.inspectorPane === "summary"
  ) {
    panels.push("summary");
  }
  return panels;
}
