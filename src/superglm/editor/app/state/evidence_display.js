// @ts-check
/**
 * Display-state selectors for the editor's evidence panels (metrics, summary, reports and checks).
 *
 * `state/store.js` owns the underlying `EvidenceState` lifecycle. This module turns that state
 * (together with panel-specific view constraints such as active report name, model revision and
 * summary level display) into one explicit display phase, freshness attribute, busy flag, Retry
 * visibility and status wording.
 */

/** @typedef {import('../api/contracts.js').EvidenceState} EvidenceState */
/** @typedef {import('../api/contracts.js').EvidenceStatus} EvidenceStatus */
/** @typedef {import('../api/contracts.js').SummaryLevelDisplay} SummaryLevelDisplay */

/** @typedef {'loading'|'updating'|'current'|'stale'|'error'} EvidenceDisplayPhase */
/**
 * @typedef {object} EvidenceCopy
 * @property {string} loading
 * @property {string} updating
 * @property {string} stale
 * @property {string} error
 * @property {boolean} [keepCurrentText] keep the node's existing heading when current
 */
/**
 * @typedef {object} EvidenceDisplay
 * @property {EvidenceDisplayPhase} phase
 * @property {EvidenceStatus} freshness value for `dataset.freshness`
 * @property {boolean} busy value for `aria-busy`
 * @property {boolean} retryable whether the panel's Retry button is shown
 * @property {string | null} statusText text for the freshness node, or null to leave it as rendered
 */

export const METRICS_EVIDENCE_COPY = Object.freeze({
  loading: "Loading metrics...",
  updating: "Updating metrics...",
  stale: "Metrics may be stale.",
  error: "Metrics unavailable."
});

export const REPORT_EVIDENCE_COPY = Object.freeze({
  loading: "Loading report...",
  updating: "Updating report...",
  stale: "Report may be stale.",
  error: "Report unavailable."
});

/**
 * The display phase of one evidence slot. "Never asked" (`idle` with no payload) reads as
 * `loading`; `idle` holding a payload and `queued` read as `current` for ordinary panels
 * (on-open checks use `views/assess_check.js`'s `onOpenStatus` instead).
 * @param {Pick<EvidenceState, 'status' | 'payload'>} evidence
 * @returns {EvidenceDisplayPhase}
 */
export function evidencePhase(evidence) {
  if (evidence.status === "idle" && evidence.payload === null) return "loading";
  if (evidence.status === "updating") return "updating";
  if (evidence.status === "stale") return "stale";
  if (evidence.status === "error") return "error";
  return "current";
}

/**
 * Resolve freshness indicators and status copy for one evidence panel.
 * @param {Pick<EvidenceState, 'status' | 'payload' | 'error'>} evidence
 * @param {EvidenceCopy} copy
 * @returns {EvidenceDisplay}
 */
export function evidenceDisplay(evidence, copy) {
  const phase = evidencePhase(evidence);
  const freshness = evidence.status;
  const busy = freshness === "updating";
  const retryable = freshness === "stale" || freshness === "error";
  /** @type {string | null} */
  let statusText;
  switch (phase) {
    case "loading":
      statusText = copy.loading;
      break;
    case "updating":
      statusText = copy.updating;
      break;
    case "stale":
      statusText = evidence.error || copy.stale;
      break;
    case "error":
      statusText = evidence.error || copy.error;
      break;
    default:
      statusText = copy.keepCurrentText ? null : "";
      break;
  }
  return { phase, freshness, busy, retryable, statusText };
}

/**
 * Display state for the metrics strip.
 * @param {EvidenceState} evidence
 */
export function selectMetricsDisplay(evidence) {
  const display = evidenceDisplay(evidence, METRICS_EVIDENCE_COPY);
  const emptyMessage = (display.phase === "error" || display.phase === "stale") && evidence.payload === null
    ? evidence.error || "Metric unavailable."
    : null;
  return { ...display, payload: evidence.payload, emptyMessage };
}

/**
 * Display state for an open report tab (Validation, Cross-validation, Diagnose).
 * Before this tab's first matching report arrives, `loadingStatus` carries "Loading report..."
 * once and `statusText` stays empty so "Updating report..." belongs only to a report on screen.
 * @param {EvidenceState} evidence
 * @param {string} activeView
 */
export function selectReportDisplay(evidence, activeView) {
  const payload = evidence.payload !== null &&
    typeof evidence.payload === "object" &&
    "report" in evidence.payload &&
    evidence.payload.report === activeView
    ? evidence.payload
    : null;
  const payloadMatchesView = payload !== null;
  const display = evidenceDisplay(evidence, REPORT_EVIDENCE_COPY);
  const loadingStatus = !payloadMatchesView && display.phase !== "error" && display.phase !== "stale"
    ? "Loading report..."
    : null;
  const statusText = !payloadMatchesView && (evidence.status === "updating" || evidence.status === "idle")
    ? ""
    : display.statusText;
  return { ...display, payload, payloadMatchesView, loadingStatus, statusText };
}

/** @param {unknown} payload @returns {boolean} */
function isSpliceSummaryPayload(payload) {
  return typeof payload === "object" && payload !== null &&
    "kind" in payload && payload.kind === "splice";
}

/** @param {unknown} payload @returns {string} */
function payloadLevelDisplay(payload) {
  if (typeof payload === "object" && payload !== null && "level_display" in payload) {
    const value = /** @type {{level_display?: unknown}} */ (payload).level_display;
    if (typeof value === "string" && value) return value;
  }
  return "expanded";
}

/**
 * Display state for the Summary tab, reconciling the evidence's model revision and categorical
 * level display against the active editor state.
 *
 * @param {EvidenceState} evidence
 * @param {object} options
 * @param {number | undefined} options.revision active snapshot's `model_revision`
 * @param {SummaryLevelDisplay} options.levelDisplay active summary level-display mode
 * @param {EvidenceState | null} [options.previous] previous summary evidence (used to detect a
 *   retained payload carried over from a prior revision while updating)
 */
export function selectSummaryDisplay(evidence, { revision, levelDisplay, previous = null }) {
  const evidenceMatchesRevision = evidence.revision === revision;
  const retainedPayloadIsFromPriorRevision = evidence.status === "updating" &&
    previous !== null && previous.revision !== evidence.revision;
  const splicePayload = isSpliceSummaryPayload(evidence.payload);
  // A splice's summary has no coefficient rows, so no level display to match.
  const payloadMatchesLevelDisplay = evidence.payload === null || splicePayload ||
    payloadLevelDisplay(evidence.payload) === levelDisplay;
  const payload = evidenceMatchesRevision &&
    !retainedPayloadIsFromPriorRevision &&
    payloadMatchesLevelDisplay
    ? evidence.payload
    : null;
  const clearingForLevelDisplay = evidenceMatchesRevision &&
    !retainedPayloadIsFromPriorRevision &&
    evidence.status === "updating" &&
    evidence.payload !== null &&
    !payloadMatchesLevelDisplay;
  /** @type {EvidenceState} */
  const effectiveEvidence = !evidenceMatchesRevision
    ? { ...evidence, status: "stale", error: null }
    : clearingForLevelDisplay
      ? { ...evidence, status: "updating", error: null }
      : evidence;
  /** @type {'render_splice'|'render_summary'|'clear_for_level_display'|'retain'} */
  const bodyAction = payload !== null
    ? (splicePayload ? "render_splice" : "render_summary")
    : clearingForLevelDisplay
      ? "clear_for_level_display"
      : "retain";
  const emptyErrorText = effectiveEvidence.status === "error" || effectiveEvidence.status === "stale"
    ? effectiveEvidence.error || "Summary unavailable."
    : null;
  /**
   * Status wording for `#summaryStatus`, incorporating the rendered heading `label`.
   * @param {string} [label]
   * @returns {string | null}
   */
  function statusTextFor(label = "Summary") {
    if (clearingForLevelDisplay) return "Updating summary...";
    const heading = label || "Summary";
    return evidenceDisplay(effectiveEvidence, {
      loading: "Loading summary...",
      updating: `${heading} · Updating...`,
      stale: `${heading} · Summary may be stale.`,
      error: "Summary unavailable.",
      keepCurrentText: true
    }).statusText;
  }
  const base = evidenceDisplay(effectiveEvidence, {
    loading: "Loading summary...",
    updating: clearingForLevelDisplay ? "Updating summary..." : "Summary · Updating...",
    stale: "Summary · Summary may be stale.",
    error: "Summary unavailable.",
    keepCurrentText: true
  });
  return {
    ...base,
    effectiveEvidence,
    payload,
    bodyAction,
    clearingForLevelDisplay,
    emptyErrorText,
    statusTextFor
  };
}
