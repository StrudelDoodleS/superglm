// @ts-check
import assert from "node:assert/strict";
import test from "node:test";

import { createEmptyEvidenceState } from "../../src/superglm/editor/app/api/contracts.js";
import {
  METRICS_EVIDENCE_COPY,
  evidenceDisplay,
  evidencePhase,
  selectMetricsDisplay,
  selectReportDisplay,
  selectSummaryDisplay
} from "../../src/superglm/editor/app/state/evidence_display.js";

/** @typedef {import('../../src/superglm/editor/app/api/contracts.js').EvidenceState} EvidenceState */

/** @param {Partial<EvidenceState>} [overrides] @returns {EvidenceState} */
function ev(overrides = {}) {
  return { ...createEmptyEvidenceState(), ...overrides };
}

test("evidencePhase maps idle-without-payload to loading and distinguishes every other status", () => {
  assert.equal(evidencePhase(ev({ status: "idle", payload: null })), "loading");
  assert.equal(evidencePhase(ev({ status: "idle", payload: { ok: true } })), "current");
  assert.equal(evidencePhase(ev({ status: "queued", payload: null })), "current");
  assert.equal(evidencePhase(ev({ status: "updating", payload: null })), "updating");
  assert.equal(evidencePhase(ev({ status: "current", payload: { ok: true } })), "current");
  assert.equal(evidencePhase(ev({ status: "stale", payload: { ok: true } })), "stale");
  assert.equal(evidencePhase(ev({ status: "error", payload: null })), "error");
});

test("evidenceDisplay computes freshness, busy, retryable and status text across all statuses", () => {
  const loading = evidenceDisplay(ev(), METRICS_EVIDENCE_COPY);
  assert.deepEqual(loading, {
    phase: "loading",
    freshness: "idle",
    busy: false,
    retryable: false,
    statusText: "Loading metrics..."
  });

  const updating = evidenceDisplay(ev({ status: "updating" }), METRICS_EVIDENCE_COPY);
  assert.deepEqual(updating, {
    phase: "updating",
    freshness: "updating",
    busy: true,
    retryable: false,
    statusText: "Updating metrics..."
  });

  const current = evidenceDisplay(ev({ status: "current", payload: {} }), METRICS_EVIDENCE_COPY);
  assert.deepEqual(current, {
    phase: "current",
    freshness: "current",
    busy: false,
    retryable: false,
    statusText: ""
  });

  const kept = evidenceDisplay(ev({ status: "current", payload: {} }), {
    ...METRICS_EVIDENCE_COPY,
    keepCurrentText: true
  });
  assert.equal(kept.statusText, null);

  const staleDefault = evidenceDisplay(ev({ status: "stale", payload: {} }), METRICS_EVIDENCE_COPY);
  assert.equal(staleDefault.retryable, true);
  assert.equal(staleDefault.statusText, "Metrics may be stale.");

  const staleCustom = evidenceDisplay(
    ev({ status: "stale", payload: {}, error: "Server busy." }),
    METRICS_EVIDENCE_COPY
  );
  assert.equal(staleCustom.statusText, "Server busy.");

  const errDefault = evidenceDisplay(ev({ status: "error" }), METRICS_EVIDENCE_COPY);
  assert.equal(errDefault.retryable, true);
  assert.equal(errDefault.statusText, "Metrics unavailable.");
});

test("selectMetricsDisplay supplies emptyMessage only when stale or error with no payload", () => {
  assert.equal(selectMetricsDisplay(ev({ status: "idle" })).emptyMessage, null);
  assert.equal(selectMetricsDisplay(ev({ status: "error" })).emptyMessage, "Metric unavailable.");
  assert.equal(
    selectMetricsDisplay(ev({ status: "stale", error: "Timeout." })).emptyMessage,
    "Timeout."
  );
  assert.equal(
    selectMetricsDisplay(ev({ status: "stale", payload: { available: true }, error: "Timeout." })).emptyMessage,
    null
  );
});

test("selectReportDisplay manages reportStatusText and suppresses duplicate freshness text", () => {
  const initial = selectReportDisplay(ev({ status: "idle" }), "validation");
  assert.equal(initial.payload, null);
  assert.equal(initial.reportStatusText, "Loading report...");
  assert.equal(initial.statusText, "");

  const loadingFirst = selectReportDisplay(ev({ status: "updating" }), "validation");
  assert.equal(loadingFirst.busy, true);
  assert.equal(loadingFirst.reportStatusText, "Loading report...");
  assert.equal(loadingFirst.statusText, "");

  const wrongReport = selectReportDisplay(
    ev({ status: "updating", payload: { report: "cv" } }),
    "validation"
  );
  assert.equal(wrongReport.payloadMatchesView, false);
  assert.equal(wrongReport.reportStatusText, "Loading report...");
  assert.equal(wrongReport.statusText, "");

  const updatingShown = selectReportDisplay(
    ev({ status: "updating", payload: { report: "validation" } }),
    "validation"
  );
  assert.equal(updatingShown.payloadMatchesView, true);
  assert.equal(updatingShown.reportStatusText, null);
  assert.equal(updatingShown.statusText, "Updating report...");

  const failedEmpty = selectReportDisplay(
    ev({ status: "error", error: "Validation failed." }),
    "validation"
  );
  assert.equal(failedEmpty.reportStatusText, "");
  assert.equal(failedEmpty.retryable, true);
  assert.equal(failedEmpty.statusText, "Validation failed.");

  const staleEmpty = selectReportDisplay(ev({ status: "stale" }), "validation");
  assert.equal(staleEmpty.reportStatusText, "");
  assert.equal(staleEmpty.retryable, true);
  assert.equal(staleEmpty.statusText, "Report may be stale.");
});

test("selectSummaryDisplay keeps never-asked idle summary in loading state without retrying", () => {
  for (const revision of [0, undefined]) {
    const initial = selectSummaryDisplay(ev(), { revision, levelDisplay: "expanded" });
    assert.equal(initial.phase, "loading");
    assert.equal(initial.freshness, "idle");
    assert.equal(initial.busy, false);
    assert.equal(initial.retryable, false);
    assert.equal(initial.emptyErrorText, null);
    assert.equal(initial.statusTextFor("Loading summary...", true), "Loading summary...");
  }
});

test("selectSummaryDisplay reconciles revision mismatch, prior-revision updating, level display and status suffixes", () => {
  const expandedPayload = { available: true, level_display: "expanded" };
  const splicePayload = { kind: "splice", available: true };

  // Current summary matching revision and level display renders normally and keeps heading.
  const current = selectSummaryDisplay(
    ev({ status: "current", revision: 3, payload: expandedPayload }),
    { revision: 3, levelDisplay: "expanded" }
  );
  assert.equal(current.bodyAction, "render_summary");
  assert.strictEqual(current.payload, expandedPayload);
  assert.equal(current.freshness, "current");
  assert.equal(current.emptyErrorText, null);
  assert.equal(current.statusTextFor("In-force summary"), null);

  // A revision mismatch marks the summary stale with no payload to re-render and clears stale error text.
  const mismatch = selectSummaryDisplay(
    ev({ status: "current", revision: 2, payload: expandedPayload, error: "old" }),
    { revision: 3, levelDisplay: "expanded" }
  );
  assert.equal(mismatch.bodyAction, "retain");
  assert.equal(mismatch.payload, null);
  assert.equal(mismatch.freshness, "stale");
  assert.equal(mismatch.retryable, true);
  assert.equal(mismatch.emptyErrorText, "Summary unavailable.");
  assert.equal(mismatch.statusTextFor("In-force summary"), "In-force summary · Summary may be stale.");
  assert.equal(mismatch.statusTextFor("Summary", true), "Summary unavailable.");

  // While updating after a revision bump, the retained payload from the prior revision is not re-rendered,
  // and previously appended stale suffixes or placeholders are stripped instead of chained.
  const updatingNewRev = selectSummaryDisplay(
    ev({ status: "updating", revision: 3, payload: expandedPayload }),
    {
      revision: 3,
      levelDisplay: "expanded",
      previous: ev({ status: "current", revision: 2, payload: expandedPayload })
    }
  );
  assert.equal(updatingNewRev.bodyAction, "retain");
  assert.equal(updatingNewRev.payload, null);
  assert.equal(updatingNewRev.busy, true);
  assert.equal(updatingNewRev.emptyErrorText, null);
  assert.equal(
    updatingNewRev.statusTextFor("In-force summary · Summary may be stale."),
    "In-force summary · Updating..."
  );
  assert.equal(updatingNewRev.statusTextFor("Loading summary..."), "Summary · Updating...");

  // Switching level display while updating clears the body and shows a single updating line.
  const switchingLevel = selectSummaryDisplay(
    ev({ status: "updating", revision: 3, payload: expandedPayload }),
    { revision: 3, levelDisplay: "grouped" }
  );
  assert.equal(switchingLevel.bodyAction, "clear_for_level_display");
  assert.equal(switchingLevel.clearingForLevelDisplay, true);
  assert.equal(switchingLevel.busy, true);
  assert.equal(switchingLevel.statusTextFor("In-force summary"), "Updating summary...");

  // A failed grouped summary keeps stale/error retryable status and surfaces the server error.
  const failedGrouped = selectSummaryDisplay(
    ev({ status: "stale", revision: 3, payload: expandedPayload, error: "Grouped summary unavailable." }),
    { revision: 3, levelDisplay: "grouped" }
  );
  assert.equal(failedGrouped.bodyAction, "retain");
  assert.equal(failedGrouped.freshness, "stale");
  assert.equal(failedGrouped.retryable, true);
  assert.equal(failedGrouped.emptyErrorText, "Grouped summary unavailable.");
  assert.equal(failedGrouped.statusTextFor("Summary"), "Grouped summary unavailable.");
  assert.equal(failedGrouped.statusTextFor("Summary", true), "Grouped summary unavailable.");

  // A splice summary ignores levelDisplay because it has no coefficient rows.
  const splice = selectSummaryDisplay(
    ev({ status: "current", revision: 3, payload: splicePayload }),
    { revision: 3, levelDisplay: "grouped" }
  );
  assert.equal(splice.bodyAction, "render_splice");
  assert.strictEqual(splice.payload, splicePayload);
});
