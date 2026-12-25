// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import { pairedNote, renderReport } from "../../src/superglm/editor/app/reports.js";

function render(payload) {
  const nodes = { reportTitle: {}, reportStatus: {}, reportFrame: { innerHTML: "" } };
  renderReport(payload, nodes);
  return nodes.reportFrame.innerHTML;
}

const split = (edited, delta) => ({
  name: "validation", label: "Validation", n_obs: 200, metrics: { edited, delta },
});

const LSS_LABELS = { log_score: "Log score", crps: "CRPS", actual_expected: "Actual / expected" };

// A report of an edited model: the changes are shown. CRPS is scored here.
const LSS_REPORT = {
  report: "validation",
  available: true,
  compares_edit: true,
  metric_labels: LSS_LABELS,
  splits: [
    split(
      { log_score: 1.2345, crps: 1009.8, actual_expected: 1.0012 },
      { log_score: -0.05, crps: 0.4, actual_expected: 0.0012 },
    ),
  ],
  cv_report: null,
};

// A count model has no CRPS: every split carries null for it.
const NO_CRPS = {
  ...LSS_REPORT,
  splits: [
    split(
      { log_score: 1.2345, crps: null, actual_expected: 1.01 },
      { log_score: -0.05, crps: null, actual_expected: 0.01 },
    ),
  ],
};

test("a SuperLSS report has a column per metric it names", () => {
  const html = render(LSS_REPORT);
  const headers = [...html.matchAll(/<th>([^<]*)<\/th>/g)].map((m) => m[1]);
  assert.deepEqual(headers, ["Split", "Log score", "CRPS", "Actual / expected"]);
  assert.doesNotMatch(html, /NaN|null|undefined/);
});

test("a family with no CRPS has no CRPS column, as on the Cross-validation tab", () => {
  const html = render(NO_CRPS);
  const headers = [...html.matchAll(/<th>([^<]*)<\/th>/g)].map((m) => m[1]);
  assert.deepEqual(headers, ["Split", "Log score", "Actual / expected"]);
  assert.doesNotMatch(html, /--|NaN|null|undefined/);
  // One split that can score it keeps the column, and the one that cannot shows a dash there.
  const mixed = render({ ...LSS_REPORT, splits: [...LSS_REPORT.splits, ...NO_CRPS.splits.map((row) => ({ ...row, name: "test", label: "Test" }))] });
  assert.match(mixed, /<th>CRPS<\/th>/);
  assert.match(mixed.split("<td>")[7], /^\s*--/);
});

test("actual over expected is shown to four decimals, and so is its change", () => {
  const html = render(LSS_REPORT);
  const cell = html.split("<td>")[4];
  assert.match(cell, /^\s*1\.0012\s*<span class="report-delta" data-direction="neutral">Δ \+0\.0012<\/span>/);
  assert.match(render({ ...LSS_REPORT, splits: [split({ log_score: 1, crps: 2, actual_expected: 1 }, { log_score: 0, crps: 0, actual_expected: 0 })] }), /1\.0000/);
});

test("the changes are shown only where an edited model is compared with the opened one", () => {
  assert.match(render(LSS_REPORT), /Δ -0\.05/);
  const unedited = render({ ...LSS_REPORT, compares_edit: false });
  assert.doesNotMatch(unedited, /Δ|report-delta" data-direction/);
  assert.match(unedited, /1\.2345|1\.23/);
  assert.match(unedited, /1\.0012/);
});

test("row counts carry thousands separators, as elsewhere in the editor", () => {
  const big = { ...LSS_REPORT, splits: [{ ...LSS_REPORT.splits[0], n_obs: 678007 }] };
  assert.match(render(big), /678,007 rows/);
  assert.doesNotMatch(render(big), /678007/);
});

test("a splice's split names the counted rows it left out under its row count", () => {
  const leftOut = "300 of these rows are left out: the tail had no rows at group body-only when fitted, so the splice cannot read them.";
  const html = render({ ...LSS_REPORT, splits: [{ ...LSS_REPORT.splits[0], left_out: leftOut }] });
  assert.match(html, /200 rows<\/span>\s*<div class="report-note">300 of these rows are left out: the tail had no rows at group body-only/);
  assert.doesNotMatch(render(LSS_REPORT), /left out/);
});

test("a lower log score reads as better", () => {
  assert.match(render(LSS_REPORT), /data-direction="better">Δ -0\.05</);
});

test("a SuperGLM report keeps its own columns", () => {
  const html = render({
    report: "validation",
    available: true,
    compares_edit: true,
    metric_labels: { deviance: "Deviance", pearson_chi2: "Pearson chi2", effective_df: "EDF" },
    splits: [split({ deviance: 10, effective_df: 4 }, { deviance: -1, effective_df: 0 })],
    cv_report: null,
  });
  const headers = [...html.matchAll(/<th>([^<]*)<\/th>/g)].map((m) => m[1]);
  assert.equal(headers.length, 7);
  assert.deepEqual(headers.slice(0, 2), ["Split", "Deviance"]);
  assert.equal(headers.includes("Pearson chi2"), false);
});

test("a Final fit of a SuperLSS model with no summary lists its rows and not empty summary lines", () => {
  const html = render({
    report: "final",
    available: true,
    metric_labels: LSS_REPORT.metric_labels,
    splits: LSS_REPORT.splits,
    final_fit: { available: true, stale: false, n_rows: 900, splits: ["train", "validation"], carried: [], pending: 0, summary: null },
  });
  assert.match(html, /<th>Rows<\/th><td>900<\/td>/);
  assert.doesNotMatch(html, /Deviance<\/th>|AIC<\/th>|BIC<\/th>|NaN|null/);
});

const FINAL = { available: true, stale: false, n_rows: 678007, splits: ["train"], carried: [], pending: 0, summary: null };

test("both summary tables of the Final report show Df (AIC) when the model provides aic_df", () => {
  const html = (/** @type {number | null} */ aicDf) => {
    const model = { deviance: 445.3, aic: 1125.7, bic: 1177.3, effective_df: 12.93, aic_df: aicDf };
    return render({
      report: "final", available: true, metric_labels: LSS_LABELS, splits: LSS_REPORT.splits,
      summary: { compact: { model } }, final_fit: { ...FINAL, summary: { model } },
    });
  };
  assert.equal(html(15.3).match(/Df \(AIC\)<\/th><td>15\.3<\/td>/g)?.length, 2);
  assert.doesNotMatch(html(null), /Df \(AIC\)/);
});

test("a Final fit says the test split stays held out only when there is one", () => {
  const section = (finalFit) => render({ report: "final", available: true, metric_labels: LSS_LABELS, splits: LSS_REPORT.splits, final_fit: finalFit });
  const none = section({ ...FINAL, has_test_split: false });
  assert.match(none, /Refitted on 678,007 train rows\./);
  assert.doesNotMatch(none, /test split/);
  assert.match(none, /<th>Rows<\/th><td>678,007<\/td>/);
  assert.match(section({ ...FINAL, has_test_split: true }), /Refitted on 678,007 train rows; the test split stays held out\./);
});

test("a Final fit reports how the refit ended, in the sentence the Diagnose tab uses", () => {
  const verdict = "Converged. The smoothing search reached an optimum and passed its own check.";
  const html = render({
    report: "final", available: true, metric_labels: LSS_LABELS, splits: LSS_REPORT.splits,
    final_fit: { ...FINAL, has_test_split: false, fit_status: "converged", fit_verdict: verdict },
  });
  assert.match(html, /<tr><th>Fit<\/th><td data-fit-status="converged">Converged\. The smoothing search reached an optimum and passed its own check\.<\/td><\/tr>/);
  // A refit with no record of its search says nothing about one.
  assert.doesNotMatch(render({ report: "final", available: true, metric_labels: LSS_LABELS, splits: LSS_REPORT.splits, final_fit: { ...FINAL, fit_status: null, fit_verdict: null } }), /<th>Fit<\/th>/);
});

test("a split the model cannot score shows its reason across the metric columns", () => {
  const reason = "The Validation split cannot be scored with its weights. <Reason>.";
  const html = render({
    ...LSS_REPORT,
    splits: [
      { name: "validation", label: "Validation", n_obs: 100, available: false, error: reason },
      ...LSS_REPORT.splits.map((row) => ({ ...row, name: "test", label: "Test" })),
    ],
  });
  assert.match(
    html,
    /<td class="report-note" colspan="3">The Validation split cannot be scored with its weights\. &lt;Reason&gt;\.<\/td>/,
  );
  assert.doesNotMatch(html, /NaN|null|undefined/);
  // The other split keeps its metrics.
  assert.match(html, /data-direction="better">Δ -0\.05</);
});

test("a SuperGLM metric the report has no value for shows a dash and no change", () => {
  const html = render({
    report: "validation",
    available: true,
    compares_edit: true,
    metric_labels: { deviance: "Deviance", effective_df: "EDF" },
    splits: [split({ deviance: null, effective_df: 4 }, { deviance: null, effective_df: 0 })],
    cv_report: null,
  });
  const deviance = html.split("<td>")[2];
  assert.match(deviance, /^\s*--\s*<span class="report-delta" data-direction="neutral">Δ --<\/span>/);
  assert.doesNotMatch(html, /NaN|null|undefined/);
});

test("a Final fit lists its scores on the held-out test split, skipping one the model cannot compute", () => {
  const html = render({
    report: "final",
    available: true,
    metric_labels: LSS_REPORT.metric_labels,
    splits: LSS_REPORT.splits,
    final_fit: {
      available: true, stale: false, n_rows: 900, splits: ["train", "validation"], carried: [],
      test_scores: { log_score: 0.205, crps: null, actual_expected: 0.981 },
    },
  });
  assert.match(html, /<th>Test Log score<\/th><td>0\.205<\/td>/);
  assert.match(html, /<th>Test Actual \/ expected<\/th><td>0\.9810<\/td>/);
  assert.doesNotMatch(html, /Test CRPS|null|NaN/);
});

test("a validation report with no supplied CV report has no empty section for one", () => {
  assert.doesNotMatch(render(LSS_REPORT), /CV Report|No CV report/);
});

// A GLM's Validation report after an edit: the held-out row carries each change's paired SE in
// the table's own scale, a total for Deviance, with the change per unit of weight; Train none.
const PAIRED_REPORT = {
  report: "validation", available: true, compares_edit: true,
  metric_labels: { deviance: "Deviance", aic: "AIC" },
  splits: [
    { name: "train", label: "Train", n_obs: 30000, metrics: { edited: { deviance: 120000.4 }, delta: { deviance: 12.5 } } },
    {
      name: "validation", label: "Validation", n_obs: 92000,
      metrics: {
        edited: { deviance: 46099.6 }, delta: { deviance: 20.2 },
        paired: { deviance: { difference: 20.2, se: 8.97, t: 2.25, n: 92000, per_weight: { mean_diff: 0.000219, se: 0.000097 } } },
      },
    },
  ],
  cv_report: null,
};

test("a held-out row's change carries its ± inside the cell, with a popover; the Train row has none", () => {
  const html = render(PAIRED_REPORT);
  const rows = html.split("<tr>").slice(2);
  assert.doesNotMatch(rows[0], /class="report-se"/);
  assert.match(rows[1], /Δ \+20\.2 <span class="report-se" tabindex="0" data-popover-title="± SE" data-popover-body="([^"]+)">± 9\.0<\/span>/);
  const note = rows[1].match(/data-popover-body="([^"]+)"/)[1];
  assert.equal(note, "From each row's own change in deviance: t 2.3 on 92,000 rows. Per unit of weight: +0.000219 ± 0.000097.");
  // An unedited model shows no change and no ±.
  assert.doesNotMatch(render({ ...PAIRED_REPORT, compares_edit: false }), /class="report-se"|Δ/);
  // A SuperLSS's per-row figures carry no per-weight line.
  const lss = render({ ...LSS_REPORT, splits: [{ ...LSS_REPORT.splits[0], metrics: { ...LSS_REPORT.splits[0].metrics,
    paired: { log_score: { difference: -0.05, se: 0.0151, t: -3.31, n: 200, per_weight: null } } } }] });
  assert.match(lss, /Δ -0\.05 <span class="report-se"[^>]*data-popover-body="From each row's own change in log score: t -3\.3 on 200 rows\.">± 0\.015</);
  // An acronym keeps its capitals inside the sentence.
  assert.equal(pairedNote({ t: 0.08, n: 8846, per_weight: null }, "CRPS"), "From each row's own change in CRPS: t 0.1 on 8,846 rows.");
});
