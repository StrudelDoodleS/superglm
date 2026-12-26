import assert from "node:assert/strict";
import test from "node:test";

import {
  CHECK_REPORTS,
  EVIDENCE_PANELS,
  REPORT_NAMES,
  REPORT_VIEWS,
  GRAPH_ARGUMENTS,
  GRAPH_FACETS,
  ON_OPEN_REPORTS,
  createEmptyEvidenceState,
  facetKey,
  graphKey,
  isAddedGraphKey,
  isCheckReport,
  isFacetKey,
  isGraphEvidenceKey,
  isOnOpenKey,
  isReportName,
  isReportView,
  parseFacetKey,
  parseGraphKey,
  readsArguments,
  reportKindOf
} from "../../src/superglm/editor/app/api/contracts.js";
import {
  EXCEEDANCE_DISPLAY, STRUCTURAL, probitTerms, spliceEdit, spliceRevert, spliceRiskUnavailable, spliceSnapshot,
  spliceState, spliceSummary, splitTerms,
} from "./splice_payloads.js";

test("frontend tests execute as native ES modules", () => {
  assert.deepEqual({ runner: "node", modules: "esm" }, {
    runner: "node",
    modules: "esm"
  });
});

test("foundation contracts define all evidence panels", () => {
  assert.deepEqual(EVIDENCE_PANELS, [
    "metrics", "summary", "validation", "cv", "final", "diagnose",
    "check_ae", "check_mean", "check_pit", "check_residuals", "check_calibration", "check_qq"
  ]);
  assert.equal(Object.isFrozen(EVIDENCE_PANELS), true);
  assert.deepEqual(createEmptyEvidenceState(), {
    status: "idle",
    revision: null,
    inForce: null,
    sequence: 0,
    payload: null,
    error: null,
    retry: null
  });

  const first = createEmptyEvidenceState();
  const second = createEmptyEvidenceState();
  assert.notStrictEqual(first, second);
  first.status = "error";
  assert.equal(second.status, "idle");
});

test("every panel asked through /report is a report view or a check, never both", () => {
  assert.deepEqual([...REPORT_NAMES], [...REPORT_VIEWS, ...CHECK_REPORTS]);
  for (const names of [REPORT_VIEWS, CHECK_REPORTS, REPORT_NAMES]) assert.equal(Object.isFrozen(names), true);
  for (const name of REPORT_VIEWS) {
    assert.ok(isReportName(name)); assert.ok(isReportView(name)); assert.ok(!isCheckReport(name));
  }
  for (const value of ["metrics", "assess", "check", "", null, undefined, 3]) {
    assert.ok(!isReportName(value)); assert.ok(!isReportView(value)); assert.ok(!isCheckReport(value));
  }
});

test("Calibration by threshold reads no arguments, once per choice", () => {
  assert.deepEqual(GRAPH_ARGUMENTS.check_threshold_calibration, { kind: "none", min: 0, max: 0, single: true });
  assert.equal(readsArguments("check_threshold_calibration", []), true);
  for (const args of [["age"], [""], ["0"]]) assert.equal(readsArguments("check_threshold_calibration", args), false, String(args));
  const key = graphKey("check_threshold_calibration", []);
  assert.equal(key, "check_threshold_calibration:");
  assert.deepEqual(parseGraphKey(key), { kind: "check_threshold_calibration", inputs: [] });
  assert.equal(parseGraphKey("check_threshold_calibration:age"), null);
});

test("a facet's key is its parent's with the facet's kind, and parses back to it, whatever the split's name", () => {
  assert.deepEqual(GRAPH_FACETS, { check_compare_threshold: { of: "check_compare", mode: "threshold" } });
  for (const split of [[], ["year"], ["a:b"], ["c|d"], ["50%"], ["a:b|c"]]) {
    const parent = /** @type {import('../../src/superglm/editor/app/api/contracts.js').AddedGraphKey} */ (graphKey("check_compare", split));
    const key = facetKey("check_compare_threshold", parent);
    assert.equal(key, `check_compare_threshold${parent.slice("check_compare".length)}`, String(split));
    assert.deepEqual(parseFacetKey(key), { kind: "check_compare_threshold", parent, inputs: split });
    assert.equal(isFacetKey(key), true);
    assert.equal(isGraphEvidenceKey(key), true);
    // A facet is never a graph: never a view, never in the choice.
    assert.equal(parseGraphKey(key), null);
    assert.equal(isAddedGraphKey(key), false);
    assert.equal(reportKindOf(key), "check_compare_threshold");
  }
  // A tail its parent does not read, or an unknown kind, is no facet.
  for (const key of ["check_compare_threshold:a|b", "check_compare_threshold", "check_compare_threshold:%E0", "check_mean_threshold:",
    "check_compare:", "", null]) {
    assert.equal(parseFacetKey(key), null, String(key));
  }
});

test("the bodies asked on open are Calibration by threshold and the By threshold facet, by any key of theirs", () => {
  assert.deepEqual([...ON_OPEN_REPORTS], ["check_threshold_calibration", "check_compare_threshold"]);
  assert.equal(isOnOpenKey("check_threshold_calibration:"), true);
  assert.equal(isOnOpenKey(facetKey("check_compare_threshold", /** @type {any} */ (graphKey("check_compare", ["year"])))), true);
  for (const key of ["check_compare:", "check_compare:year", "check_qq", "check_exceedance:25000", "validation", "nonsense", null]) {
    assert.equal(isOnOpenKey(key), false, String(key));
  }
});

// The splice fields of the plan's payload contracts (§6.1, §6.2), which tsc also checks the
// fixtures against. Python's payloads carry these names; the page reads no other.
test("the splice payloads carry the fields of their contracts", () => {
  const sorted = (/** @type {object} */ value) => Object.keys(value).sort();
  assert.deepEqual(sorted(spliceState("split")), [
    "fitted_share", "method", "observed_share", "pieces", "share_source", "tail_shape", "threshold", "unit",
  ]);
  assert.deepEqual(sorted(spliceState("split").tail_shape), ["level", "lower", "upper", "value", "varies"]);
  assert.deepEqual(sorted(spliceSummary("layer")), [
    "available", "fitted_share", "header", "in_force", "in_force_share", "kind", "model_revision", "observed_share",
    "pieces", "request_sequence", "rows", "share_source", "source", "tail_shape", "threshold", "unit",
  ]);
  // A summary asked with no sequence answers null for it.
  assert.equal(spliceSummary("layer", { request_sequence: null }).request_sequence, null);
  assert.deepEqual(sorted(spliceSummary("split").pieces[0]), ["converged", "label", "piece", "rows", "terms"]);
  // §6.1: the session tools a splice does not offer, each with its sentence.
  const unavailable = spliceSnapshot("split").unavailable ?? {};
  assert.deepEqual(sorted(unavailable), [
    "cv", "export_final", "export_structure", "export_xlsx", "final_fit", "metrics", "profile_distribution",
    "rating_table", "refit", "refit_offset", "save_session", "structural",
  ]);
  assert.equal(unavailable.structural, STRUCTURAL);
  for (const [key, term] of Object.entries(splitTerms())) {
    for (const field of ["piece", "piece_label", "piece_note", "parameter", "parameter_label", "parameter_role",
      "term_label", "title", "x_label", "y_label", "display", "knots", "shape", "unavailable", "pending", "unseen",
      "unsmoothed"]) {
      assert.ok(field in term, `${key} ${field}`);
    }
    // Every term tool off, the Knots tool and the shape tools off with the structural sentence.
    assert.deepEqual(sorted(term.unavailable ?? {}), ["free_levels", "special", "unseen", "unsmoothed"], key);
    assert.deepEqual([term.knots?.available, term.knots?.reason], [false, STRUCTURAL], key);
    assert.deepEqual([term.shape.available, term.shape.reason], [false, STRUCTURAL], key);
    assert.deepEqual([term.pending, term.unseen, term.unsmoothed], [null, null, false], key);
    // The piece's display transform: the exceedance a binomial model's on its link, else a log relativity.
    const expected = term.piece === "exceedance" ? EXCEEDANCE_DISPLAY.logit.display : { kind: "relativity", link: "log" };
    assert.deepEqual(term.display, expected, key);
  }
  assert.equal(splitTerms()["exceedance:region"].parameter_label, null);
  // The chance above is labelled as a binomial SuperGLM's under its link: odds only on a logit link.
  const exceedance = (/** @type {Record<string, import('../../src/superglm/editor/app/api/contracts.js').TermPayload>} */ terms) =>
    [terms["exceedance:age"].display, terms["exceedance:age"].y_label, terms["exceedance:age"].piece_note];
  const answers = "How often a value goes above";
  assert.deepEqual(exceedance(splitTerms()), [{ kind: "relativity", link: "logit" }, "relativity of the odds", `${answers} · odds`]);
  assert.deepEqual(exceedance(probitTerms()), [{ kind: "additive", link: "probit" }, "effect on the probit scale", answers]);
  const entry = spliceEdit("exceedance:region", "1a2b3c4");
  assert.deepEqual([entry.piece, entry.piece_label, entry.predictor, entry.predictor_label],
    ["exceedance", "Chance of passing 10,000", "exceedance", null]);
  // A Revert acts in every piece: it names none.
  const revert = spliceRevert("2b3c4d5");
  assert.deepEqual([revert.piece, revert.piece_label, revert.predictor, revert.predictor_label],
    [null, null, null, null]);
  // The one-risk view the page cannot draw keeps every risk's predictors, with no body family
  // and no axis.
  const risk = spliceRiskUnavailable();
  assert.deepEqual([risk.kind, risk.splice.body_family, risk.amount_axis, risk.layer_check], ["unavailable", null, null, null]);
  assert.equal(risk.risks.length, 1);
  assert.deepEqual(risk.reference.fitted.body.length, 3);
});
