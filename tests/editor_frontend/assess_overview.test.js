// @ts-nocheck

import assert from "node:assert/strict";
import test from "node:test";

import { CHECK_REPORTS } from "../../src/superglm/editor/app/api/contracts.js";
import { createInitialEditorState } from "../../src/superglm/editor/app/state/store.js";
import {
  cvCard,
  drawOverview,
  finalCard,
  overviewCards,
  overviewGroups,
  overviewMarkup,
  smoothingCard,
  validationCard
} from "../../src/superglm/editor/app/views/assess_overview.js";
import { CHECK_FIXTURE as FIXTURE, withCurrentChecks } from "./check_evidence.js";
import { SPLICE_SESSION_OFF } from "./splice_payloads.js";

// Trimmed from a SuperLSS session's /report (demo 8767) and a bare Poisson GLM's.
const LSS_LABELS = { log_score: "Log score", crps: "CRPS", actual_expected: "Actual / expected" };
const LSS_TRAIN = {
  name: "train", label: "Train", n_obs: 1342,
  metrics: { edited: { log_score: 10.412507243415122, crps: 8304.057816712328, actual_expected: 0.9884475876742346 } }
};
const LSS_VALIDATION_SPLIT = {
  name: "validation", label: "Validation", n_obs: 331,
  metrics: { edited: { log_score: 10.388618691811986, crps: 7790.3547609357865, actual_expected: 0.915438108068378 } }
};
const LSS_VALIDATION = {
  available: true, report: "validation",
  note: "Each split is scored by the model as edited. Δ is the change from the original model, the one the editor was opened with.",
  metric_labels: LSS_LABELS, compares_edit: false, splits: [LSS_TRAIN, LSS_VALIDATION_SPLIT]
};
const TRAIN_ONLY_NOTE = "No explicit split data supplied; metrics are in-sample on retained fit data.";
const GLM_TRAIN_ONLY = {
  available: true, report: "validation", note: TRAIN_ONLY_NOTE,
  metric_labels: {
    deviance: "Deviance", aic: "AIC", bic: "BIC", log_likelihood: "Log Likelihood",
    explained_deviance: "Explained Deviance", pearson_chi2: "Pearson Chi2", effective_df: "Total EDF"
  },
  compares_edit: false,
  splits: [{ name: "train", label: "Train", n_obs: 800, metrics: { edited: { deviance: 512.3, aic: 1604.5 } } }]
};
const NO_DATA = "No retained fit data is available for metrics.";
// A split's refusal, as lss_split_reason words it and split_metrics_payload sends it in "error".
const NO_QUOTE = "The Validation split cannot be scored with its weights: the model's family has no likelihood for weights like these. Pass the split without weights to score it.";
const LSS_CV = {
  available: true, report: "cv", note: "",
  header: { supplied: true, n_folds: 5, splitter: "KFold", n_rows: 1342 },
  metrics: [
    { name: "nll", label: "Log score", short: "Log score", lower_is_better: true },
    { name: "crps", label: "CRPS", short: "CRPS", lower_is_better: true }
  ],
  final_fit: { available: true, reason: null, note: null, done: false, stale: false, n_rows: null, has_test_split: false },
  results: [{
    label: "As supplied", origin: "supplied", model_revision: null, stale: false, held_out: true,
    folds: [0, 1, 2, 3, 4].map((fold) => ({ fold })),
    mean: { nll: 10.418178314830914, crps: 8348.629629222844 },
    std: { nll: 0.04863675282064414, crps: 296.53517660807745 }
  }]
};
const NO_CV = {
  ...LSS_CV,
  note: "No cross-validation result was supplied. Pass cv=cross_validate(..., return_estimators=True) to edit().",
  header: { supplied: false, n_folds: 0, splitter: null, n_rows: null },
  results: []
};
const NO_FINAL_ROWS = "Final fit needs the rows the model was fitted on.";
// final_fit.reason, and the snapshot's unavailable.final_fit, of a SuperLSS saved without its fit settings.
const NO_FIT_SETTINGS = "This model has no recorded fit settings, so the editor cannot refit it. Fit it again with this version of superglm, then open it in the editor.";
// final_fit.note on a book with no validation rows, before and after a final fit (bare GLM).
const TRAIN_ONLY_FINAL = "No validation data was supplied, so Final fit uses the train rows only.";
function trainOnly(payload) {
  return { ...payload, final_fit: { ...payload.final_fit, note: TRAIN_ONLY_FINAL } };
}

function withDelta(delta) {
  return { ...LSS_VALIDATION_SPLIT, metrics: { ...LSS_VALIDATION_SPLIT.metrics, delta: { log_score: delta } } };
}
function staleRun(payload) {
  const run = { ...payload.results[0], label: "Current model", origin: "run", stale: true };
  return { ...payload, results: [...payload.results, run] };
}
function finalDone(payload, rows, stale) {
  return { ...payload, final_fit: { ...payload.final_fit, done: true, stale, n_rows: rows } };
}
function refused(payload, reason) {
  return { ...payload, final_fit: { ...payload.final_fit, available: false, reason } };
}
const VERDICTS = {
  converged: "Converged. The smoothing search passed its own check.",
  loose: "Converged loosely. The search stopped near its tolerance.",
  not_converged: "Did not converge. The smoothing search stopped before its check passed.",
  fixed: "No smoothing search. The smoothing is held where REML chose it."
};
function fits(statuses) {
  return {
    report: "diagnose", available: true, note: "Folds from the cross-validation result you supplied.",
    fits: statuses.map((status, i) => ({ id: `fit-${i}`, label: `Fit ${i}`, status, verdict: VERDICTS[status] }))
  };
}
function snapshot(revision = 0) {
  return {
    model_revision: revision, selected_term: "age",
    terms: {
      age: {
        kind: "spline", term_type: "spline", x: [1], y: [1], original_y: [1], previous_y: null,
        levels: null, n_points: 1, controls: null, group_display: null, impact: {},
        shape: { available: true, reason: null, ranges: [], support: null, specials: [] }
      }
    },
    selection: { age: [0] }, undo_redo: { undo: null, redo: null }, timeline: [{ kind: "marker" }],
    in_force_is_original: true
  };
}

test("Validation reads the report's first score on the validation split", () => {
  assert.deepEqual(validationCard(LSS_VALIDATION),
    { value: "Log score 10.4", note: "Validation, 331 rows" });
  assert.deepEqual(validationCard({ ...LSS_VALIDATION, compares_edit: true, splits: [withDelta(-0.25)] }).note,
    "Validation, 331 rows · Δ -0.25");
  // A held-out change carries its paired SE, in the card as in the table.
  const paired = withDelta(-0.25);
  paired.metrics.paired = { [Object.keys(paired.metrics.delta)[0]]: { difference: -0.25, se: 0.0812, t: -3.1, n: 331, per_weight: null } };
  assert.equal(validationCard({ ...LSS_VALIDATION, compares_edit: true, splits: [paired] }).note, "Validation, 331 rows · Δ -0.25 ± 0.081");
  assert.deepEqual(validationCard(GLM_TRAIN_ONLY),
    { value: "Deviance 512.3", note: TRAIN_ONLY_NOTE });
  assert.deepEqual(validationCard({ available: false, splits: [], metric_labels: {}, note: NO_DATA }),
    { value: "—", note: NO_DATA });
});

test("a Validation split the model could not score shows the report's reason, with no change", () => {
  const refusedSplit = { name: "validation", label: "Validation", n_obs: 331, source: "validation", available: false, error: NO_QUOTE };
  assert.deepEqual(validationCard({ ...LSS_VALIDATION, splits: [LSS_TRAIN, refusedSplit] }),
    { value: "—", note: NO_QUOTE });
  assert.deepEqual(validationCard({ ...LSS_VALIDATION, compares_edit: true, splits: [LSS_TRAIN, refusedSplit] }),
    { value: "—", note: NO_QUOTE });
  // No split scored at all: the report names no score column, and the refusal still shows.
  const unscoredTrain = {
    ...LSS_TRAIN, metrics: { edited: { log_score: null, crps: null, actual_expected: null } }
  };
  assert.deepEqual(validationCard({ ...LSS_VALIDATION, splits: [unscoredTrain, refusedSplit] }),
    { value: "—", note: NO_QUOTE });
});

test("Cross-validation reads the newest result's first score", () => {
  assert.deepEqual(cvCard(LSS_CV), { value: "Log score 10.4182 ± 0.0486", note: "As supplied · 5 folds" });
  assert.deepEqual(cvCard(staleRun(LSS_CV)).note, "Current model, earlier model · 5 folds");
  assert.deepEqual(cvCard(NO_CV), { value: "—", note: "No cross-validation result supplied" });
});

test("Final fit reads the cv report's final_fit", () => {
  assert.deepEqual(finalCard(LSS_CV), { value: "Not run", note: "Run Final fit on all rows from Cross-validation." });
  assert.deepEqual(finalCard(finalDone(LSS_CV, 400, false)), { value: "400 rows", note: "Refitted on train and validation rows." });
  assert.equal(finalCard(finalDone(LSS_CV, 400, true)).note, "The model changed after the final fit.");
  assert.equal(finalCard(refused(LSS_CV, NO_FINAL_ROWS)).note, NO_FINAL_ROWS);
});

test("Final fit on a book with no validation rows says it refits on the train rows", () => {
  assert.deepEqual(finalCard(trainOnly(LSS_CV)), { value: "Not run", note: TRAIN_ONLY_FINAL });
  const done = finalCard(trainOnly(finalDone(LSS_CV, 800, false)));
  assert.deepEqual(done, { value: "800 rows", note: TRAIN_ONLY_FINAL });
  assert.doesNotMatch(done.note, /train and validation/);
  // The model moving past the final fit, and a refusal, say so over the note.
  assert.equal(finalCard(trainOnly(finalDone(LSS_CV, 800, true))).note, "The model changed after the final fit.");
  assert.equal(finalCard(refused(trainOnly(LSS_CV), NO_FINAL_ROWS)).note, NO_FINAL_ROWS);
});

test("Smoothing search counts the fits", () => {
  assert.equal(smoothingCard(fits(["converged", "converged", "loose"])).value, "3 of 3 fits converged");
  assert.equal(smoothingCard(fits(["converged", "not_converged", "converged"])).value, "1 of 3 fits did not converge");
  assert.equal(smoothingCard(fits(["fixed"])).value, "No smoothing search.");
  assert.equal(smoothingCard(fits(["converged"])).value, "Converged.");
  assert.equal(smoothingCard(fits(["converged"])).note, "Folds from the cross-validation result you supplied.");
});

test("a card with nothing yet says it is loading, or unavailable", () => {
  const evidence = createInitialEditorState(snapshot(0)).request.evidence;
  const cards = overviewCards(evidence);
  assert.deepEqual(cards.map((c) => [c.id, c.value, c.note]), [
    ["validation", "—", "Loading report..."], ["cv", "—", "Loading report..."],
    ["final", "—", "Loading report..."], ["diagnose", "—", "Loading report..."]]);
  const failed = overviewCards({ ...evidence, cv: { ...evidence.cv, status: "error", error: "boom" } });
  assert.deepEqual(failed.filter((c) => c.id === "cv" || c.id === "final").map((c) => [c.value, c.note, c.freshness]), [
    ["—", "Report unavailable.", "error"], ["—", "Report unavailable.", "error"]]);
});

test("a splice's Cross-validation card reads the cv report and its Final fit card says it is not offered, whatever that report holds", () => {
  const evidence = createInitialEditorState(snapshot(0)).request.evidence;
  const held = { ...evidence, cv: { ...evidence.cv, status: "current", payload: finalDone(LSS_CV, 400, false) } };
  const cards = overviewCards(held, { offered: [], compare: false, off: SPLICE_SESSION_OFF, splice: true });
  const [cv, final] = cards.filter((c) => c.id === "cv" || c.id === "final");
  assert.deepEqual([cv.value, cv.note], [cvCard(held.cv.payload).value, cvCard(held.cv.payload).note]);
  assert.deepEqual([final.value, final.note, final.freshness],
    ["—", "A final fit is not offered for a splice yet.", "current"]);
  // A session that offers both reads the cv report as before.
  const offered = overviewCards(held, { offered: [], compare: false, off: {} });
  assert.deepEqual(offered.filter((c) => c.id === "final").map((c) => c.value), ["400 rows"]);
});

test("a SuperLSS with no recorded fit settings reads its Final fit status from the cv report, as before splices", () => {
  // Its snapshot names final_fit off too, but only a splice's cards answer from that sentence.
  const evidence = createInitialEditorState(snapshot(0)).request.evidence;
  const held = { ...evidence, cv: { ...evidence.cv, status: "current", payload: refused(LSS_CV, NO_FIT_SETTINGS) } };
  const cards = overviewCards(held, { offered: [], compare: false, off: { final_fit: NO_FIT_SETTINGS } });
  assert.deepEqual(cards.filter((c) => c.id === "final").map((c) => [c.value, c.note]), [["Not run", NO_FIT_SETTINGS]]);
});

test("a card shows its report's payload, and Final fit takes the freshness of the cv report", () => {
  const evidence = createInitialEditorState(snapshot(0)).request.evidence;
  const cards = overviewCards({
    ...evidence,
    validation: { ...evidence.validation, status: "current", payload: LSS_VALIDATION },
    cv: { ...evidence.cv, status: "stale", payload: finalDone(LSS_CV, 400, false) },
    diagnose: { ...evidence.diagnose, status: "updating", payload: fits(["converged", "loose"]) }
  });
  assert.deepEqual(cards.map((c) => [c.id, c.value, c.freshness]), [
    ["validation", "Log score 10.4", "current"],
    ["cv", "Log score 10.4182 ± 0.0486", "stale"],
    ["final", "400 rows", "stale"],
    ["diagnose", "2 of 2 fits converged", "updating"]]);
});

test("a number from an earlier report says so in words, in sight where its update failed", () => {
  const evidence = createInitialEditorState(snapshot(0)).request.evidence;
  const held = (status, error = null) => ({ ...evidence.validation, status, payload: LSS_VALIDATION, error });
  const card = (validation) => overviewCards({ ...evidence, validation })[0];
  const face = (c) => [c.value, c.note, c.marker, c.markerShown];

  assert.deepEqual(face(card(held("current"))), ["Log score 10.4", "Validation, 331 rows", "", false]);
  // Asked again: the earlier number stays, muted, and a screen reader hears it is earlier.
  assert.deepEqual(face(card(held("updating"))),
    ["Log score 10.4", "Validation, 331 rows", "Earlier result, updating", false]);
  assert.deepEqual(face(card(held("stale"))),
    ["Log score 10.4", "Validation, 331 rows", "Earlier result, may be out of date", false]);
  // The update failed over a payload kept: the card says the number is earlier, and why.
  assert.deepEqual(face(card(held("stale", "Python stopped answering."))),
    ["Log score 10.4", "Update failed. Python stopped answering.", "Earlier result", true]);
  // A failure with nothing to keep, and a first request, show no number.
  assert.deepEqual(face(card({ ...evidence.validation, status: "error", error: "boom" })),
    ["—", "Report unavailable.", "", false]);
  assert.deepEqual(face(card(evidence.validation)), ["—", "Loading report...", "", false]);
});

test("a card shows its marker, clipped unless it is shown", () => {
  const evidence = createInitialEditorState(snapshot(0)).request.evidence;
  const failed = { ...evidence.validation, status: "stale", payload: LSS_VALIDATION, error: "offline" };
  const updating = { ...evidence.cv, status: "updating", payload: LSS_CV };
  const { root } = fakeCards();
  drawOverview(root, overviewGroups({ ...evidence, validation: failed, cv: updating }));
  const part = (id, name) => root.querySelector(`[data-card="${id}"]`).querySelector(`.assess-card-${name}`);
  assert.deepEqual([part("validation", "marker").textContent, part("validation", "marker").dataset.shown,
    part("validation", "note").textContent], ["Earlier result", "true", "Update failed. offline"]);
  assert.deepEqual([part("cv", "marker").textContent, part("cv", "marker").dataset.shown],
    ["Earlier result, updating", "false"]);
});

/** The page's evidence with every check of `reports` current, the reports still loading. */
function evidenceFrom(reports) {
  return withCurrentChecks(createInitialEditorState(snapshot(0)).request.evidence, reports);
}

test("the overview shows a check group only for checks the model offers", () => {
  const evidence = evidenceFrom(FIXTURE.calm);  // every report current
  assert.deepEqual(overviewGroups(evidence, { offered: [], compare: false }).map((g) => g.name), ["Reports"]);
  const groups = overviewGroups(evidence, { offered: [...CHECK_REPORTS], compare: false });
  assert.deepEqual(groups.map((g) => g.name), ["Reports", "Distribution", "Calibration", "Residuals"]);
  assert.ok(groups[1].cards.every((card) => card.thumbnail.startsWith("<svg")));
  // The cards are titled as the list names them, a check outside the offer has none.
  assert.deepEqual(groups.slice(1).flatMap((g) => g.cards.map((card) => card.title)),
    ["Q-Q plot", "PIT histogram", "Actual over expected", "Mean reliability", "Quantile calibration", "Residuals by input"]);
  const one = overviewGroups(evidence, { offered: ["check_ae"], compare: false });
  assert.deepEqual(one.map((g) => [g.name, g.cards.map((card) => card.id)]),
    [["Reports", ["validation", "cv", "final", "diagnose"]], ["Calibration", ["check_ae"]]]);
  assert.ok(groups[0].cards.every((card) => card.thumbnail === "" && card.flagged === false));
});

test("a flagged card is marked, and its thumbnail adds the fit only when compared", () => {
  const wrong = overviewGroups(evidenceFrom(FIXTURE.wrong), { offered: [...CHECK_REPORTS], compare: false });
  const cards = wrong.flatMap((g) => g.cards);
  assert.deepEqual(cards.filter((card) => card.flagged).map((card) => card.id),
    CHECK_REPORTS.filter((name) => FIXTURE.wrong[name].models.edited.flagged).sort((a, b) =>
      cards.findIndex((c) => c.id === a) - cards.findIndex((c) => c.id === b)));
  const { root, plot } = fakeCards();
  drawOverview(root, wrong);
  const node = (id) => root.querySelector(`[data-card="${id}"]`);
  assert.equal(node("check_qq").dataset.flagged, "true");
  assert.equal(node("validation").dataset.flagged, "false");
  assert.ok(plot("check_qq").innerHTML.startsWith('<svg class="check-plot"'));
  assert.match(overviewMarkup(wrong), /data-card="check_qq"[^]*?<span class="assess-card-plot" aria-hidden="true"><\/span>/);
  const edited = evidenceFrom(FIXTURE.edited);
  const thumb = (compare) => overviewGroups(edited, { offered: [...CHECK_REPORTS], compare })
    .flatMap((g) => g.cards).filter((card) => card.thumbnail);
  assert.ok(thumb(false).every((card) => !card.thumbnail.includes("check-original")));
  assert.ok(thumb(true).every((card) => card.thumbnail.includes('class="check-original"')));
});

test("Highlight outside the band moves a thumbnail's colours, never a card's flag or count", () => {
  const offered = [...CHECK_REPORTS];
  for (const fixture of [FIXTURE.wrong, FIXTURE.wrong_mean]) {
    const cards = (highlight) => overviewGroups(evidenceFrom(fixture), { offered, compare: false, highlight })
      .flatMap((g) => g.cards).filter((card) => card.thumbnail);
    const [off, on] = [cards(false), cards(true)];
    for (const [i, card] of off.entries()) {
      const flagged = fixture[card.id].models.edited.flagged;
      assert.deepEqual([card.flagged, card.value, card.note], [on[i].flagged, on[i].value, on[i].note], card.id);
      assert.equal(card.flagged, flagged, card.id);
      assert.ok(!card.thumbnail.includes("check-outside"), card.id);
      // A/E's thumbnail draws the predicted-Mean bands alone, and a group may leave elsewhere.
      if (on[i].thumbnail.includes('class="check-outside"')) assert.ok(flagged, card.id);
    }
  }
  const wrong = overviewGroups(evidenceFrom(FIXTURE.wrong), { offered, compare: false, highlight: true })
    .flatMap((g) => g.cards).filter((card) => card.thumbnail.includes('class="check-outside"'));
  assert.deepEqual(wrong.map((card) => card.id).sort(), ["check_calibration", "check_mean", "check_pit", "check_qq", "check_residuals"]);
  // Off unless given, as the view flag is.
  const plain = overviewGroups(evidenceFrom(FIXTURE.wrong), { offered, compare: false }).flatMap((g) => g.cards);
  assert.ok(plain.every((card) => !card.thumbnail.includes("check-outside")));
});

test("a check card waits, says it failed, and keeps an earlier result as a report card does", () => {
  const evidence = evidenceFrom(FIXTURE.wrong);
  const card = (state) => overviewGroups({ ...evidence, check_pit: { ...evidence.check_pit, ...state } },
    { offered: ["check_pit"], compare: false })[1].cards[0];
  const loading = card({ status: "updating", payload: null });
  assert.deepEqual([loading.value, loading.note, loading.flagged], ["—", "Loading check...", false]);
  assert.ok(loading.thumbnail.startsWith("<svg") && !loading.thumbnail.includes("<path"));
  assert.deepEqual([card({ status: "error", payload: null, error: "boom" }).note], ["boom"]);
  const failed = card({ status: "stale", error: "offline" });
  assert.deepEqual([failed.note, failed.marker, failed.markerShown, failed.flagged],
    ["Update failed. offline", "Earlier result", true, true]);
  assert.equal(card({ status: "updating" }).marker, "Earlier result, updating");
});

// The overview's cards on a minimal tree: the markup written is read back into one node per card,
// holding the parts it has, and every write to a part is counted.
class CardPart {
  constructor(name, writes) { this.name = name; this.writes = writes; this.html = ""; this.text = ""; this.dataset = {}; }
  get innerHTML() { return this.html; }
  set innerHTML(value) { this.writes.push(this.name); this.html = value; }
  get textContent() { return this.text; }
  set textContent(value) { this.text = value; }
}
function fakeCards() {
  const writes = [];
  let cards = [];
  const root = {
    set innerHTML(markup) {
      writes.push("build");
      cards = markup.split('<button class="assess-card"').slice(1).map((piece) => {
        const node = new CardPart("card", writes);
        node.dataset.card = /data-card="([^"]+)"/.exec(piece)[1];
        const parts = new Map(["assess-card-plot", "assess-card-value", "assess-card-marker", "assess-card-note"]
          .filter((name) => piece.includes(`class="${name}"`)).map((name) => [`.${name}`, new CardPart(name, writes)]));
        const plot = parts.get(".assess-card-plot");
        if (plot) plot.html = /<span class="assess-card-plot"[^>]*>(.*?)<\/span><span class="assess-card-value"/.exec(piece)[1];
        node.querySelector = (selector) => parts.get(selector) ?? null;
        return node;
      });
    },
    querySelectorAll: (selector) => (selector === "[data-card]" ? cards : []),
    querySelector: (selector) => cards.find((card) => selector === `[data-card="${card.dataset.card}"]`) ?? null,
  };
  globalThis.HTMLElement = CardPart;
  const plot = (id) => root.querySelector(`[data-card="${id}"]`)?.querySelector(".assess-card-plot") ?? null;
  return { root, writes, plot };
}

test("each check card holds its plot for good, and its one renderer draws what lands in it", () => {
  const { root, writes, plot } = fakeCards();
  const offered = ["check_qq"];
  const loading = overviewGroups(createInitialEditorState(snapshot(0)).request.evidence, { offered, compare: false });
  // A check not yet answered draws nothing in its plot, a cleanup's placeholder or none.
  for (const group of loading) for (const card of group.cards) card.thumbnail = "";
  drawOverview(root, loading);
  assert.notEqual(plot("check_qq"), null);
  assert.equal(plot("validation"), null);
  const answered = overviewGroups(evidenceFrom(FIXTURE.calm), { offered, compare: false });
  writes.length = 0;
  drawOverview(root, answered);
  assert.ok(plot("check_qq").innerHTML.startsWith('<svg class="check-plot"'));
  assert.deepEqual(writes, ["assess-card-plot"]);
  // The same drawing again writes nothing; the cards were built once.
  writes.length = 0;
  drawOverview(root, overviewGroups(evidenceFrom(FIXTURE.calm), { offered, compare: false }));
  assert.deepEqual(writes, []);
});

test("a graph's card carries its remove button beside it, an added graph's card its name, and \"+\" comes last", async () => {
  const { assessGroups } = await import("../../src/superglm/editor/app/state/assess.js");
  const { DEFAULT_GRAPH_CHOICE, chooseGraph } = await import("../../src/superglm/editor/app/state/graph_choice.js");
  const { graphKey } = await import("../../src/superglm/editor/app/api/contracts.js");
  const offered = [...CHECK_REPORTS, "check_residual_map", "check_worm"];
  const choice = chooseGraph(DEFAULT_GRAPH_CHOICE, { type: "add", kind: "check_residual_map", inputs: ["age", "group"] });
  const groups = assessGroups(choice, offered, ["age", "group"]);
  const key = graphKey("check_residual_map", ["age", "group"]);
  const evidence = { ...evidenceFrom(FIXTURE.calm) };
  const cards = overviewGroups(evidence, { offered: [...CHECK_REPORTS], groups, compare: false });
  assert.deepEqual(cards.at(-1).cards.map((card) => [card.id, card.title, card.value]),
    [["check_residuals", "Residuals by input", cards.at(-1).cards[0].value], [key, "Residual map · age × group", "—"]]);
  assert.equal(cards.at(-1).cards[1].note, "Loading check...");
  const markup = overviewMarkup(cards, { shown: true, open: false });
  assert.match(markup, new RegExp(`data-remove="${key.replace(/[|]/g, "\\|")}" aria-label="Remove Residual map · age × group"`));
  assert.match(markup, /data-remove="check_qq" aria-label="Remove Q-Q plot"/);
  assert.doesNotMatch(markup, /data-remove="validation"/);
  // The remove button is beside the card's own button, never inside it.
  for (const piece of markup.split('<button class="assess-card"').slice(1)) {
    assert.ok(piece.indexOf("</button>") < (piece.indexOf("<button") === -1 ? Infinity : piece.indexOf("<button")));
  }
  assert.ok(markup.endsWith('<span>Add a graph</span></button></div>'));
  assert.doesNotMatch(overviewMarkup(cards), /data-plus/);
  // A window that may not change the choice draws no remove button on any card.
  const fixed = overviewGroups(evidence, { offered: [...CHECK_REPORTS], groups, compare: false, removable: false });
  assert.doesNotMatch(overviewMarkup(fixed), /data-remove|assess-card-remove/);
  assert.equal(fixed.flatMap((group) => group.cards).length, cards.flatMap((group) => group.cards).length);
  // An answered map's card reads its cells and its largest z against the band.
  const { graphPayload } = await import("./graph_payloads.js");
  const answered = overviewGroups({ ...evidence, [key]: { ...evidence.check_qq, status: "current", payload: graphPayload("check_residual_map", "wrong_mean") } },
    { offered: [...CHECK_REPORTS], groups, compare: false }).at(-1).cards[1];
  assert.match(answered.value, /^\d+ of 39 cells outside the band$/);
  assert.match(answered.note, /^Largest \|z\| \d+\.\d against 3\.23$/);
  assert.equal(answered.flagged, true);
});
