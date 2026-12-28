import assert from "node:assert/strict";
import test from "node:test";

import { createEditorActions } from "../../src/superglm/editor/app/state/actions.js";
import {
  createEditorStore,
  createInitialEditorState
} from "../../src/superglm/editor/app/state/store.js";

const summaryModulePath = "../../src/superglm/editor/app/summary.js";
const {
  applySummaryView,
  refitPendingTransition,
  refreshSummary,
  renderSummary,
  runDistributionProfile,
  revertTransition,
  runOffsetRefit,
  stageBasis,
  stageCollapse,
  stageKnots,
  stageOnCurve,
  stageReference,
  stageShapeRange,
  stageSpecial,
  stageUngroup
} = await import(summaryModulePath);

/**
 * @param {number} revision
 * @returns {import("../../src/superglm/editor/app/api/contracts.js").EditorSnapshot}
 */
function snapshot(revision) {
  return {
    model_revision: revision,
    selected_term: "age",
    terms: {
      age: {
        kind: "spline", term_type: "spline", x: [1], y: [1], original_y: [1],
        previous_y: null, levels: null, n_points: 1, controls: null,
        group_display: null, impact: {}, shape: { available: true, reason: null, ranges: [], support: null, specials: [] }
      }
    },
    selection: { age: [0] },
    undo_redo: { undo: null, redo: null },
    timeline: [{ kind: "marker" }],
    in_force_is_original: true
  };
}

function profileTraceNodes() {
  return {
    summaryStatus: { textContent: "" },
    summaryNote: { textContent: "" },
    summaryFrame: { innerHTML: "", setAttribute: () => {} },
    profileProgress: {
      hidden: true,
      classList: { toggle: () => {} }
    },
    profileTraceStatus: { textContent: "" },
    profileTraceLegend: { innerHTML: "" },
    profileTracePlot: { innerHTML: "" },
    profileTraceTable: { innerHTML: "" }
  };
}

function compactSummaryNodes() {
  return {
    summaryStatus: { textContent: "" },
    summaryNote: { textContent: "" },
    summaryFrame: { innerHTML: "", setAttribute: () => {} }
  };
}

/**
 * @param {"expanded"|"grouped"} levelDisplay
 * @param {{hasLevelGroups?:boolean}} [options]
 */
function compactLevelSummary(levelDisplay, { hasLevelGroups = true } = {}) {
  const expanded = levelDisplay === "expanded";
  return {
    available: true,
    label: "Summary",
    level_display: levelDisplay,
    html: `<p>Full ${levelDisplay}</p>`,
    compact: {
      model: {},
      level_display: levelDisplay,
      has_level_groups: hasLevelGroups,
      level_groups: hasLevelGroups
        ? [{
          feature: "territory",
          group_id: "G1",
          members: ["B", "C", '<img src=x onerror="alert(1)">']
        }]
        : [],
      rows: expanded
        ? ["B", "C"].map((member) => ({
          name: `territory[${member}]`,
          group: "territory",
          level_group: "G1",
          kind: "coef",
          coef: 0.2,
          se: 0.1,
          p_value: 0.04,
          sig_code: "*",
          sig_class: "sig-standard"
        }))
        : [{
          name: "territory",
          group: "territory",
          level_group: "G1",
          kind: "coef",
          coef: 0.2,
          se: 0.1,
          p_value: 0.04,
          sig_code: "*",
          sig_class: "sig-standard"
        }]
    }
  };
}

/** @param {[number, number] | null} ci @param {string} ciStatus @param {string} [name] */
function compactSummaryMarkup(ci, ciStatus, name = "tweedie_p") {
  const nodes = {
    summaryStatus: { textContent: "" },
    summaryNote: { textContent: "" },
    summaryFrame: { innerHTML: "" }
  };
  renderSummary({
    available: true,
    label: "Summary",
    html: "",
    compact: {
      model: {
        family: "Tweedie",
        link: "Log",
        method: "PIRLS",
        [name]: 1.55,
        [`${name}_ci`]: ci,
        [`${name}_ci_status`]: ciStatus
      },
      rows: []
    }
  }, nodes);
  return nodes.summaryFrame.innerHTML;
}

/**
 * @param {string | undefined} ciStatus
 * @param {string} [parameter]
 * @param {[number | null, number | null]} [ci]
 */
async function completedProfileLegend(ciStatus, parameter = "tweedie_p", ci = [null, null]) {
  const nodes = profileTraceNodes();
  const result = { available: false, label: "Profiled model", error: "No compact summary" };
  const isNb2 = parameter === "nb2_theta";
  let requestCount = 0;
  const request = async () => {
    requestCount += 1;
    if (requestCount === 1) {
      return { status: "running", phase: "profile_ci", job_id: "job-ci", trace: [] };
    }
    return {
      status: "complete",
      parameter,
      trace: [{ [isNb2 ? "theta" : "p"]: 1.55, nll: 0.1 }],
      profile_estimate: {
        parameter: isNb2 ? "theta" : "p",
        label: isNb2 ? "theta_hat" : "p_hat",
        value: 1.55,
        ci_low: ci[0],
        ci_high: ci[1],
        ci_status: ciStatus
      },
      result
    };
  };

  await runDistributionProfile(
    nodes,
    parameter,
    async () => {},
    { request, pause: async () => {} }
  );
  return nodes;
}

test("structural changes are staged through one route, levels by label", () => {
  assert.deepEqual(stageCollapse("region", ["B", "C"]), {
    name: "collapse levels",
    path: "/stage",
    payload: { operation: "collapse", term: "region", params: { levels: ["B", "C"] } }
  });
  assert.deepEqual(stageUngroup("region", ["B"]), {
    name: "ungroup levels",
    path: "/stage",
    payload: { operation: "ungroup", term: "region", params: { levels: ["B"] } }
  });
  assert.deepEqual(stageReference("region", "B+C"), {
    name: "set reference",
    path: "/stage",
    payload: { operation: "set_reference", term: "region", params: { level: "B+C" } }
  });
  // The join is the toggle's choice; Tangent when no choice is given.
  assert.deepEqual(stageShapeRange("age", 30, 45, 1), {
    name: "make a Line range",
    path: "/stage",
    payload: {
      operation: "shape", term: "age", params: { lo: 30, hi: 45, degree: 1, join: "tangent" }
    }
  });
  assert.deepEqual(stageShapeRange("band", "B2", "B4", 0, "kink").payload.params, {
    lo: "B2", hi: "B4", degree: 0, join: "kink"
  });
  assert.deepEqual(refitPendingTransition(1), {
    name: "refit 1 waiting change",
    path: "/refit_pending",
    payload: {},
    blocking: false
  });
  assert.equal(refitPendingTransition(3).name, "refit 3 waiting changes");
  assert.deepEqual(revertTransition(), {
    name: "revert to original model",
    path: "/revert_to_original",
    payload: {}
  });
});

test("a knot change is staged in one of its three forms", () => {
  assert.deepEqual(stageKnots("age", { count: 8, strategy: "quantile" }), {
    name: "re-place knots",
    path: "/stage",
    payload: { operation: "knots", term: "age", params: { count: 8, strategy: "quantile" } }
  });
  assert.deepEqual(stageKnots("age", { count: 8, strategy: "quantile_tempered", alpha: 0.4 })
    .payload.params, { count: 8, strategy: "quantile_tempered", alpha: 0.4 });
  const positions = [24.5, 31, 60.2];
  const placed = stageKnots("age", { positions });
  positions.push(90);
  assert.deepEqual(placed, {
    name: "place knots",
    path: "/stage",
    payload: { operation: "knots", term: "age", params: { positions: [24.5, 31, 60.2] } }
  });
  assert.deepEqual(stageKnots("band", { reset: true }), {
    name: "reset knots",
    path: "/stage",
    payload: { operation: "knots", term: "band", params: { reset: true } }
  });
});

test("a basis change is staged as a kind or a shrinkage", () => {
  assert.deepEqual(stageBasis("age", { kind: "cr" }), {
    name: "change the spline kind",
    path: "/stage",
    payload: { operation: "basis", term: "age", params: { kind: "cr" } }
  });
  assert.deepEqual(stageBasis("age", { select: true }), {
    name: "turn shrinkage on",
    path: "/stage",
    payload: { operation: "basis", term: "age", params: { select: true } }
  });
  assert.equal(stageBasis("age", { select: false }).name, "turn shrinkage off");
});

test("transition descriptor payloads are independent caller-owned values", () => {
  const levels = ["B", "C"];
  const first = stageCollapse("region", levels);
  first.payload.params.levels.push("D");
  levels.push("E");

  assert.deepEqual(first.payload.params.levels, ["B", "C", "D"]);
  assert.deepEqual(stageCollapse("region", ["B", "C"]).payload.params, { levels: ["B", "C"] });
});

test("rendering unchanged summary markup preserves the existing table DOM", () => {
  let writes = 0;
  let markup = "";
  /** @type {object | null} */
  let firstElementChild = null;
  const summaryFrame = {
    // Browsers serialize parsed HTML rather than returning the exact source
    // string. Character references are one common source of differences.
    get innerHTML() { return markup.replaceAll("&quot;", '"'); },
    set innerHTML(value) {
      writes += 1;
      markup = value;
      firstElementChild = value ? {} : null;
    },
    get firstElementChild() { return firstElementChild; }
  };
  const nodes = {
    summaryStatus: { textContent: "" },
    summaryNote: { textContent: "" },
    summaryFrame
  };
  const payload = { available: false, label: "Summary", error: 'Unavailable "now"' };

  renderSummary(payload, nodes);
  renderSummary(payload, nodes);

  assert.equal(writes, 1);

  markup = "";
  firstElementChild = null;
  renderSummary(payload, nodes);

  assert.equal(writes, 2);
  assert.match(markup, /Unavailable/);
});

/** A compact summary with integer-typed levels, as Python prints them. */
function bonusSummary() {
  /**
   * @param {string} name @param {string} group @param {string} sigClass
   * @param {Record<string, unknown>} [extra]
   */
  const row = (name, group, sigClass, extra = {}) => ({
    name, group, kind: "coef", sig_class: sigClass, ...extra
  });
  return {
    available: true,
    label: "Summary",
    html: "",
    compact: {
      model: {},
      level_display: "expanded",
      has_level_groups: false,
      level_groups: [],
      rows: [
        row("region[A]", "region", "sig-reference", { kind: "reference" }),
        row("bonus[1]", "bonus", "sig-reference", { kind: "reference" }),
        row("bonus[2]", "bonus", "sig-none", { coef: 0.1, p_value: 0.2 }),
        row("bonus[10]", "bonus", "sig-medium", { coef: 0.3, p_value: 0.004, sig_code: "**" })
      ]
    }
  };
}

test("the inspector search is reapplied on every render and marks its matches", () => {
  const view = { query: "1", termNames: ["region", "bonus"] };
  const nodes = {
    ...compactSummaryNodes(),
    summarySearchCount: { textContent: "" },
    summaryView: () => view
  };
  const payload = bonusSummary();

  renderSummary(payload, nodes);
  const first = nodes.summaryFrame.innerHTML;
  assert.match(first, /<tr class="summary-row sig-reference" data-term="bonus">/);
  assert.match(first, /bonus\[<mark>1<\/mark>\]/);
  assert.match(first, /bonus\[<mark>1<\/mark>0\]/);
  assert.match(first, /<tr class="summary-row sig-none" data-term="bonus" hidden>/);
  assert.match(first, /<tr class="summary-group-row[^"]*" data-term="region"[^>]* hidden>/);
  assert.equal(nodes.summarySearchCount.textContent, "1 term · 2 rows");

  // A refit sends a new payload; the frame is rebuilt and the search holds.
  const refit = bonusSummary();
  refit.html = "<p>Refitted</p>";
  renderSummary(refit, nodes);
  assert.notEqual(nodes.summaryFrame.innerHTML, first);
  assert.match(nodes.summaryFrame.innerHTML, /<tr class="summary-row sig-none" data-term="bonus" hidden>/);

  // A new query redraws the last payload without fetching it again.
  view.query = "10";
  applySummaryView(nodes);
  assert.match(nodes.summaryFrame.innerHTML, /bonus\[<mark>10<\/mark>\]/);
  assert.match(nodes.summaryFrame.innerHTML, /<tr class="summary-row sig-reference" data-term="bonus" hidden>/);
  assert.equal(nodes.summarySearchCount.textContent, "1 term · 1 row");

  view.query = "";
  applySummaryView(nodes);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, / hidden>|<mark>/);
  assert.equal(nodes.summarySearchCount.textContent, "");
});

test("the inspector filter is reapplied on every render", () => {
  /** @type {import("../../src/superglm/editor/app/views/summary_view.js").SummaryView} */
  const view = {
    query: "",
    termNames: ["region", "bonus"],
    filter: "waiting",
    waiting: { bonus: 1 },
    edited: ["region"]
  };
  const nodes = { ...compactSummaryNodes(), summaryView: () => view };
  const regionHidden = /<tr class="summary-group-row[^"]*" data-term="region"[^>]* hidden>/;
  const bonusHidden = /<tr class="summary-group-row[^"]*" data-term="bonus"[^>]* hidden>/;

  renderSummary(bonusSummary(), nodes);
  assert.match(nodes.summaryFrame.innerHTML, regionHidden);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, bonusHidden);

  // A refit sends a new payload; the frame is rebuilt and Waiting holds.
  const refit = bonusSummary();
  refit.html = "<p>Refitted</p>";
  renderSummary(refit, nodes);
  assert.match(nodes.summaryFrame.innerHTML, regionHidden);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, bonusHidden);

  // Edited, chosen on the drawn summary, holds through the next payload too.
  view.filter = "edited";
  applySummaryView(nodes);
  const edit = bonusSummary();
  edit.html = "<p>Edited</p>";
  renderSummary(edit, nodes);
  assert.match(nodes.summaryFrame.innerHTML, bonusHidden);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, regionHidden);
});

test("the chart's term is open and every other term folds to one line", () => {
  /** @type {import("../../src/superglm/editor/app/views/summary_view.js").SummaryView} */
  const view = {
    query: "",
    termNames: ["age", "region", "bonus"],
    currentTerm: "bonus",
    kinds: { age: "spline", region: "categorical", bonus: "categorical" },
    waiting: { region: 1 }
  };
  const nodes = { ...compactSummaryNodes(), summaryView: () => view };
  // A spline ahead of the categoricals: its whole-term test gives its line a p chip.
  const payload = bonusSummary();
  /** @type {Array<Record<string, unknown>>} */ (payload.compact.rows).unshift({
    name: "age", group: "age", kind: "spline", edf: 3.2, p_value: 2e-5,
    sig_class: "sig-strong", sig_code: "***"
  });

  renderSummary(payload, nodes);
  const markup = nodes.summaryFrame.innerHTML;

  assert.match(
    markup,
    /<tr class="summary-group-row summary-section" data-term="region" data-current="false">/
  );
  assert.match(markup, /data-summary-section="region" aria-expanded="false"/);
  assert.match(markup, /<span class="summary-section-kind">categorical<\/span><span class="summary-waiting">1 waiting<\/span>/);
  assert.match(markup, /<tr class="summary-row sig-reference" data-term="region" hidden>/);
  assert.match(markup, /data-summary-section="bonus" aria-expanded="true"/);
  assert.match(
    markup,
    /<span class="summary-p-chip sig-strong" title="p-value of the whole-term test">&lt;0\.001 \*\*\*<\/span>/
  );
  assert.doesNotMatch(markup, /data-term="bonus" hidden/);

  // Opened by hand, a folded term shows its rows; the chart's term may be closed.
  view.toggled = new Map([["region", true], ["bonus", false]]);
  applySummaryView(nodes);
  assert.match(nodes.summaryFrame.innerHTML, /<tr class="summary-row sig-reference" data-term="region">/);
  assert.match(nodes.summaryFrame.innerHTML, /<tr class="summary-row sig-none" data-term="bonus" hidden>/);
  // A categorical has no whole-term test, so its folded line carries no p chip.
  const bonusLine = nodes.summaryFrame.innerHTML.match(/<tr class="summary-group-row summary-section" data-term="bonus".*?<\/tr>/s);
  assert.ok(bonusLine);
  assert.match(bonusLine[0], /aria-expanded="false"/);
  assert.doesNotMatch(bonusLine[0], /summary-p-chip/);
});

test("every folded line gives its EDF to the same three significant figures", () => {
  const terms = { age: 11.2, brand: 11, area: 9, power: 3.2, region: 123.4, district: 1234.4 };
  const view = {
    query: "",
    termNames: Object.keys(terms),
    currentTerm: "age",
    kinds: Object.fromEntries(Object.keys(terms).map((name) => [name, "categorical"])),
  };
  const nodes = { ...compactSummaryNodes(), summaryView: () => view };
  renderSummary({
    available: true,
    label: "Summary",
    html: "",
    compact: {
      model: {},
      level_display: "expanded",
      has_level_groups: false,
      level_groups: [],
      rows: Object.entries(terms).map(([name, edf]) => ({
        name: `${name}[B]`, group: name, kind: "coef", edf, coef: 0.1, p_value: 0.2,
        sig_class: "sig-none"
      }))
    }
  }, nodes);

  const lines = [...nodes.summaryFrame.innerHTML.matchAll(
    /<span class="summary-section-edf">([^<]*)<\/span>/g
  )].map((match) => match[1]);
  // A whole EDF keeps its places, so an 11 reads beside an 11.2 as 11.0; one
  // too large for three figures keeps its whole part.
  assert.deepEqual(lines, ["EDF 11.2", "EDF 11.0", "EDF 9.00", "EDF 3.20", "EDF 123", "EDF 1234"]);
});

test("the header shows the model as chips and four tiles and steps aside for a search", () => {
  const view = { query: "", termNames: ["region", "bonus"] };
  const nodes = {
    ...compactSummaryNodes(),
    summaryHeader: { hidden: false },
    summaryModelChips: { innerHTML: "" },
    summaryTiles: { innerHTML: "" },
    summaryView: () => view
  };
  const payload = bonusSummary();
  payload.compact.model = {
    family: "Poisson",
    link: "Log",
    method: "MLE",
    deviance: 445.3,
    aic: 1125.7,
    bic: 1177.3,
    effective_df: 12.93,
    log_likelihood: -549.9
  };

  renderSummary(payload, nodes);

  assert.equal(
    nodes.summaryModelChips.innerHTML,
    '<span class="summary-chip">Poisson</span><span class="summary-chip">Log link</span>'
      + '<span class="summary-chip">MLE</span>'
  );
  const tiles = [...nodes.summaryTiles.innerHTML.matchAll(/<span>([^<]+)<\/span><strong[^>]*>([^<]+)</g)]
    .map((match) => [match[1], match[2]]);
  assert.deepEqual(tiles, [
    ["Deviance", "445.3"], ["AIC", "1125.7"], ["BIC", "1177.3"], ["Total EDF", "12.9"]
  ]);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, /summary-facts|Deviance|Log lik/);
  assert.equal(nodes.summaryHeader.hidden, false);

  view.query = "bonus";
  applySummaryView(nodes);
  assert.equal(nodes.summaryHeader.hidden, true);
});

test("the Total EDF tile says what AIC counts where that is another number", () => {
  const nodes = {
    ...compactSummaryNodes(),
    summaryHeader: { hidden: false },
    summaryModelChips: { innerHTML: "" },
    summaryTiles: { innerHTML: "" },
    summaryView: () => ({ query: "", termNames: [] })
  };
  const help = (/** @type {number | undefined} */ aicDf) => {
    const payload = bonusSummary();
    payload.compact.model = { aic: 1125.7, effective_df: 12.93, aic_df: aicDf };
    renderSummary(payload, nodes);
    const [, title, body] = nodes.summaryTiles.innerHTML
      .match(/tabindex="0" data-popover-title="([^"]*)" data-popover-body="([^"]*)"/) ?? [];
    assert.equal(title, "Total EDF");
    return body;
  };
  assert.match(help(15.41), /AIC counts 15\.4\b/);
  // Same rounded display value as Total EDF, and an older payload without aic_df.
  assert.doesNotMatch(help(12.94), /AIC/);
  assert.doesNotMatch(help(undefined), /AIC/);
});

test("expanded compact summary shows group indicators without a membership legend", () => {
  const nodes = compactSummaryNodes();

  renderSummary(compactLevelSummary("expanded"), nodes);

  assert.match(nodes.summaryFrame.innerHTML, /Level group/);
  assert.match(nodes.summaryFrame.innerHTML, /territory\[B\]/);
  assert.match(nodes.summaryFrame.innerHTML, /territory\[C\]/);
  assert.match(nodes.summaryFrame.innerHTML, />G1</);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, /Level groups \(territory\)/);
});

test("reference summary rows retain their emitted significance class", () => {
  const nodes = compactSummaryNodes();
  const payload = compactLevelSummary("expanded", { hasLevelGroups: false });
  payload.compact.rows[0].sig_class = "sig-reference";

  renderSummary(payload, nodes);

  assert.match(nodes.summaryFrame.innerHTML, /summary-row sig-reference/);
  assert.match(nodes.summaryFrame.innerHTML, /summary-se se-cell sig-reference/);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, /summary-row sig-unknown/);
});

test("grouped compact summary renders one row and escaped membership legend", () => {
  const nodes = compactSummaryNodes();

  renderSummary(compactLevelSummary("grouped"), nodes);

  assert.equal((nodes.summaryFrame.innerHTML.match(/<tr class="summary-row/g) || []).length, 1);
  assert.match(nodes.summaryFrame.innerHTML, /Level groups \(territory\):/);
  assert.match(nodes.summaryFrame.innerHTML, /G1/);
  assert.match(nodes.summaryFrame.innerHTML, /B, C/);
  assert.match(nodes.summaryFrame.innerHTML, /&lt;img src=x onerror=&quot;alert\(1\)&quot;&gt;/);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, /<img/);
  assert.match(nodes.summaryFrame.innerHTML, /aria-label="Level group membership"/);
});

test("ordinary compact summary remains a seven-column table", () => {
  const nodes = compactSummaryNodes();
  const payload = compactLevelSummary("expanded", { hasLevelGroups: false });

  renderSummary(payload, nodes);

  assert.equal((nodes.summaryFrame.innerHTML.match(/<th(?:\s|>)/g) || []).length, 7);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, /Level group/);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, /summary-level-group/);
});

test("a low-credibility row keeps its significance and gets its own marker", () => {
  // The advisory is not a verdict on the estimate: the rule behind it reads a
  // level's volume, or a standard error's size, and never the p-value.  The
  // editor used to render "QS" in the Sig column and recolour the SE cell,
  // which told a reader there was no significance to report (issue #239).
  const nodes = compactSummaryNodes();
  renderSummary({
    available: true,
    label: "Summary",
    html: "",
    compact: {
      model: {},
      level_display: "expanded",
      has_level_groups: false,
      level_groups: [],
      rows: [{
        name: "cat[RARE]",
        group: "cat",
        kind: "coef",
        coef: 8.2365,
        se: 0.1293,
        p_value: 0.0,
        sig_code: "***",
        sig_class: "sig-strong",
        advisory_code: "?",
        advisory_kind: "thin_level",
        quasi_separated: true
      }]
    }
  }, nodes);

  const markup = nodes.summaryFrame.innerHTML;
  assert.match(markup, /<th class="advisory-code"[^>]*>LC<\/th>/);
  assert.match(markup, /title="Low credibility: this level carries little experience"/);
  assert.match(markup, /<td class="sig-code">\*\*\*<\/td>/);
  assert.match(markup, /<td class="advisory-code"[^>]*>\?<\/td>/);
  // The SE cell still reports the p-value, and the advisory never claims the
  // estimate is unidentified.
  assert.match(markup, /class="summary-se se-cell sig-strong"/);
  assert.doesNotMatch(markup, /sig-qs/);
  assert.doesNotMatch(markup, /[Ss]eparat/);
});

test("an outsized-standard-error row is not labelled as thin", () => {
  // The two triggers are disjoint and license different row-level statements:
  // a thin level really is short of experience, while an outsized standard
  // error can be a predictor on a much smaller scale with the whole sample
  // behind it. The tooltip is a row-level statement, so it follows the trigger.
  const nodes = compactSummaryNodes();
  renderSummary({
    available: true,
    label: "Summary",
    html: "",
    compact: {
      model: {},
      level_display: "expanded",
      has_level_groups: false,
      level_groups: [],
      rows: [{
        name: "c",
        group: "c",
        kind: "coef",
        coef: 2.05e6,
        se: 7.0e4,
        p_value: 0.0,
        sig_code: "***",
        sig_class: "sig-strong",
        advisory_code: "?",
        advisory_kind: "outsized_se",
        quasi_separated: true
      }]
    }
  }, nodes);

  const markup = nodes.summaryFrame.innerHTML;
  assert.match(markup, /<td class="advisory-code"[^>]*>\?<\/td>/);
  assert.match(markup, /title="Outsized standard error[^"]*units"/);
  assert.doesNotMatch(markup, /little experience/);
  // And it still keeps its significance.
  assert.match(markup, /<td class="sig-code">\*\*\*<\/td>/);
});

test("direct summary helpers include the grouped level display", async () => {
  /** @type {Array<{path:string, body:Record<string, unknown>}>} */
  const calls = [];
  const response = { available: false, label: "Summary", error: "Unavailable" };
  /** @param {string} path @param {{body?:string}} [options] */
  const request = async (path, options = {}) => {
    calls.push({
      path,
      body: options.body ? JSON.parse(options.body) : {}
    });
    if (path === "/profile_distribution/start") {
      return { status: "complete", job_id: "job-grouped", result: response };
    }
    return response;
  };
  const nodes = {
    ...profileTraceNodes(),
    summarySource: { value: "selected" },
    summaryLevelDisplay: "grouped",
    refitOffset: { disabled: false }
  };

  await refreshSummary(nodes, { request });
  await runOffsetRefit(nodes, async () => {}, { request });
  await runDistributionProfile(
    nodes,
    "tweedie_p",
    async () => {},
    { request, pause: async () => {} }
  );

  assert.deepEqual(calls.map(({ path, body }) => [path, body.level_display]), [
    ["/summary", "grouped"],
    ["/refit_offset", "grouped"],
    ["/profile_distribution/start", "grouped"]
  ]);
});

test("offset refit keeps its source and markup for an obsolete level display", async () => {
  let levelDisplay = "expanded";
  const nodes = {
    ...compactSummaryNodes(),
    summarySource: { value: "selected" },
    get summaryLevelDisplay() {
      return levelDisplay;
    },
    refitOffset: { disabled: false }
  };
  /** @param {string} _path @param {{body:string}} options */
  const request = async (_path, options) => {
    assert.equal(JSON.parse(options.body).level_display, "expanded");
    levelDisplay = "grouped";
    nodes.summaryFrame.innerHTML = "<p>Current grouped summary</p>";
    return compactLevelSummary("expanded");
  };

  await runOffsetRefit(nodes, async () => {}, { request });

  assert.equal(nodes.summarySource.value, "selected");
  assert.equal(nodes.summaryFrame.innerHTML, "<p>Current grouped summary</p>");
});

test("distribution profile does not render a response for an obsolete level display", async () => {
  let levelDisplay = "expanded";
  const nodes = {
    ...profileTraceNodes(),
    get summaryLevelDisplay() {
      return levelDisplay;
    }
  };
  const result = compactLevelSummary("expanded");
  /** @param {string} path @param {{body:string}} options */
  const request = async (path, options) => {
    assert.equal(path, "/profile_distribution/start");
    assert.equal(JSON.parse(options.body).level_display, "expanded");
    levelDisplay = "grouped";
    nodes.summaryFrame.innerHTML = "<p>Current grouped summary</p>";
    return { status: "complete", job_id: "job-obsolete", result };
  };

  const payload = await runDistributionProfile(
    nodes,
    "tweedie_p",
    async () => {},
    { request, pause: async () => {} }
  );

  assert.strictEqual(payload, result);
  assert.equal(nodes.summaryFrame.innerHTML, "<p>Current grouped summary</p>");
});

test("direct summary helpers default legacy callers to expanded", async () => {
  /** @type {Array<Record<string, unknown>>} */
  const calls = [];
  const nodes = {
    ...compactSummaryNodes(),
    summarySource: { value: "selected" }
  };
  /** @param {string} _path @param {{body:string}} options */
  const request = async (_path, options) => {
    calls.push(JSON.parse(options.body));
    return { available: false, label: "Summary", error: "Unavailable" };
  };

  await refreshSummary(nodes, { request });

  assert.equal(calls[0].level_display, "expanded");
});

test("compact Tweedie summary shows the interval and has no method fact", () => {
  const markup = compactSummaryMarkup([1.4, 1.7], "available");

  assert.ok(markup.includes("[1.4, 1.7]"));
  assert.doesNotMatch(markup, /censored/);
  assert.doesNotMatch(markup, /Tweedie p method/);
});

test("compact Tweedie summary marks a censored interval", () => {
  const markup = compactSummaryMarkup([1.6, 1.7], "censored");

  assert.ok(markup.includes("[1.6, 1.7] censored"));
});

test("compact Tweedie summary says when no interval was computed", () => {
  const markup = compactSummaryMarkup(null, "not computed");

  assert.match(markup, /not computed/);
});

test("profile completion is accepted before the caller schedules new-revision evidence", async () => {
  /** @type {string[]} */
  const events = [];
  const result = { available: false, label: "Profiled model", error: "No compact summary" };
  const nodes = {
    summaryStatus: { textContent: "" },
    summaryNote: { textContent: "" },
    summaryFrame: {
      innerHTML: "",
      /** @param {string} name @param {string} value */
      setAttribute: (name, value) => events.push(`frame:${name}:${value}`)
    }
  };
  /** @param {string} path */
  const request = async (path) => {
    events.push(`request:${path}`);
    if (path.endsWith("/start")) return { status: "running", job_id: "job-7" };
    return { status: "complete", result };
  };

  const payload = await runDistributionProfile(
    nodes,
    "tweedie_p",
    async (/** @type {typeof result} */ accepted) => {
      events.push(`accepted:${accepted.label}`);
    },
    { request, pause: async () => {} }
  );

  assert.strictEqual(payload, result);
  assert.deepEqual(events.filter((event) => event.startsWith("request:")), [
    "request:/profile_distribution/start",
    "request:/profile_distribution/status/job-7"
  ]);
  assert.ok(events.indexOf("accepted:Profiled model") > events.indexOf(
    "request:/profile_distribution/status/job-7"
  ));
  assert.equal(events.some((event) => event.includes("/metrics")), false);
});

test("uncached Tweedie MLE profile reports that its CI was not computed", async () => {
  const nodes = await completedProfileLegend("not computed");

  assert.match(nodes.profileTraceLegend.innerHTML, /CI not computed/);
  assert.doesNotMatch(nodes.profileTraceLegend.innerHTML, /CI pending/);
  assert.doesNotMatch(nodes.profileTraceStatus.textContent, /profile CI/i);
});

test("censored Tweedie profile interval is marked censored", async () => {
  const nodes = await completedProfileLegend("censored", "tweedie_p", [1.6, 1.7]);

  assert.match(nodes.profileTraceLegend.innerHTML, /CI \[1\.6, 1\.7\] censored/);
});

// An approximate NB2 size interval must show its "approximate" label in both the trace legend and compact summary.
test("an approximate size interval is marked approximate", async () => {
  const nodes = await completedProfileLegend("approximate", "nb2_theta", [1.6, 1.7]);
  assert.match(nodes.profileTraceLegend.innerHTML, /CI \[1\.6, 1\.7\] approximate/);
  assert.match(compactSummaryMarkup([1.6, 1.7], "approximate", "nb_theta"), /\[1\.6, 1\.7\] approximate/);
});

// Each step of a size search records NLL at its own fitted mean, so loss can rise at the end;
// if this fails, the editor highlights an earlier step instead of the final size estimate.
test("a size search marks its last step, a power search its least loss", async () => {
  for (const { parameter, name, marked } of [{ parameter: "nb2_theta", name: "theta", marked: 2 }, { parameter: "tweedie_p", name: "p", marked: 1 }]) {
    const nodes = profileTraceNodes();
    const sizes = [1.12, 1.26, 0.87];
    const trace = [1.516, 1.502, 1.759].map((nll, step) => ({ step, [name]: sizes[step], nll }));
    const profile_estimate = { parameter: name, label: `${name}_hat`, value: sizes[marked] };
    const request = async () => ({ status: "complete", job_id: "job", parameter, trace, profile_estimate, result: {} });
    await runDistributionProfile(nodes, parameter, async () => {}, { request, pause: async () => {} });

    const dots = [...nodes.profileTracePlot.innerHTML.matchAll(/class="profile-trace-dot" cx="([^"]+)"/g)].map((m) => Number(m[1]));
    const best = /class="profile-trace-best" cx="([^"]+)"/.exec(nodes.profileTracePlot.innerHTML);
    assert.equal(Number(best?.[1]), marked === 2 ? Math.min(...dots) : Math.max(...dots));
    const legend = nodes.profileTraceLegend.innerHTML.replace(/\s+/g, " ");
    assert.match(legend, new RegExp(`profile-legend-best"> <span[^>]*></span> <strong>${name} ${sizes[marked]}`));
  }
});

test("NB2 profile keeps its pending CI wording until its interval is available", async () => {
  const nodes = await completedProfileLegend(undefined, "nb2_theta");

  assert.match(nodes.profileTraceLegend.innerHTML, /CI pending/);
  assert.doesNotMatch(nodes.profileTraceLegend.innerHTML, /CI not computed/);
});

test("state-only recovery publishes a stale summary payload when remote summary is null", async () => {
  const nodes = {
    summaryStatus: { textContent: "Old manual summary" },
    summaryNote: { textContent: "old note" },
    summaryFrame: { innerHTML: "<p>old manual summary html</p>" }
  };
  const store = createEditorStore(createInitialEditorState(snapshot(2)));
  let summaryRenders = 0;
  store.subscribe((state) => state.remote.summary, (summary) => {
    summaryRenders += 1;
    assert.ok(summary);
    renderSummary(summary, nodes);
  });
  const actions = createEditorActions({
    store,
    client: {
      postJSON: async () => { throw new Error("response lost"); },
      getState: async () => snapshot(3)
    }
  });

  const result = await actions.executeStateMutation({ name: "drag", path: "/drag", payload: {} });

  assert.equal(result.ok, false);
  assert.equal(store.getState().remote.snapshot?.model_revision, 3);
  assert.equal(store.getState().remote.summary?.available, false);
  assert.doesNotThrow(() => JSON.stringify(store.getState().remote.summary));
  assert.equal(summaryRenders, 1);
  assert.equal(nodes.summaryStatus.textContent, "Summary unavailable");
  assert.match(nodes.summaryFrame.innerHTML, /reconciled/i);
  assert.match(nodes.summaryFrame.innerHTML, /refresh/i);
  assert.doesNotMatch(nodes.summaryFrame.innerHTML, /old manual summary html/);
});

test("after Refit offsets the header gains the share of the edit the refit undid, and none without one", () => {
  const nodes = () => ({
    ...compactSummaryNodes(),
    summaryHeader: { hidden: false },
    summaryModelChips: { innerHTML: "" },
    summaryTiles: { innerHTML: "" },
    summaryView: () => ({ query: "", termNames: ["region", "bonus"] })
  });
  const payload = bonusSummary();
  payload.compact.model = { family: "Poisson", link: "Log", method: "MLE", deviance: 445.3, aic: 1125.7, bic: 1177.3, effective_df: 12.93 };
  const shown = nodes();
  renderSummary({ ...payload, refit_undo: { share: 0.3812, se: 0.0412, n_rows: 1200 } }, shown);
  const tiles = [...shown.summaryTiles.innerHTML.matchAll(/<span>([^<]+)<\/span><strong[^>]*>([^<]+)</g)].map((m) => [m[1], m[2]]);
  assert.deepEqual(tiles.at(-1), ["Undone by the refit", "38.1% ± 4.1%"]);
  assert.match(shown.summaryTiles.innerHTML, /data-popover-title="Undone by the refit" data-popover-body="How much of your edit the refit's other terms moved back: 0% leaves the edit alone, 100% undoes it\. Read on the rows the refit used\."/);
  for (const undo of [null, undefined, { share: null, se: null, n_rows: 10 }]) {
    const hidden = nodes();
    renderSummary({ ...payload, refit_undo: undo }, hidden);
    assert.doesNotMatch(hidden.summaryTiles.innerHTML, /Undone by the refit/);
  }
});

test("distribution profile retries transient status poll errors before completing", async () => {
  const nodes = profileTraceNodes();
  const result = { available: false, label: "Profiled model", error: "No compact summary" };
  /** @type {number[]} */
  const pauses = [];
  let statusCalls = 0;
  let uncertainCalls = 0;
  /** @param {string} path */
  const request = async (path) => {
    if (path.endsWith("/start")) return { status: "running", job_id: "job-retry", trace: [] };
    statusCalls += 1;
    if (statusCalls === 1) throw new TypeError("Failed to fetch");
    if (statusCalls === 2) {
      const error = /** @type {Error & {status?: number}} */ (new Error("Service Unavailable"));
      error.status = 503;
      throw error;
    }
    return { status: "complete", parameter: "nb2_theta", trace: [], result };
  };

  const payload = await runDistributionProfile(
    nodes,
    "nb2_theta",
    async () => {},
    {
      request,
      pause: async (/** @type {number} */ ms) => { pauses.push(ms); },
      pollRetries: 3,
      onUncertain: async () => { uncertainCalls += 1; }
    }
  );

  assert.strictEqual(payload, result);
  assert.equal(statusCalls, 3);
  assert.deepEqual(pauses, [250, 1000, 1000]);
  assert.equal(uncertainCalls, 0);
});

test("distribution profile reconciles uncertain outcomes when status retries are exhausted", async () => {
  const nodes = profileTraceNodes();
  let statusCalls = 0;
  /** @type {string[]} */
  const reconciled = [];
  /** @param {string} path */
  const request = async (path) => {
    if (path.endsWith("/start")) return { status: "running", job_id: "job-lost", trace: [] };
    statusCalls += 1;
    throw new TypeError("Network down");
  };

  const payload = await runDistributionProfile(
    nodes,
    "nb2_theta",
    async () => {},
    {
      request,
      pause: async () => {},
      pollRetries: 2,
      onUncertain: async (/** @type {Error} */ error) => { reconciled.push(error.message); }
    }
  );

  assert.equal(payload, null);
  assert.equal(statusCalls, 3);
  assert.deepEqual(reconciled, ["Network down"]);
  assert.equal(nodes.profileTraceStatus.textContent, "error");
});

test("distribution profile skips uncertain reconciliation on clean refusals and job errors", async () => {
  for (const kind of ["refusal", "job_error"]) {
    const nodes = profileTraceNodes();
    let uncertainCalls = 0;
    /** @param {string} path */
    const request = async (path) => {
      if (kind === "refusal") {
        const error = /** @type {Error & {status?: number}} */ (new Error("Pending manual edits."));
        error.status = 400;
        throw error;
      }
      if (path.endsWith("/start")) return { status: "running", job_id: "job-err", trace: [] };
      return { status: "error", parameter: "nb2_theta", error: "Profile search failed.", trace: [] };
    };

    const payload = await runDistributionProfile(
      nodes,
      "nb2_theta",
      async () => {},
      {
        request,
        pause: async () => {},
        onUncertain: async () => { uncertainCalls += 1; }
      }
    );

    assert.equal(payload, null);
    assert.equal(uncertainCalls, 0);
    assert.equal(nodes.profileTraceStatus.textContent, "error");
  }
});
