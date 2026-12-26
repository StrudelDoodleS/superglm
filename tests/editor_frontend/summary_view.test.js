// @ts-nocheck
import assert from "node:assert/strict";
import test from "node:test";

const summaryViewModulePath = "../../src/superglm/editor/app/views/summary_view.js";
const {
  bindSummarySearch,
  highlightMatches,
  highlightRowName,
  summaryCountText,
  summaryRowTerm,
  summaryViewModel,
  waitingCounts,
  isSpliceSummary,
  spliceSummaryMarkup
} = await import(summaryViewModulePath);
const { shownText, spliceBannedWords, spliceSnapshot, spliceSummary } = await import("./splice_payloads.js");
const { selectThresholdShare } = await import("../../src/superglm/editor/app/state/selectors.js");
const { beginEvidence, commitRemote, completeEvidence, createInitialEditorState, failEvidence } =
  await import("../../src/superglm/editor/app/state/store.js");

// A splice's Summary tab for a payload that names the model in force.
const spliceTab = (payload) => spliceSummaryMarkup(payload, { share: payload.in_force_share ?? null, status: "current" });

// Compact rows as Python sends them, in model order.
const ROWS = [
  { name: "Intercept", group: "" },
  { name: "VehAge", group: "VehAge", kind: "spline" },
  { name: "VehBrand[B1]", group: "VehBrand" },
  { name: "VehBrand[B10]", group: "VehBrand" },
  { name: "VehBrand[B2]", group: "VehBrand" },
  // Integer-typed levels arrive as their text, in the model's order 1, 2, 10.
  { name: "bonus[1]", group: "bonus" },
  { name: "bonus[2]", group: "bonus" },
  { name: "bonus[10]", group: "bonus" },
  // A polynomial prints under a decorated group.
  { name: "x_poly[P1]", group: "x_poly P(2)" },
  { name: "x_poly[P2]", group: "x_poly P(2)" }
];
const TERMS = ["VehAge", "VehBrand", "bonus", "x_poly"];

function search(query) {
  return summaryViewModel(ROWS, { query, termNames: TERMS });
}

/** The row names a search shows, in the order shown. */
function shown(query) {
  return search(query).sections.flatMap((section) => section.rows
    .filter((entry) => !entry.hidden)
    .map((entry) => ROWS[entry.index].name));
}

test("each row belongs to its editor term, a decorated polynomial group included", () => {
  assert.equal(summaryRowTerm(ROWS[8], TERMS), "x_poly");
  assert.equal(summaryRowTerm(ROWS[3], TERMS), "VehBrand");
  assert.equal(summaryRowTerm(ROWS[0], TERMS), "Intercept");
  assert.equal(summaryRowTerm({ name: "x:z", group: "x:z" }, TERMS), "x:z");
  const sections = search("").sections;
  assert.deepEqual(sections.map((section) => [section.term, section.label]), [
    ["Intercept", "Intercept"],
    ["VehAge", "VehAge"],
    ["VehBrand", "VehBrand"],
    ["bonus", "bonus"],
    ["x_poly", "x_poly P(2)"]
  ]);
});

test("an empty search shows every row", () => {
  assert.deepEqual(shown(""), ROWS.map((row) => row.name));
  assert.equal(summaryCountText(search(""), ""), "");
});

test("a term-name match keeps all its rows and the intercept leaves while searching", () => {
  assert.deepEqual(shown("veh"), ["VehAge", "VehBrand[B1]", "VehBrand[B10]", "VehBrand[B2]"]);
  assert.equal(summaryCountText(search("veh"), "veh"), "2 terms · 4 rows");
  // Model order is kept, not string order (1, 10, 2).
  assert.deepEqual(shown("BONUS"), ["bonus[1]", "bonus[2]", "bonus[10]"]);
});

test("numeric-looking levels match as text: 1 finds 1 and 10, 10 finds only 10", () => {
  assert.deepEqual(shown("1"), ["VehBrand[B1]", "VehBrand[B10]", "bonus[1]", "bonus[10]", "x_poly[P1]"]);
  assert.equal(summaryCountText(search("1"), "1"), "3 terms · 5 rows");
  assert.deepEqual(shown("10"), ["VehBrand[B10]", "bonus[10]"]);
  // The decorated group's "(2)" is not a level: only the level P2 matches 2.
  assert.deepEqual(shown("2"), ["VehBrand[B2]", "bonus[2]", "x_poly[P2]"]);
  assert.equal(summaryCountText(search(" 10 "), " 10 "), "2 terms · 2 rows");
});

test("a search with no match says so, and its text is taken literally", () => {
  assert.equal(summaryCountText(search("zzz"), "zzz"), "No terms match.");
  assert.deepEqual(shown("("), []);
  assert.deepEqual(shown("."), []);
  assert.equal(search("zzz").sections.every((section) => section.hidden), true);
});

test("matches are marked in the term and the level, and the rest is escaped", () => {
  assert.equal(highlightMatches("<B1>b1", "b1"), "&lt;<mark>B1</mark>&gt;<mark>b1</mark>");
  assert.equal(highlightRowName("bonus[10]", "bonus", "1"), "bonus[<mark>1</mark>0]");
  assert.equal(highlightRowName("VehBrand[B1]", "VehBrand", "veh"), "<mark>Veh</mark>Brand[B1]");
  assert.equal(highlightRowName("VehBrand[B1]", "VehBrand", ""), "VehBrand[B1]");
});

test("the search box reports each input and Escape clears it without closing the inspector", () => {
  const listeners = new Map();
  const search = {
    value: "",
    addEventListener(name, listener) { listeners.set(name, listener); },
    removeEventListener(name) { listeners.delete(name); }
  };
  const queries = [];
  const binding = bindSummarySearch(search, (query) => queries.push(query));
  const key = (name) => {
    const event = {
      key: name,
      prevented: false,
      stopped: false,
      preventDefault() { this.prevented = true; },
      stopPropagation() { this.stopped = true; }
    };
    listeners.get("keydown")(event);
    return event;
  };

  search.value = "veh";
  listeners.get("input")();
  const escape = key("Escape");
  assert.deepEqual(queries, ["veh", ""]);
  assert.equal(search.value, "");
  assert.equal(escape.prevented && escape.stopped, true);

  // An empty box lets Escape through, so a narrow inspector still closes.
  const passed = key("Escape");
  assert.equal(passed.prevented || passed.stopped, false);
  assert.deepEqual(queries, ["veh", ""]);

  binding.destroy();
  assert.equal(listeners.size, 0);
});

// A small book: a spline with its whole-term test, two categoricals.
const BOOK_ROWS = [
  { name: "Intercept", group: "", kind: "coef", edf: 1, p_value: 1e-6, sig_class: "sig-strong", sig_code: "***" },
  { name: "DrivAge", group: "DrivAge", kind: "spline", edf: 11.2, p_value: 2e-5, sig_class: "sig-strong", sig_code: "***" },
  { name: "VehBrand[B1]", group: "VehBrand", kind: "reference", edf: null, p_value: null, sig_class: "sig-reference" },
  { name: "VehBrand[B2]", group: "VehBrand", kind: "coef", edf: 10, p_value: 0.03, sig_class: "sig-standard", sig_code: "*" },
  { name: "VehBrand[B10]", group: "VehBrand", kind: "coef", edf: null, p_value: 0.004, sig_class: "sig-medium", sig_code: "**" },
  { name: "Area[A]", group: "Area", kind: "reference", edf: null, p_value: null, sig_class: "sig-reference" },
  { name: "Area[B]", group: "Area", kind: "coef", edf: 1, p_value: 0.5, sig_class: "sig-none", sig_code: "" }
];
const BOOK = {
  query: "",
  termNames: ["DrivAge", "VehBrand", "Area"],
  currentTerm: "VehBrand",
  kinds: { DrivAge: "spline", VehBrand: "categorical" }
};

function book(patch = {}) {
  return summaryViewModel(BOOK_ROWS, { ...BOOK, ...patch });
}

function lines(model) {
  return model.sections.filter((section) => section.header && !section.hidden).map((section) => section.term);
}

function openLines(model) {
  return model.sections
    .filter((section) => section.header && !section.hidden && section.open)
    .map((section) => section.term);
}

function bookRows(model) {
  return model.sections.flatMap((section) => section.rows
    .filter((entry) => !entry.hidden)
    .map((entry) => BOOK_ROWS[entry.index].name));
}

test("the chart's term is open, the others fold to a line that still says how they fit", () => {
  const model = book();

  assert.deepEqual(lines(model), ["DrivAge", "VehBrand", "Area"]);
  assert.deepEqual(openLines(model), ["VehBrand"]);
  assert.deepEqual(bookRows(model), ["Intercept", "VehBrand[B1]", "VehBrand[B2]", "VehBrand[B10]"]);
  const [, drivAge, vehBrand, area] = model.sections;
  assert.deepEqual(
    [drivAge.kind, drivAge.edf, drivAge.chip, drivAge.current],
    ["spline", 11.2, { p: 2e-5, sigClass: "sig-strong", sigCode: "***" }, false]
  );
  // A categorical has no whole-term test, so its line has no p chip: the
  // smallest of its level p-values would overstate the term's significance.
  assert.deepEqual([vehBrand.edf, vehBrand.chip, vehBrand.current], [10, null, true]);
  // A term the editor does not show still gets its line.
  assert.deepEqual([area.kind, area.edf, area.chip], ["", 1, null]);
});

test("a section opened or closed by hand stays so; without a chart term every section is open", () => {
  const toggled = new Map([["Area", true], ["VehBrand", false]]);
  assert.deepEqual(openLines(book({ toggled })), ["Area"]);
  assert.deepEqual(openLines(book({ currentTerm: "DrivAge" })), ["DrivAge"]);
  assert.deepEqual(openLines(book({ currentTerm: "" })), ["DrivAge", "VehBrand", "Area"]);
});

test("a search opens every section it finds", () => {
  const model = book({ query: "b1" });
  assert.deepEqual(lines(model), ["VehBrand"]);
  assert.deepEqual(bookRows(model), ["VehBrand[B1]", "VehBrand[B10]"]);

  const every = book({ query: "a" });
  assert.deepEqual(openLines(every), ["DrivAge", "VehBrand", "Area"]);
  assert.equal(summaryCountText(every, "a"), "3 terms · 6 rows");
});

test("Edited and Waiting keep the terms with hand edits or changes waiting for refit", () => {
  const edited = book({ filter: "edited", edited: ["DrivAge"] });
  assert.deepEqual(lines(edited), ["DrivAge"]);
  assert.deepEqual(bookRows(edited), []);

  const waiting = book({ filter: "waiting", waiting: { Area: 2 } });
  assert.deepEqual(lines(waiting), ["Area"]);
  assert.equal(waiting.sections[3].waiting, 2);

  // The filter and the search combine.
  const neither = book({ filter: "waiting", waiting: { Area: 2 }, query: "veh" });
  assert.deepEqual(lines(neither), []);
  assert.equal(summaryCountText(neither, "veh"), "No terms match.");
  // An empty result says so in the table too; the plain view never does.
  assert.equal(neither.empty, true);
  assert.equal(book({ filter: "edited" }).empty, true);
  assert.equal(book().empty, false);
});

test("waiting changes are counted per term", () => {
  assert.deepEqual(
    waitingCounts([{ term: "Area" }, { term: "VehBrand" }, { term: "Area" }]),
    { Area: 2, VehBrand: 1 }
  );
  assert.deepEqual(waitingCounts([]), {});
});

// The facts of a splice summary as [term, value] pairs, and the piece table's rows.
const facts = (html) => [...html.matchAll(/<dt>([^<]*)<\/dt><dd>(.*?)<\/dd>/g)]
  .map(([, label, value]) => [label, shownText(value)]);
const pieceRows = (html) => [...html.matchAll(/<tr data-piece="[^"]*">(.*?)<\/tr>/g)]
  .map(([, cells]) => [...cells.matchAll(/<td[^>]*>([^<]*)<\/td>/g)].map((cell) => cell[1]));

test("a splice's Summary tab gives its header, threshold, rows, shares, pieces and tail shape", () => {
  const html = spliceTab(spliceSummary("split", { unit: "EUR" }));
  assert.match(html, /<div class="splice-summary-header">Splice · Gamma up to 10,000 · generalised Pareto above · split<\/div>/);
  assert.deepEqual(facts(html), [
    ["Threshold", "10000 EUR"],
    ["Rows", "24,000"],
    ["Above the threshold", "4.04%"],
    ["Fitted", "4.04%"],
    ["Tail shape", "0.22"],
    ["95%", "0.15 to 0.31"],
  ]);
  assert.deepEqual([...html.matchAll(/<th[^>]*>([^<]*)<\/th>/g)].map((cell) => cell[1]), ["Part", "Rows", "Converged", "Terms"]);
  assert.deepEqual(pieceRows(html), [
    ["Values up to 10,000", "23,030", "yes", "Mean: age, group · CV: group"],
    ["Chance of passing 10,000", "24,000", "yes", "age, group, region"],
    ["Values above 10,000", "970", "no", "Scale: age, group · Shape: one value"],
  ]);
});

test("a splice's tab says where the tail shape is at a limit, with a band only where the payload gives one", () => {
  const limit = "At its lower limit 0, so no band is given.";
  const tail = (overrides) => facts(spliceTab(spliceSummary("split", {
    tail_shape: { value: 5e-10, lower: null, upper: null, level: 0.95, varies: [], limit, ...overrides },
  }))).slice(4);
  assert.deepEqual(tail({}), [["Tail shape", `0.00 ${limit}`]]);
  assert.deepEqual(tail({ value: 0.22, lower: 0.17, upper: 0.28, varies: ["group"] }), [
    ["Tail shape", `0.22 varies with group ${limit}`],
    ["95%", "0.17 to 0.28"],
  ]);
  // A band missing for any other reason still reads as dashes.
  assert.deepEqual(tail({ value: 0.22, limit: null }), [["Tail shape", "0.22"], ["95%", "— to —"]]);
});

test("a layer splice's tab takes its share from the body and gives the share in force after an edit", () => {
  const html = spliceTab(spliceSummary("layer", { in_force_share: 0.0231 }));
  assert.deepEqual(facts(html).slice(2, 4), [
    ["Above the threshold", "4.04%"],
    ["From values up to it", "1.70% → 2.31% now 2.31%, as edited"],
  ]);
  assert.deepEqual(pieceRows(html).map(([piece]) => piece), ["Values up to 10,000", "Values above 10,000"]);
  // Unedited, or edited inside the shown rounding: no arrow.
  assert.doesNotMatch(spliceTab(spliceSummary("layer", { in_force_share: 0.01701 })), /threshold-arrow/);
});

// The card's rule on the Summary tab: after an edit whose refresh fails, the tab keeps the
// earlier answer under its status, but never tells a screen reader that share is the one now.
test("a splice's Summary tab gives an earlier model's share as the one in force only by the card's rule", () => {
  const RETRY = { path: "/summary", payload: {} };
  const edited = spliceSnapshot("layer", { model_revision: 4, in_force: "edited" });
  const summary = spliceSummary("layer", { in_force_share: 0.0231, model_revision: 4, in_force: "edited" });
  const ask = (state, revision, sequence, inForce) => beginEvidence(state, "summary", revision, sequence, RETRY, inForce);
  const tab = (state) => spliceSummaryMarkup(state.request.evidence.summary.payload, selectThresholdShare(state));
  const share = (state) => facts(tab(state))[3];

  const answered = completeEvidence(ask(createInitialEditorState(edited), 4, 1, "edited"), "summary", 4, 1, summary, "edited");
  assert.deepEqual(share(answered), ["From values up to it", "1.70% → 2.31% now 2.31%, as edited"]);

  const twice = { ...edited, model_revision: 5, in_force: "edited twice" };
  const asking = ask(commitRemote(answered, twice), 5, 2, "edited twice");
  assert.deepEqual(share(asking), ["From values up to it", "1.70% → 2.31% 2.31% for an earlier edit, updating"]);
  assert.match(tab(asking), /class="threshold-arrow" data-updating="true"/);

  const failed = failEvidence(asking, "summary", 5, 2, "HTTP 503");
  assert.equal(failed.request.evidence.summary.payload, summary);
  assert.deepEqual(share(failed), ["From values up to it", "1.70% → — as edited: not read"]);
  assert.doesNotMatch(tab(failed), /now /);
});

test("a splice summary is told from a coefficient summary, and an unavailable one says why", () => {
  assert.equal(isSpliceSummary(spliceSummary("split")), true);
  for (const payload of [{ available: true, compact: {} }, null, undefined, "splice", { kind: "other" }]) {
    assert.equal(isSpliceSummary(payload), false, JSON.stringify(payload));
  }
  assert.equal(
    spliceTab({ kind: "splice", available: false, error: "The splice <b>changed</b>." }),
    '<div class="summary-empty">The splice &lt;b&gt;changed&lt;/b&gt;.</div>',
  );
});

test("every string a splice's Summary tab shows is neutral, whatever the pieces' terms", () => {
  for (const method of ["split", "layer"]) {
    const shown = shownText(spliceTab(spliceSummary(method, { in_force_share: 0.05, unit: "EUR" })));
    assert.deepEqual(spliceBannedWords(shown), [], method);
  }
  // The tab escapes what it is given, so a sentence from Python is shown as text.
  const html = spliceTab(spliceSummary("split", { header: "Splice <i>x</i>" }));
  assert.match(html, /Splice &lt;i&gt;x&lt;\/i&gt;/);
});
