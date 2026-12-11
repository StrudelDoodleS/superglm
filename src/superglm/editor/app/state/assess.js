// @ts-check

import { CHECK_REPORTS, graphKey, isAddedGraphKey, isReportName, parseGraphKey } from "../api/contracts.js";
import { GRAPH_CATALOGUE, GRAPH_GROUPS, graphKind, graphLabel, shownGraphs } from "./graph_choice.js";

/** @typedef {import('../api/contracts.js').AppView} AppView */
/** @typedef {import('../api/contracts.js').CheckReport} CheckReport */
/** @typedef {import('../api/contracts.js').ReportName} ReportName */
/** @typedef {import('../api/contracts.js').ReportView} ReportView */
/** @typedef {import('../api/contracts.js').GraphKey} GraphKey */
/** @typedef {import('../api/contracts.js').GraphKind} GraphKind */
/** @typedef {import('./graph_choice.js').GraphChoice} GraphChoice */
/**
 * One report or graph in the Assess list: its view, its name (which also heads
 * its large view), the sentence its popover gives, and its icon's path in the
 * 24-unit toolbar box. A graph's entry adds its kind and the inputs it reads.
 * @typedef {{id: ReportName|GraphKey, label: string, hint: string, icon: string,
 *   kind?: GraphKind, inputs?: readonly string[]}} AssessEntry
 */
/** @typedef {{id: "assess", label: string, hint: string, icon: string}} OverviewEntry */
/** @typedef {{key: string, name: string, entries: readonly AssessEntry[]}} AssessGroup */

/** What a check says when its request got no answer. */
export const CHECK_UNANSWERED =
  "This check could not be loaded: the editor's server did not answer. Retry to load it again.";

/**
 * The reports the overview's cards read: the Final fit card reads the cv report's `final_fit`.
 * @type {readonly ReportView[]}
 */
export const OVERVIEW_REPORTS = Object.freeze(/** @type {ReportView[]} */ (["validation", "cv", "diagnose"]));

/**
 * What the overview asks of Python, in turn: its reports, then each default graph it shows,
 * cheapest first, then each added graph it shows, in list order.
 * @param {readonly GraphKey[]} shown the graphs shown (state/graph_choice.js `shownGraphs`)
 * @returns {Array<ReportName|GraphKey>}
 */
export function overviewReports(shown) {
  return [...OVERVIEW_REPORTS, ...CHECK_REPORTS.filter((name) => shown.includes(name)), ...shown.filter(isAddedGraphKey)];
}

/** @type {Readonly<OverviewEntry>} */
export const OVERVIEW_ENTRY = Object.freeze({
  id: /** @type {"assess"} */ ("assess"),
  label: "Overview",
  hint: "One card per report, each with its headline number.",
  icon: "M4 4h7v7H4zM13 4h7v7h-7zM4 13h7v7H4zM13 13h7v7h-7z",
});

/**
 * A graph's entry, from its key's kind and inputs.
 * @param {{kind: GraphKind, inputs?: readonly string[]}} graph @returns {Readonly<AssessEntry>}
 */
function graphEntryOf({ kind, inputs = [] }) {
  const { hint, icon } = graphKind(kind);
  const id = graphKey(kind, inputs);
  return Object.freeze({ id, label: graphLabel(kind, inputs), hint, icon, kind, inputs: Object.freeze([...inputs]) });
}

/**
 * The Assess list below its Overview: one group per heading, its entries in
 * list order. Selecting a view is one tagged value, `activeView`, written by
 * main.js's `showView` alone; every view reaches every other, so this table of
 * entries is what there is to walk.
 * @type {readonly Readonly<AssessGroup>[]}
 */
export const ASSESS_GROUPS = Object.freeze([
  Object.freeze({
    key: "reports",
    name: "Reports",
    entries: Object.freeze([
      Object.freeze({
        id: /** @type {ReportName} */ ("validation"),
        label: "Validation",
        hint: "The model as edited, scored on each split, beside the model as fitted.",
        icon: "M12 3a9 9 0 1 0 0.01 0M8 12.5l2.7 2.7L16.5 9",
      }),
      Object.freeze({
        id: /** @type {ReportName} */ ("cv"),
        label: "Cross-validation",
        hint: "The same scores across the folds of a cross_validate() result. Run CV and Final fit start here.",
        icon: "M4 6h16M4 12h16M4 18h16M9 4v4M15 10v4M7 16v4",
      }),
      Object.freeze({
        id: /** @type {ReportName} */ ("final"),
        label: "Final fit",
        hint: "The model refitted on train and validation rows, with your hand edits put back.",
        icon: "M5 21V4M5 4h11l-2 4 2 4H5",
      }),
      Object.freeze({
        id: /** @type {ReportName} */ ("diagnose"),
        label: "Smoothing search",
        hint: "Whether each fit's smoothing search converged, and what to try if not. Opening it refits nothing.",
        icon: "M3 15c3-6 6-6 9-2s6 4 9-2M3 20h18",
      }),
    ]),
  }),
  ...GRAPH_GROUPS.map((group) => Object.freeze({
    key: group.key,
    name: group.name,
    entries: Object.freeze(GRAPH_CATALOGUE.filter((entry) => entry.byDefault && entry.group === group.key).map(graphEntryOf)),
  })),
]);

/**
 * The top-bar tab a view sits under: the overview, every report and every check are Assess.
 * @param {AppView} view
 * @returns {'editor'|'assess'|'risk'}
 */
export function tabOf(view) {
  if (view === "assess" || isReportName(view) || isAddedGraphKey(view)) return "assess";
  return view === "risk" ? "risk" : "editor";
}

/**
 * The list entry of `view`, or null for a view outside Assess; an added graph's entry is made
 * from its key.
 * @param {string} view
 * @returns {Readonly<AssessEntry>|Readonly<OverviewEntry>|null}
 */
export function assessEntry(view) {
  if (view === OVERVIEW_ENTRY.id) return OVERVIEW_ENTRY;
  for (const group of ASSESS_GROUPS) {
    const entry = group.entries.find((candidate) => candidate.id === view);
    if (entry) return entry;
  }
  const graph = isAddedGraphKey(view) ? parseGraphKey(view) : null;
  return graph ? graphEntryOf(graph) : null;
}

/**
 * The Assess list's groups with the entries shown: the reports, then each group of graphs with
 * the graphs `shownGraphs` shows of it, in list order; a group with none shown has no entries.
 * @param {GraphChoice} choice @param {readonly GraphKind[]} offered @param {readonly string[]} inputs
 * @returns {Readonly<AssessGroup>[]}
 */
export function assessGroups(choice, offered, inputs) {
  const shown = shownGraphs(choice, offered, inputs);
  return ASSESS_GROUPS.map((group) => {
    if (group.key === "reports") return group;
    const entries = shown.flatMap((key) => {
      const graph = /** @type {{kind: GraphKind, inputs: string[]}} */ (parseGraphKey(key));
      return graphKind(graph.kind).group === group.key ? [graphEntryOf(graph)] : [];
    });
    return Object.freeze({ key: group.key, name: group.name, entries: Object.freeze(entries) });
  });
}

/**
 * The graph a check's Help link opens its reading guide on: the one on screen where it is of
 * `kind`, or else the first of `kind` shown, a default the choice hides or the model does not
 * offer being none; null where no graph of `kind` is shown.
 * @param {string} view @param {readonly GraphKey[]} shown @param {GraphKind} kind
 * @returns {GraphKey|null}
 */
export function guideView(view, shown, kind) {
  /** @param {string} key */
  const ofKind = (key) => parseGraphKey(key)?.kind === kind;
  if (ofKind(view)) return /** @type {GraphKey} */ (view);
  return shown.find(ofKind) ?? null;
}

/**
 * The view to open for a requested one: an unknown view is the Editor, and a
 * window that holds Assess alone opens its overview for the Editor or Explain.
 * @param {string} view
 * @param {{assessWindow: boolean}} options
 * @returns {AppView}
 */
export function openableView(view, { assessWindow }) {
  /** @type {AppView} */
  const known = view === "risk" || assessEntry(view) !== null
    ? /** @type {AppView} */ (view)
    : "editor";
  return assessWindow && tabOf(known) !== "assess" ? "assess" : known;
}
