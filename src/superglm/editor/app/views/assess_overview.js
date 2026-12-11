// @ts-check

import { isAddedGraphKey, isCheckReport, isOnOpenKey, isReportName, isReportView } from "../api/contracts.js";
import { escapeHTML } from "../format.js";
import { countText, deltaText, metricColumns, metricText, pairedText } from "../reports.js";
import { ASSESS_GROUPS } from "../state/assess.js";
import { checkFace, checkPayload, checkThumbnail } from "./assess_check.js";
import { cvSourceLine, meanSpreadText } from "./cv_tab.js";
import { verdictParts } from "./diagnose_tab.js";

/** @typedef {import('../api/contracts.js').ReportName} ReportName */
/** @typedef {import('../api/contracts.js').ReportView} ReportView */
/** @typedef {import('../api/contracts.js').CheckReport} CheckReport */
/** @typedef {import('../api/contracts.js').GraphKey} GraphKey */
/** @typedef {import('../api/contracts.js').GraphKind} GraphKind */
/** @typedef {import('../state/assess.js').AssessGroup} AssessGroup */
/** @typedef {import('../api/contracts.js').EvidenceStatus} EvidenceStatus */
/** @typedef {import('../api/contracts.js').EvidenceState} EvidenceState */
/**
 * One overview card: its report, the report's name, the headline number, the
 * line under it, and the state of the evidence the number comes from. A number
 * from an earlier report carries a `marker` saying so, in words: shown where the
 * update failed, and read only by a screen reader while it is asked again. A check's
 * card adds its thumbnail's markup (empty for a report), whether it is flagged, and its kind; a
 * report's kind is null. `removable` gives a graph's card its remove button, where this window
 * may change the choice.
 * @typedef {{id: ReportName|GraphKey, title: string, value: string, note: string, freshness: EvidenceStatus,
 *   marker: string, markerShown: boolean, thumbnail: string, flagged: boolean, kind: GraphKind|null,
 *   removable: boolean}} CardModel
 */
/** @typedef {{name: string, cards: CardModel[]}} CardGroup */
/** @typedef {import('../api/contracts.js').CVReportPayload} CVReportPayload */
/** @typedef {import('./diagnose_tab.js').DiagnosePayload} DiagnosePayload */
/** @typedef {import('../state/assess.js').AssessEntry} AssessEntry */
/**
 * What the overview draws: the checks the model offers, or the groups with the graphs shown
 * (state/assess.js `assessGroups`), which then decide; whether to draw the fit beside an edit,
 * whether to colour what left a band (off unless given), whether a graph's card can be
 * removed (unless given false), and the session's tools that are off with their sentences
 * (`EditorSnapshot.unavailable`): on a splice (`splice` true), a card whose report the session
 * does not offer says so; any other session's cards read their reports, refusals included.
 * @typedef {{offered: readonly CheckReport[], groups?: readonly Readonly<AssessGroup>[], compare: boolean,
 *   highlight?: boolean, removable?: boolean, off?: Readonly<Record<string, string>>,
 *   splice?: boolean}} OverviewOptions
 */
/**
 * The "+" card's state: whether it is drawn, and whether the choice it opens is open.
 * @typedef {{shown: boolean, open: boolean}} PlusCard
 */
/**
 * The parts of a validation report a card reads.
 * @typedef {{name?: string, n_obs?: number, available?: boolean, error?: string,
 *   metrics?: {edited?: Record<string, number|null>, delta?: Record<string, number|null>,
 *     paired?: Record<string, PairedChange>}}} SplitScores
 */
/**
 * A change's paired standard error on a held-out split, in the table's own scale: the change, its
 * SE, t, the rows, and per unit of weight where the table's figure is a total.
 * @typedef {{difference: number, se: number, t: number|null, n: number,
 *   per_weight: {mean_diff: number, se: number}|null}} PairedChange
 */
/**
 * @typedef {{available: boolean, note?: string, metric_labels?: Record<string, string>,
 *   compares_edit?: boolean, splits?: SplitScores[]}} ValidationPayload
 */
/** A card's headline number, the line under it and its flag. @typedef {{value: string, note: string, flagged?: boolean}} CardFace */

const MISSING = "—";
const EARLIER = "Earlier result";
/** @type {OverviewOptions} */
const NO_CHECKS = Object.freeze({ offered: Object.freeze([]), compare: false });
/** @type {Readonly<EvidenceState>} */
const NOT_ASKED = Object.freeze({ status: "idle", revision: null, inForce: null, sequence: 0, payload: null, error: null, retry: null });
/** @type {Readonly<PlusCard>} */
const NO_PLUS = Object.freeze({ shown: false, open: false });
/** The "+" card's id in the drawn cards, which no report or graph takes. */
const PLUS = "+";
const REMOVE_ICON = "M6 6l12 12M18 6 6 18";
const PLUS_ICON = "M12 5v14M5 12h14";
/** The thumbnail each check card's plot was last drawn from, so a redraw writes only one that moved. */
/** @type {WeakMap<Element, string>} */
const DRAWN_PLOTS = new WeakMap();

/**
 * The report's first score on the validation split, else on the first split it scored.
 * A validation split the model could not score shows the report's reason instead.
 * @param {ValidationPayload} payload
 * @returns {CardFace}
 */
export function validationCard(payload) {
  const note = payload.note ?? "";
  const labels = payload.metric_labels ?? {};
  const splits = payload.splits ?? [];
  const metric = metricColumns(labels, splits)[0];
  const split = splits.find((candidate) => candidate.name === "validation")
    ?? splits.find((candidate) => candidate.available !== false && candidate.metrics);
  // A refused split says why before anything asks which score to show: with no other split
  // scored, the report may name no score column at all.
  if (payload.available && split?.available === false) return { value: MISSING, note: split.error || note };
  if (!payload.available || !split || metric === undefined) return { value: MISSING, note };
  const value = `${labels[metric] ?? metric} ${metricText(metric, split.metrics?.edited?.[metric])}`;
  if (split.name !== "validation") return { value, note };
  const se = payload.compares_edit ? pairedText(split.metrics?.paired?.[metric]) : null;
  const delta = payload.compares_edit ? ` · Δ ${deltaText(metric, split.metrics?.delta?.[metric])}${se === null ? "" : ` ± ${se}`}` : "";
  return { value, note: `Validation, ${countText(split.n_obs)} rows${delta}` };
}

/**
 * The newest cross-validation result's first score, its mean and spread across the folds.
 * @param {CVReportPayload} payload
 * @returns {CardFace}
 */
export function cvCard(payload) {
  const run = payload.results.at(-1);
  const metric = payload.metrics[0];
  if (!run || !metric) return { value: MISSING, note: cvSourceLine(payload) };
  return {
    value: `${metric.label} ${meanSpreadText(run.mean[metric.name], run.std[metric.name])}`,
    note: `${run.stale ? `${run.label}, earlier model` : run.label} · ${run.folds.length} folds`,
  };
}

/**
 * The rows a final fit refitted on, or that none has run: never a verdict on the refit.
 * The note is the report's own `final_fit.note`, which names the rows a book without
 * validation data refits on; a refusal's reason, and a final fit the model has moved
 * past, say that instead.
 * @param {CVReportPayload} cvPayload
 * @returns {CardFace}
 */
export function finalCard(cvPayload) {
  const final = cvPayload.final_fit;
  if (final.done) {
    return {
      value: `${countText(final.n_rows)} rows`,
      note: final.stale
        ? "The model changed after the final fit."
        : final.note || "Refitted on train and validation rows.",
    };
  }
  return { value: "Not run", note: final.reason ?? (final.note || "Run Final fit on all rows from Cross-validation.") };
}

/**
 * How many fits' smoothing searches converged; a lone fit, or fits with no search, say
 * their own status.
 * @param {DiagnosePayload} payload
 * @returns {CardFace}
 */
export function smoothingCard(payload) {
  const { fits } = payload;
  const n = fits.length;
  const failed = fits.filter((fit) => fit.status === "not_converged").length;
  const converged = fits.filter((fit) => fit.status === "converged" || fit.status === "loose").length;
  let value = MISSING;
  if (n === 1 || (n > 0 && failed + converged === 0)) value = verdictParts(fits[0].verdict).status;
  else if (failed > 0) value = `${failed} of ${n} fits did not converge`;
  else if (n > 0) value = `${converged} of ${n} fits converged`;
  return { value, note: payload.note };
}

/**
 * The face of card `id` from the payload of the report it reads.
 * @param {ReportView} id @param {unknown} payload
 * @returns {CardFace}
 */
function cardFace(id, payload) {
  switch (id) {
    case "validation":
      return validationCard(/** @type {ValidationPayload} */ (payload));
    case "cv":
      return cvCard(/** @type {CVReportPayload} */ (payload));
    case "final":
      return finalCard(/** @type {CVReportPayload} */ (payload));
    case "diagnose":
      return smoothingCard(/** @type {DiagnosePayload} */ (payload));
  }
}

/** The session tool behind each report card that a session may not offer. */
const CARD_TOOLS = Object.freeze({ cv: "cv", final: "final_fit" });

/**
 * The sentence that says the session does not offer card `id`'s report, or null where it does.
 * @param {ReportName|GraphKey} id @param {Readonly<Record<string, string>>} off
 * @returns {string|null}
 */
export function cardOff(id, off) {
  const tool = /** @type {Record<string, string|undefined>} */ (CARD_TOOLS)[id];
  return tool === undefined ? null : off[tool] ?? null;
}

/**
 * An entry's card. Final fit reads the cv report, whose `final_fit` says whether one ran; a
 * graph reads its own payload and draws its thumbnail. An added graph not yet asked has no
 * evidence in `evidence`. A report the session does not offer gives its sentence, asked of no one.
 * @param {Readonly<AssessEntry>} entry @param {Readonly<Partial<Record<string, EvidenceState>>>} evidence
 * @param {import('../chart/check_plots.js').SceneOptions} options @param {boolean} removable
 * @param {Readonly<Record<string, string>>} off
 * @returns {CardModel}
 */
function overviewCard(entry, evidence, options, removable, off) {
  const { id } = entry;
  const kind = entry.kind ?? null;
  const offered = cardOff(id, off);
  if (offered !== null) {
    return {
      id, title: entry.label, freshness: "current", marker: "", markerShown: false, thumbnail: "", flagged: false,
      kind, removable: false, value: MISSING, note: offered,
    };
  }
  const held = evidence[id === "final" ? "cv" : id] ?? NOT_ASKED;
  const { status, payload, error } = held;
  const card = {
    id, title: entry.label, freshness: status, marker: "", markerShown: false, thumbnail: "", flagged: false, kind,
    removable: kind !== null && removable,
  };
  /** @type {CardFace} */
  let face;
  if (kind !== null) {
    const check = checkPayload(held);
    card.thumbnail = checkThumbnail(kind, check, options);
    face = checkFace(kind, check, status, error);
    if (check === null) return { ...card, ...face };
  } else if (payload === null) {
    return { ...card, value: MISSING, note: status === "error" ? "Report unavailable." : "Loading report..." };
  } else {
    face = cardFace(/** @type {ReportView} */ (id), payload);
  }
  // A failed update keeps the earlier report on screen, as the report does, and says why.
  if (error) {
    return { ...card, ...face, note: `Update failed. ${error}`, marker: EARLIER, markerShown: true };
  }
  // A graph asked on open is not asked again after an edit: its earlier numbers say so in view
  // until its new answer replaces them, through the wait for an Update and the Update itself.
  const onOpen = isOnOpenKey(id);
  if (status === "updating") return { ...card, ...face, marker: `${EARLIER}, updating`, markerShown: onOpen };
  if (onOpen && (status === "stale" || status === "queued")) return { ...card, ...face, marker: EARLIER, markerShown: true };
  if (status === "stale") return { ...card, ...face, marker: `${EARLIER}, may be out of date` };
  return { ...card, ...face };
}

/**
 * The entries of `group` with a card: every report view, and each check the model offers.
 * @param {Readonly<{entries: readonly AssessEntry[]}>} group @param {readonly CheckReport[]} offered
 * @returns {AssessEntry[]}
 */
function carded(group, offered) {
  return group.entries.filter((entry) => isReportView(entry.id) || (isCheckReport(entry.id) && offered.includes(entry.id)));
}

/**
 * The groups the overview draws, each with its entries that have a card: as given, or else
 * from the Assess list and the checks the model offers.
 * @param {OverviewOptions} options @returns {{name: string, entries: readonly AssessEntry[]}[]}
 */
function cardGroups({ offered, groups }) {
  if (groups) return groups.map((group) => ({ name: group.name, entries: group.entries }));
  return ASSESS_GROUPS.map((group) => ({ name: group.name, entries: carded(group, offered) }));
}

/**
 * A card per Assess report, in list order; a check's when the model offers it, or when given
 * the groups, a card per graph they show.
 * @param {Readonly<Partial<Record<string, EvidenceState>>>} evidence
 * @param {OverviewOptions} [options]
 * @returns {CardModel[]}
 */
export function overviewCards(evidence, options = NO_CHECKS) {
  return overviewGroups(evidence, options).flatMap((group) => group.cards);
}

/**
 * A card as built: its title, and the parts its renderer (`renderCard`) writes, empty. A check
 * card's plot is its own for as long as the card is, whatever it draws. A graph asked only on
 * open says so (`data-asked="on-open"`): it stays unread on the overview by design.
 * @param {CardModel} card
 */
function cardMarkup(card) {
  const id = escapeHTML(card.id);
  const plot = card.kind !== null ? '<span class="assess-card-plot" aria-hidden="true"></span>' : "";
  const asked = isOnOpenKey(card.id) ? ' data-asked="on-open"' : "";
  const button = `<button class="assess-card" type="button" data-card="${id}"${asked}>` +
    `<span class="assess-card-title"><span class="assess-flag" aria-hidden="true"></span>${escapeHTML(card.title)}</span>` +
    plot +
    '<span class="assess-card-value"></span><span class="assess-card-marker"></span><span class="assess-card-note"></span>' +
    "</button>";
  if (!card.removable) return button;
  // A graph's card holds its remove button beside the card's own, never inside it.
  return `<div class="assess-card-slot">${button}` +
    `<button class="assess-card-remove" type="button" data-remove="${id}" aria-label="Remove ${escapeHTML(card.title)}">` +
    `<svg class="toolbar-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${REMOVE_ICON}"></path></svg></button></div>`;
}

/** The "+" card, last, in a grid of its own with no heading. */
const PLUS_MARKUP = '<div class="assess-card-grid assess-plus-grid">' +
  `<button class="assess-card assess-plus" type="button" data-plus aria-expanded="false" aria-controls="graphPicker">` +
  `<svg class="toolbar-icon" viewBox="0 0 24 24" aria-hidden="true"><path d="${PLUS_ICON}"></path></svg>` +
  "<span>Add a graph</span></button></div>";

/**
 * Write `card` onto its node, the one writer of what a built card shows: its freshness, its flag,
 * its thumbnail, which it writes only when the drawing moved, its number, marker and note.
 * @param {HTMLElement} node @param {CardModel} card
 */
function renderCard(node, card) {
  node.dataset.freshness = card.freshness;
  node.dataset.flagged = String(card.flagged);
  const plot = node.querySelector(".assess-card-plot");
  if (plot && DRAWN_PLOTS.get(plot) !== card.thumbnail) {
    plot.innerHTML = card.thumbnail;
    DRAWN_PLOTS.set(plot, card.thumbnail);
  }
  const value = node.querySelector(".assess-card-value");
  const marker = node.querySelector(".assess-card-marker");
  const note = node.querySelector(".assess-card-note");
  if (value) value.textContent = card.value;
  if (marker instanceof HTMLElement) {
    marker.textContent = card.marker;
    marker.dataset.shown = String(card.markerShown);
  }
  if (note) note.textContent = card.note;
}

/**
 * The overview's cards as built, a section per group under its heading; each card's renderer
 * then writes what it shows.
 * @param {CardGroup[]} groups
 * @param {Readonly<PlusCard>} [plus] the "+" card, last when shown
 * @returns {string}
 */
export function overviewMarkup(groups, plus = NO_PLUS) {
  return groups.map((group) =>
    '<section class="assess-card-group">' +
    `<h3 class="assess-section-title">${escapeHTML(group.name)}</h3>` +
    `<div class="assess-card-grid">${group.cards.map(cardMarkup).join("")}</div>` +
    "</section>").join("") + (plus.shown ? PLUS_MARKUP : "");
}

/**
 * Draw the cards into `root`: built when the set of cards changes, and each card then written in
 * place by its renderer, so a card being pressed or holding focus stays the same element while
 * another report lands. The "+" card, when shown, is last, and says whether its choice is open.
 * @param {HTMLElement} root
 * @param {CardGroup[]} groups
 * @param {Readonly<PlusCard>} [plus]
 */
export function drawOverview(root, groups, plus = NO_PLUS) {
  const cards = groups.flatMap((group) => group.cards);
  const ids = [...cards.map((card) => card.id), ...(plus.shown ? [PLUS] : [])];
  /** @returns {Map<string, HTMLElement>} the drawn cards by id, the "+" card last */
  const drawn = () => new Map([...root.querySelectorAll("[data-card]"), ...root.querySelectorAll("[data-plus]")]
    .flatMap((node) => (node instanceof HTMLElement ? [[node.dataset.card ?? PLUS, node]] : [])));
  let nodes = drawn();
  if ([...nodes.keys()].join("\n") !== ids.join("\n")) {
    root.innerHTML = overviewMarkup(groups, plus);
    nodes = drawn();
  }
  for (const card of cards) {
    const node = nodes.get(card.id);
    if (node) renderCard(node, card);
  }
  const button = nodes.get(PLUS);
  if (button && button.getAttribute("aria-expanded") !== String(plus.open)) button.setAttribute("aria-expanded", String(plus.open));
}

/**
 * The cards under their group headings; a group with no card is left out.
 * @param {Readonly<Partial<Record<string, EvidenceState>>>} evidence each report's and graph's, by its key
 * @param {OverviewOptions} [options]
 * @returns {CardGroup[]}
 */
export function overviewGroups(evidence, options = NO_CHECKS) {
  const scene = { compare: options.compare, highlight: options.highlight ?? false };
  const off = options.splice ? options.off ?? {} : {};
  return cardGroups(options).map((group) => ({
    name: group.name,
    cards: group.entries.map((entry) => overviewCard(entry, evidence, scene, options.removable ?? true, off)),
  })).filter((group) => group.cards.length > 0);
}

/**
 * Wire the cards once: a click on a card opens its report or graph, on a graph's remove button
 * removes it, and on the "+" card turns its choice open or closed.
 * @param {HTMLElement} root
 * @param {{onOpen: (id: ReportName|GraphKey) => unknown, onRemove?: (id: GraphKey) => unknown,
 *   onPlus?: (button: HTMLElement) => unknown}} handlers
 * @returns {{destroy(): void}}
 */
export function bindOverview(root, { onOpen, onRemove = () => {}, onPlus = () => {} }) {
  /** @param {MouseEvent} event */
  function onClick(event) {
    const target = event.target instanceof Element ? event.target : null;
    const remove = target?.closest("[data-remove]");
    const removed = remove instanceof HTMLElement ? remove.dataset.remove : undefined;
    if (isCheckReport(removed) || isAddedGraphKey(removed)) {
      onRemove(removed);
      return;
    }
    const plus = target?.closest("[data-plus]");
    if (plus instanceof HTMLElement) {
      onPlus(plus);
      return;
    }
    const card = target?.closest("[data-card]");
    const id = card instanceof HTMLElement ? card.dataset.card : undefined;
    if (isReportName(id) || isAddedGraphKey(id)) onOpen(id);
  }

  root.addEventListener("click", onClick);
  return Object.freeze({
    destroy() {
      root.removeEventListener("click", onClick);
    },
  });
}
