// @ts-check

import { isAddedGraphKey, isCheckReport } from "../api/contracts.js";
import { escapeHTML } from "../format.js";
import { ASSESS_GROUPS, OVERVIEW_ENTRY, assessEntry } from "../state/assess.js";
import { defineMachine } from "../state/machine.js";

/** @typedef {import('../api/contracts.js').AppView} AppView */
/** @typedef {import('../state/assess.js').AssessEntry} AssessEntry */
/** @typedef {import('../state/assess.js').OverviewEntry} OverviewEntry */
/** @typedef {import('../api/contracts.js').CheckReport} CheckReport */
/** @typedef {import('../state/assess.js').AssessGroup} AssessGroup */
/**
 * The checks the model offers, and those of them flagged; a check it does not offer is hidden.
 * Given the groups with the graphs shown (state/assess.js `assessGroups`), the list draws those
 * entries instead, added graphs included, and with `addable` an Add a graph row at its foot.
 * @typedef {{offered: readonly CheckReport[], flagged: readonly string[],
 *   groups?: readonly Readonly<AssessGroup>[], addable?: boolean}} ListChecks
 */

/** A row's entry: a view's, or the Add a graph row's. @typedef {{id: string, label: string, hint: string, icon: string}} RowEntry */

/** @type {ListChecks} */
const NO_CHECKS = Object.freeze({ offered: Object.freeze([]), flagged: Object.freeze([]) });

/** The Add a graph row's entry id, which no view takes. */
export const ADD_ENTRY = "add-graph";
/** @type {Readonly<RowEntry>} */
const ADD_ROW = Object.freeze({
  id: ADD_ENTRY,
  label: "Add a graph",
  hint: "Opens the overview with the choice of graphs open below its cards.",
  icon: "M12 5v14M5 12h14",
});
// A row names its graph by at most this many characters, the last an ellipsis; its accessible
// name and popover keep the whole name.
const ROW_LABEL = 40;

/** @param {string} label @returns {string} */
const shortLabel = (label) => {
  const chars = Array.from(label);
  return chars.length > ROW_LABEL ? `${chars.slice(0, ROW_LABEL - 1).join("")}…` : label;
};

const STEP_KEYS = new Set(["ArrowUp", "ArrowDown", "Home", "End"]);

/**
 * The list's single tab stop: on the open entry (`current`), or on the row the arrow keys moved
 * it to (`roving`), which keeps it until an entry is opened, or an offer hides that row.
 */
export const LIST_STOP = defineMachine({
  name: "assess list tab stop",
  initial: "current",
  moves: {
    current: { step: "roving" },
    roving: { step: "roving", open: "current", hide: "current" },
  },
});

/** @typedef {{state: 'current'} | {state: 'roving', id: string}} ListStop */
/** @type {Readonly<ListStop>} */
const AT_CURRENT = Object.freeze({ state: "current" });

/**
 * The entry that holds the list's tab stop: the open one, else the Overview.
 * @param {AppView} view
 */
function currentEntry(view) {
  return assessEntry(view) ? view : OVERVIEW_ENTRY.id;
}

/**
 * Whether the row of entry `id` is not shown: a check the model does not offer. Where the list
 * is given its groups, only the rows they hold are drawn, the Overview and the Add a graph row
 * beside them, and an entry they do not hold has no row.
 * @param {string} id @param {ListChecks} checks
 */
function rowHidden(id, checks) {
  if (!checks.groups) return isCheckReport(id) && !checks.offered.includes(id);
  if (id === OVERVIEW_ENTRY.id || (checks.addable && id === ADD_ENTRY)) return false;
  return !checks.groups.some((group) => group.entries.some((entry) => entry.id === id));
}

/**
 * Whether the row of entry `id` is flagged.
 * @param {string} id @param {ListChecks} checks
 */
function rowFlagged(id, checks) {
  return (isCheckReport(id) || isAddedGraphKey(id)) && checks.flagged.includes(id);
}

/**
 * The list's groups and their entries, as given or as the Assess list holds them.
 * @param {ListChecks} checks @returns {readonly Readonly<AssessGroup>[]}
 */
const listGroups = (checks) => checks.groups ?? ASSESS_GROUPS;

/**
 * Every row's entry id in list order: the Overview, each group's entries, and the Add a graph
 * row where it is offered. The list is built again when these change.
 * @param {ListChecks} checks @returns {string}
 */
const rowIds = (checks) => [OVERVIEW_ENTRY.id, ...listGroups(checks).flatMap((group) => group.entries.map((entry) => entry.id)),
  ...(checks.addable ? [ADD_ENTRY] : [])].join("\n");

/** A row's accessible name, which says when its check is flagged. @param {string} label @param {boolean} flagged */
const rowName = (label, flagged) => (flagged ? `${label}, flagged` : label);

/**
 * @param {Readonly<RowEntry>} entry
 * @param {string} current
 * @param {ListChecks} checks
 */
function rowMarkup(entry, current, checks) {
  const open = entry.id === current;
  const flagged = rowFlagged(entry.id, checks);
  const label = escapeHTML(entry.label);
  const extra = entry.id === ADD_ENTRY ? " assess-add-row" : "";
  return `<button class="assess-row${extra}" type="button" data-assess-entry="${escapeHTML(entry.id)}" data-flagged="${flagged}"` +
    `${rowHidden(entry.id, checks) ? " hidden" : ""}` +
    `${open ? ' aria-current="true"' : ""} tabindex="${open ? 0 : -1}" aria-label="${escapeHTML(rowName(entry.label, flagged))}"` +
    ` data-popover-title="${label}" data-popover-body="${escapeHTML(entry.hint)}">` +
    '<svg class="toolbar-icon" viewBox="0 0 24 24" aria-hidden="true">' +
    `<path d="${entry.icon}"></path></svg>` +
    `<span class="assess-row-label">${escapeHTML(shortLabel(entry.label))}</span><span class="assess-flag" aria-hidden="true"></span></button>`;
}

/**
 * The Assess list: the Overview, then each group under its heading. A check the model does
 * not offer is hidden, and a group with nothing shown with it.
 * @param {AppView} view the view on screen; its entry is current and the tab stop
 * @param {ListChecks} [checks]
 * @returns {string}
 */
export function assessListMarkup(view, checks = NO_CHECKS) {
  const current = currentEntry(view);
  const groups = listGroups(checks).map((group) =>
    `<div class="assess-group" data-assess-group="${group.key}"` +
    `${group.entries.every((entry) => rowHidden(entry.id, checks)) ? " hidden" : ""}>` +
    `<h3 class="assess-group-title">${escapeHTML(group.name)}</h3>` +
    group.entries.map((entry) => rowMarkup(entry, current, checks)).join("") +
    "</div>");
  const add = checks.addable ? `<div class="assess-group assess-add">${rowMarkup(ADD_ROW, current, checks)}</div>` : "";
  return rowMarkup(OVERVIEW_ENTRY, current, checks) + groups.join("") + add;
}

/** The entries shown, in list order. @param {HTMLElement} root @returns {HTMLElement[]} */
function rowsOf(root) {
  const rows = Array.from(root.querySelectorAll("[data-assess-entry]")).filter(
    /** @returns {row is HTMLElement} */ (row) => row instanceof HTMLElement,
  );
  return rows.filter((row) => !row.hidden);
}

/**
 * The entry that holds the tab stop at the open entry: an open check the model does not offer
 * has no row to hold it, and the Overview does.
 * @param {AppView} view @param {ListChecks} checks
 */
function currentStop(view, checks) {
  const current = currentEntry(view);
  return rowHidden(current, checks) ? OVERVIEW_ENTRY.id : current;
}

/**
 * Draw the list once, then show the checks the model offers, flag those flagged, and mark the
 * entry of `view` current. The rows stay in place, so focus on one survives; the tab stop is
 * the list owner's (`bindAssessList`).
 * @param {HTMLElement} root
 * @param {AppView} view
 * @param {ListChecks} checks
 */
function renderAssessList(root, view, checks) {
  const drawn = Array.from(root.querySelectorAll("[data-assess-entry]"), (row) => (row instanceof HTMLElement ? row.dataset.assessEntry : ""));
  // Without its groups the list holds every row, drawn once; with them, it is built again when
  // its rows change, and a row that had focus and is still drawn keeps it.
  if (drawn.length === 0 || (checks.groups && drawn.join("\n") !== rowIds(checks))) {
    const active = root.ownerDocument?.activeElement;
    const focused = active instanceof HTMLElement && root.contains(active) ? active.dataset.assessEntry : undefined;
    root.innerHTML = assessListMarkup(view, checks);
    const again = Array.from(root.querySelectorAll("[data-assess-entry]"));
    const keep = again.find((row) => row instanceof HTMLElement && row.dataset.assessEntry === focused);
    if (keep instanceof HTMLElement) keep.focus();
  }
  const current = currentEntry(view);
  for (const row of root.querySelectorAll("[data-assess-entry]")) {
    if (!(row instanceof HTMLElement)) continue;
    const id = row.dataset.assessEntry ?? "";
    const entry = id === ADD_ENTRY ? ADD_ROW : assessEntry(id);
    const flagged = rowFlagged(id, checks);
    row.hidden = rowHidden(id, checks);
    row.dataset.flagged = String(flagged);
    if (entry) row.setAttribute("aria-label", rowName(entry.label, flagged));
    if (id === current) row.setAttribute("aria-current", "true");
    else row.removeAttribute("aria-current");
  }
  for (const group of root.querySelectorAll("[data-assess-group]")) {
    if (group instanceof HTMLElement) group.hidden = !group.querySelector("[data-assess-entry]:not([hidden])");
  }
}

/**
 * The entry a key moves to from `from`: ArrowUp and ArrowDown step and stop at
 * the ends, Home and End jump to them. Any other key, or an unknown entry, is null.
 * @param {readonly string[]} ids the entries in list order
 * @param {string} from
 * @param {string} key
 * @returns {string|null}
 */
export function stepEntry(ids, from, key) {
  const index = ids.indexOf(from);
  if (index < 0 || !STEP_KEYS.has(key)) return null;
  if (key === "Home") return ids[0];
  if (key === "End") return ids[ids.length - 1];
  const next = index + (key === "ArrowDown" ? 1 : -1);
  return ids[Math.min(Math.max(next, 0), ids.length - 1)];
}

/**
 * Wire the list once, and own it: `render` draws the rows for the view on screen and the checks
 * it offers and flags, and the list's tab stop is this owner's alone (`LIST_STOP`). An entry is a
 * button, so a click, Enter or Space opens it; the arrows, Home and End move focus and the tab
 * stop with it.
 * The Add a graph row calls `onAdd` with itself.
 * @param {HTMLElement} root
 * @param {{onOpen: (view: AppView) => unknown, onAdd?: (row: HTMLElement) => unknown}} handlers
 * @returns {{render(view: AppView, checks?: ListChecks): void, stop(): Readonly<ListStop>, destroy(): void}}
 */
export function bindAssessList(root, { onOpen, onAdd = () => {} }) {
  /** @type {Readonly<ListStop>} */
  let stop = AT_CURRENT;
  /** @type {AppView|null} */
  let view = null;
  let checks = NO_CHECKS;

  /**
   * The one writer of the tab stop: `event` moves it to `value`, when the table takes `event` to
   * `value`'s state, and every row's `tabIndex` is written from it.
   * @param {'step'|'open'|'hide'|null} event null writes the stop as it is @param {Readonly<ListStop>} value
   */
  function move(event, value) {
    if (event !== null && LIST_STOP.next(stop.state, event) === value.state) stop = value;
    if (view === null) return;
    const id = stop.state === "roving" ? stop.id : currentStop(view, checks);
    for (const row of root.querySelectorAll("[data-assess-entry]")) {
      if (row instanceof HTMLElement) row.tabIndex = !row.hidden && row.dataset.assessEntry === id ? 0 : -1;
    }
  }

  /** @param {AppView} next @param {ListChecks} [offer] */
  function render(next, offer = NO_CHECKS) {
    const opened = view !== null && next !== view;
    view = next;
    checks = offer;
    renderAssessList(root, view, checks);
    if (opened) move("open", AT_CURRENT);
    else if (stop.state === "roving" && rowHidden(stop.id, checks)) move("hide", AT_CURRENT);
    else move(null, stop);
  }

  /** @param {EventTarget|null} target */
  const rowOf = (target) => {
    const row = target instanceof Element ? target.closest("[data-assess-entry]") : null;
    return row instanceof HTMLElement && root.contains(row) ? row : null;
  };

  /** @param {MouseEvent} event */
  function onClick(event) {
    const row = rowOf(event.target);
    const entry = row?.dataset.assessEntry;
    if (row && entry === ADD_ENTRY) {
      onAdd(row);
      return;
    }
    if (!entry || !assessEntry(entry)) return;
    // Opening the entry already open draws nothing new, so the stop comes back to it here.
    if (entry === view) move("open", AT_CURRENT);
    onOpen(/** @type {AppView} */ (entry));
  }

  /** @param {KeyboardEvent} event */
  function onKeyDown(event) {
    const row = rowOf(event.target);
    if (!row) return;
    const rows = rowsOf(root);
    const next = stepEntry(rows.map((each) => each.dataset.assessEntry ?? ""), row.dataset.assessEntry ?? "", event.key);
    if (next === null) return;
    event.preventDefault();
    move("step", { state: "roving", id: next });
    rows.find((each) => each.dataset.assessEntry === next)?.focus();
  }

  root.addEventListener("click", onClick);
  root.addEventListener("keydown", onKeyDown);
  return Object.freeze({
    render,
    stop: () => stop,
    destroy() {
      root.removeEventListener("click", onClick);
      root.removeEventListener("keydown", onKeyDown);
    },
  });
}
