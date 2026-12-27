// @ts-check

import { sparkline } from "../chart/sparkline.js";
import { fmtEdf } from "../format.js";
import { partOf } from "./part.js";

/** @typedef {import('../api/contracts.js').TermPayload} TermPayload */
/** @typedef {{key:string, label:string, note:string}} FeaturePiece a splice piece's heading */
/**
 * A row the list shows and never selects: a splice tail's shape. `kind` and `value` fill the
 * places a term's kind and EDF take; `label` says it all in one sentence.
 * @typedef {{name:string, kind:string, value:string, label:string}} LockedRow
 */
/**
 * A heading and its terms; a distributional model's group also names the
 * parameter's role, which colours the heading and the rows' mini curves. A
 * splice's group also carries its piece's heading, which every group of the
 * piece shares and which sets the section's colour role, and the tail's shape group its locked row. An empty heading
 * draws no subheading.
 * @typedef {[string, string[]]|[string, string[], "average"|"spread"]|
 *   [string, string[], "average"|"spread"|undefined, FeaturePiece, LockedRow|null]} FeatureGroup
 */
/** @typedef {import('../api/contracts.js').InteractionView} InteractionView */
/**
 * @typedef {{terms:Record<string, TermPayload>, interactions:Record<string, InteractionView>,
 *   activeTerm:string, tabStop:string|undefined, waiting:ReadonlySet<string>}} RowState
 */

const STORAGE_KEY = "superglm.editor.featureList";
const STEP_KEYS = new Set(["ArrowUp", "ArrowDown", "Home", "End"]);
const SVG_NS = "http://www.w3.org/2000/svg";
const MINI_CURVE = { width: 96, height: 16 };
// Note under the tail's Shape heading; its locked row has no term to carry one.
const TAIL_SHAPE_NOTE = "How heavy the tail is";
const LOCK_PATH = "M5 7V5a3 3 0 0 1 6 0v2M4 7h8v6H4z";
// A row the list steps through: a term's or an interaction's.
const ROW = "[data-term], [data-interaction]";

/**
 * Keep the features whose displayed name contains the query, ignoring case; a
 * group left empty drops out, and a group's piece heading stays with it. A
 * locked row is kept when its own name matches. An empty query returns the
 * groups untouched.
 *
 * @param {FeatureGroup[]} groups
 * @param {string} query
 * @param {(name:string)=>string} [label] the name a feature is shown and searched by
 * @returns {FeatureGroup[]}
 */
export function filterFeatures(groups, query, label = (name) => name) {
  const needle = query.trim().toLowerCase();
  if (!needle) return groups;
  /** @type {FeatureGroup[]} */
  const kept = [];
  for (const [group, names, ...rest] of groups) {
    const matches = names.filter((name) => label(name).toLowerCase().includes(needle));
    const locked = rest.length > 2 ? rest[2] : null;
    if (matches.length || locked?.name.toLowerCase().includes(needle)) {
      kept.push(/** @type {FeatureGroup} */ ([group, matches, ...rest]));
    }
  }
  return kept;
}

/**
 * Wire the feature list once. A row is a button, so Enter and Space select it
 * through its click; ArrowUp/ArrowDown, Home and End step focus through the
 * visible rows, ArrowUp on the first row returns to the search box, ArrowDown
 * in the search box enters the list, and Enter there opens the first match.
 *
 * @param {{search:HTMLInputElement, rows:HTMLElement, toggle:HTMLButtonElement}} nodes
 * @param {{onSelect:(name:string)=>unknown, onQuery:(query:string)=>unknown, onToggle:()=>unknown,
 *   onInteraction?:(key:string)=>unknown}} handlers `onSelect` takes a term's row, `onInteraction`
 *   an interaction's
 * @returns {{destroy:()=>void}}
 */
export function bindFeatureList({ search, rows, toggle }, { onSelect, onQuery, onToggle, onInteraction = () => {} }) {
  /** @param {HTMLElement} row */
  function choose(row) {
    if (row.dataset.interaction) onInteraction(row.dataset.interaction);
    else onSelect(/** @type {string} */ (row.dataset.term));
  }

  /** @param {Event} event */
  function onRowsClick(event) {
    const row = rowOf(event.target);
    if (row) choose(row);
  }

  /** @param {KeyboardEvent} event */
  function onRowsKeyDown(event) {
    const row = rowOf(event.target);
    if (!row || !STEP_KEYS.has(event.key)) return;
    event.preventDefault();
    const visible = visibleRows(rows);
    const index = visible.indexOf(row);
    if (event.key === "ArrowUp" && index === 0) {
      search.focus();
      return;
    }
    const next = event.key === "Home"
      ? 0
      : event.key === "End"
        ? visible.length - 1
        : index + (event.key === "ArrowDown" ? 1 : -1);
    visible[Math.min(next, visible.length - 1)].focus();
  }

  /** @param {KeyboardEvent} event */
  function onSearchKeyDown(event) {
    if (event.key === "ArrowDown") {
      const stop = rows.querySelector(`:is(${ROW})[tabindex="0"]`);
      if (!(stop instanceof HTMLElement)) return;
      event.preventDefault();
      stop.focus();
    } else if (event.key === "Enter") {
      const first = visibleRows(rows)[0];
      if (!first || !search.value.trim()) return;
      event.preventDefault();
      choose(first);
    } else if (event.key === "Escape" && search.value) {
      event.preventDefault();
      search.value = "";
      onQuery("");
    }
  }

  function onSearchInput() {
    onQuery(search.value);
  }

  rows.addEventListener("click", onRowsClick);
  rows.addEventListener("keydown", onRowsKeyDown);
  search.addEventListener("input", onSearchInput);
  search.addEventListener("keydown", onSearchKeyDown);
  toggle.addEventListener("click", onToggle);

  return Object.freeze({
    destroy() {
      rows.removeEventListener("click", onRowsClick);
      rows.removeEventListener("keydown", onRowsKeyDown);
      search.removeEventListener("input", onSearchInput);
      search.removeEventListener("keydown", onSearchKeyDown);
      toggle.removeEventListener("click", onToggle);
    },
  });
}

/**
 * Render the list from editor state: rows grouped as the chart groups terms,
 * the active row marked current, made the list's single tab stop and scrolled
 * into view, and the collapsed strip naming it. A row that had focus keeps it.
 *
 * @param {{root:HTMLElement, rows:HTMLElement, toggle:HTMLButtonElement, strip:HTMLElement}} nodes
 * @param {{groups:FeatureGroup[], terms:Record<string, TermPayload>, activeTerm:string, query:string, open:boolean,
 *   waiting?:ReadonlySet<string>, interactions?:Record<string, InteractionView>}} state `groups` may hold
 *   interactions' keys (`withInteractions`), and `activeTerm` names the term or interaction shown
 */
export function renderFeatureList(
  { root, rows, toggle, strip },
  { groups, terms, activeTerm, query, open, waiting = new Set(), interactions = {} },
) {
  root.dataset.open = String(open);
  toggle.setAttribute("aria-expanded", String(open));
  const shown = interactions[activeTerm];
  strip.textContent = shown
    ? [shown.title, partOf(shown)?.name].filter(Boolean).join(" · ")
    : stripLabel(terms[activeTerm], activeTerm);

  const doc = root.ownerDocument;
  const visible = filterFeatures(groups, query, (name) => terms[name]?.term_label ?? interactions[name]?.title ?? name);
  const names = visible.flatMap(([, groupNames]) => groupNames);
  const hasLocked = visible.some((group) => group.length > 3 && group[4]);
  const tabStop = names.includes(activeTerm) ? activeTerm : names[0];
  const focused = doc.activeElement;
  const focusedName = focused instanceof HTMLElement && rows.contains(focused) ? nameOf(focused) : undefined;

  /** @type {RowState} */
  const rowState = { terms, interactions, activeTerm, tabStop, waiting };
  rows.replaceChildren(...groupNodes(doc, visible, rowState));
  if (query.trim() && names.length === 0 && !hasLocked) {
    const notice = doc.createElement("p");
    notice.className = "feature-empty";
    notice.textContent = "No features match.";
    rows.appendChild(notice);
  }

  const active = rows.querySelector('[aria-current="true"]');
  if (active instanceof HTMLElement) active.scrollIntoView({ block: "nearest" });
  const refocus = visibleRows(rows).find((row) => nameOf(row) === focusedName);
  if (refocus) refocus.focus();
}

/**
 * Whether the list was left open or collapsed; with no stored choice, or
 * unusable storage (private mode, a blocked origin), `fallback` decides.
 * @param {boolean} fallback
 * @param {Pick<Storage, 'getItem'>} [storage] defaults to localStorage, whose access may itself throw
 */
export function readFeatureListOpen(fallback, storage) {
  try {
    const stored = (storage ?? localStorage).getItem(STORAGE_KEY);
    return stored === null ? fallback : stored === "open";
  } catch {
    return fallback;
  }
}

/** @param {boolean} open @param {Pick<Storage, 'setItem'>} [storage] */
export function storeFeatureListOpen(open, storage) {
  try {
    (storage ?? localStorage).setItem(STORAGE_KEY, open ? "open" : "collapsed");
  } catch {
    // Unusable storage: the preference lasts this page only.
  }
}

/**
 * The groups' sections, each splice group inside its piece's section, which
 * opens with the piece's heading once.
 * @param {Document} doc @param {FeatureGroup[]} groups @param {RowState} rowState
 * @returns {HTMLElement[]}
 */
function groupNodes(doc, groups, rowState) {
  /** @type {HTMLElement[]} */
  const nodes = [];
  /** @type {HTMLElement|null} */
  let pieceSection = null;
  for (const group of groups) {
    const [heading, names, role] = group;
    const piece = group.length > 3 ? group[3] : null;
    const locked = group.length > 3 ? group[4] : null;
    const section = featureGroup(doc, heading, names, role, rowState, locked);
    if (!piece) {
      nodes.push(section);
      pieceSection = null;
      continue;
    }
    if (pieceSection?.dataset.piece !== piece.key) {
      pieceSection = pieceNode(doc, piece);
      nodes.push(pieceSection);
    }
    pieceSection.append(section);
  }
  return nodes;
}

/** Build a splice part's coloured section and two-line heading. @param {Document} doc @param {FeaturePiece} piece */
function pieceNode(doc, piece) {
  const section = doc.createElement("section");
  section.className = "feature-piece";
  section.dataset.piece = piece.key;
  section.dataset.role = piece.key;
  const title = doc.createElement("h3");
  title.className = "feature-piece-title";
  title.dataset.helpControl = `splice_${piece.key}`;
  title.append(span(doc, "feature-piece-name", piece.label), span(doc, "feature-piece-note", piece.note));
  section.append(title);
  return section;
}

/**
 * @param {Document} doc @param {string} group @param {string[]} names
 * @param {"average"|"spread"|undefined} role @param {RowState} rowState
 * @param {LockedRow|null} [locked]
 */
function featureGroup(doc, group, names, role, rowState, locked = null) {
  const section = doc.createElement("section");
  section.className = "feature-group";
  if (role) section.dataset.role = role;
  if (group) {
    const title = doc.createElement("h3");
    title.className = "feature-group-title";
    title.append(span(doc, "feature-group-name", group));
    const note = locked ? TAIL_SHAPE_NOTE : rowState.terms[names[0]]?.parameter_note;
    if (note) title.append(span(doc, "feature-group-note", note));
    if (role) title.dataset.role = role;
    section.append(title);
  }
  section.append(...names.map((name) => featureRow(doc, name, rowState)));
  if (locked) section.append(lockedRow(doc, locked));
  return section;
}

/**
 * A row shown and never selected: not a button, no term, out of the list's
 * keyboard steps. A lock after its name says it cannot be edited.
 * @param {Document} doc @param {LockedRow} locked
 */
function lockedRow(doc, locked) {
  const row = doc.createElement("div");
  row.className = "feature-row feature-row-locked";
  row.title = locked.label;
  const name = span(doc, "feature-row-name", locked.name);
  name.append(lockIcon(doc));
  row.append(
    name,
    span(doc, "feature-row-kind", locked.kind),
    span(doc, "feature-row-edf", locked.value),
  );
  return row;
}

/** @param {Document} doc */
function lockIcon(doc) {
  const svg = doc.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "feature-row-lock");
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  const path = doc.createElementNS(SVG_NS, "path");
  path.setAttribute("d", LOCK_PATH);
  svg.append(path);
  return svg;
}

/**
 * A term's row: its name, its curve drawn small, its kind and EDF; or an interaction's: its name,
 * its kind and its bands.
 * @param {Document} doc @param {string} name @param {RowState} rowState
 */
function featureRow(doc, name, { terms, interactions, activeTerm, tabStop, waiting }) {
  const term = terms[name];
  const view = term ? null : interactions[name];
  const row = doc.createElement("button");
  row.type = "button";
  row.className = "feature-row";
  row.dataset[view ? "interaction" : "term"] = name;
  row.tabIndex = name === tabStop ? 0 : -1;
  if (name === activeTerm) row.setAttribute("aria-current", "true");
  row.append(span(doc, "feature-row-name", view ? view.title : term.term_label ?? name));
  if (waiting.has(name)) row.append(waitingDot(doc));
  if (!view) row.append(miniCurve(doc, term));
  row.append(
    span(doc, "feature-row-kind", view ? view.kind : term.term_type || term.kind || "term"),
    span(doc, "feature-row-edf", view ? `${view.bands.length} bands` : edfLabel(term.effective_df)),
  );
  return row;
}

/**
 * The active feature as the collapsed strip names it: a distributional
 * model's feature carries its parameter, since one name is in two groups, and
 * a splice's its piece before the parameter.
 * @param {TermPayload|undefined} term @param {string} name
 */
export function stripLabel(term, name) {
  if (!term?.term_label) return name;
  return [term.term_label, partOf(term)?.name].filter(Boolean).join(" · ");
}

/**
 * The feature's effect drawn small, in its parameter's colour; a SuperGLM
 * term's curve is of the mean and takes the mean's colour. It repeats what
 * the row's name and kind already say, so it is hidden from assistive tech.
 * @param {Document} doc @param {TermPayload} term
 */
function miniCurve(doc, term) {
  const { width, height } = MINI_CURVE;
  const svg = doc.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "mini-curve");
  svg.setAttribute("viewBox", `0 0 ${width} ${height}`);
  svg.setAttribute("width", String(width));
  svg.setAttribute("height", String(height));
  svg.setAttribute("aria-hidden", "true");
  const curve = sparkline(term, MINI_CURVE);
  if (curve.kind === "line") {
    const path = doc.createElementNS(SVG_NS, "path");
    path.setAttribute("d", curve.d);
    svg.append(path);
    if (curve.reference) svg.append(referenceDot(doc, curve.reference));
    return svg;
  }
  for (const bar of curve.bars) {
    const rect = doc.createElementNS(SVG_NS, "rect");
    rect.setAttribute("x", String(bar.x));
    rect.setAttribute("y", String(bar.y));
    rect.setAttribute("width", String(bar.w));
    rect.setAttribute("height", String(bar.h));
    if (bar.reference) {
      rect.setAttribute("class", "mini-reference");
      rect.setAttribute("rx", String(bar.h / 2));
    }
    svg.append(rect);
  }
  return svg;
}

/** The reference level's mark on a line. @param {Document} doc @param {{x:number, y:number}} point */
function referenceDot(doc, { x, y }) {
  const dot = doc.createElementNS(SVG_NS, "circle");
  dot.setAttribute("class", "mini-reference");
  dot.setAttribute("cx", String(x));
  dot.setAttribute("cy", String(y));
  dot.setAttribute("r", "1.75");
  return dot;
}

/** An amber dot right after the name of a term with a change waiting for Refit. @param {Document} doc */
function waitingDot(doc) {
  const dot = doc.createElement("span");
  dot.className = "feature-row-waiting";
  dot.setAttribute("role", "img");
  dot.setAttribute("aria-label", "Waiting for refit");
  return dot;
}

/** @param {Document} doc @param {string} className @param {string} text */
function span(doc, className, text) {
  const node = doc.createElement("span");
  node.className = className;
  node.textContent = text;
  return node;
}

/** @param {number|null|undefined} edf */
function edfLabel(edf) {
  return edf === null || edf === undefined ? "EDF —" : fmtEdf(edf);
}

/** @param {HTMLElement} rows @returns {HTMLElement[]} */
function visibleRows(rows) {
  return /** @type {HTMLElement[]} */ ([...rows.querySelectorAll(ROW)]);
}

/** A row's term or interaction. @param {HTMLElement} row */
function nameOf(row) {
  return row.dataset.term ?? row.dataset.interaction;
}

/** @param {EventTarget|null} target @returns {HTMLElement|null} */
function rowOf(target) {
  const row = target instanceof Element ? target.closest(ROW) : null;
  return row instanceof HTMLElement ? row : null;
}
