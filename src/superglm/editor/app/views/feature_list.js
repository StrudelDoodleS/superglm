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
 *   activeTerm:string, tabStop:string|undefined, waiting:ReadonlySet<string>,
 *   folded:ReadonlySet<string>, searching:boolean}} RowState
 */

const STORAGE_KEY = "superglm.editor.featureList";
const STEP_KEYS = new Set(["ArrowUp", "ArrowDown", "Home", "End"]);
const SVG_NS = "http://www.w3.org/2000/svg";
const MINI_CURVE = { width: 96, height: 16 };
// Note under the tail's Shape heading; its locked row has no term to carry one.
const TAIL_SHAPE_NOTE = "How heavy the tail is";
const LOCK_PATH = "M5 7V5a3 3 0 0 1 6 0v2M4 7h8v6H4z";
const FOLD_PATH = "m6 4 4 4-4 4";
// A row the list steps through: a term's or an interaction's.
const ROW = "[data-term], [data-interaction]";
const FOLD = "[data-fold]";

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
 * Return the heading keys a group sits under: its splice piece first, then
 * its own heading if it has one.
 * @param {FeatureGroup} group
 * @returns {string[]}
 */
export function foldKeys(group) {
  const piece = group.length > 3 ? group[3] : null;
  const own = group[0] ? [piece ? `${piece.key}/${group[0]}` : group[0]] : [];
  return piece ? [piece.key, ...own] : own;
}

/**
 * Wire the feature list once. A row is a button, so Enter and Space select it
 * through its click; ArrowUp/ArrowDown, Home and End step focus through the
 * visible rows, ArrowUp on the first row returns to the search box, ArrowDown
 * in the search box enters the list, and Enter there opens the first match.
 * A heading is a button too, outside the arrow steps: it collapses or expands its rows.
 *
 * @param {{search:HTMLInputElement, rows:HTMLElement, toggle:HTMLButtonElement}} nodes
 * @param {{onSelect:(name:string)=>unknown, onQuery:(query:string)=>unknown, onToggle:()=>unknown,
 *   onInteraction?:(key:string)=>unknown, onFold?:(key:string)=>unknown}} handlers `onSelect` takes a
 *   term's row, `onInteraction` an interaction's, and `onFold` a heading's key
 * @returns {{destroy:()=>void}}
 */
export function bindFeatureList(
  { search, rows, toggle },
  { onSelect, onQuery, onToggle, onInteraction = () => {}, onFold = () => {} },
) {
  /** @param {HTMLElement} row */
  function choose(row) {
    if (row.dataset.interaction) onInteraction(row.dataset.interaction);
    else onSelect(/** @type {string} */ (row.dataset.term));
  }

  /** @param {Event} event */
  function onRowsClick(event) {
    const row = rowOf(event.target);
    if (row) choose(row);
    else {
      const key = foldOf(event.target)?.dataset.fold;
      if (key) onFold(key);
    }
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
 * into view, and the collapsed strip naming it. A row or heading that had focus
 * keeps it. Search shows every match, even under collapsed headings.
 *
 * @param {{root:HTMLElement, rows:HTMLElement, toggle:HTMLButtonElement, strip:HTMLElement}} nodes
 * @param {{groups:FeatureGroup[], terms:Record<string, TermPayload>, activeTerm:string, query:string, open:boolean,
 *   waiting?:ReadonlySet<string>, interactions?:Record<string, InteractionView>,
 *   folded?:ReadonlySet<string>, reveal?:boolean}} state `groups` may hold interactions' keys
 *   (`withInteractions`), `activeTerm` names the term or interaction shown, `folded` holds collapsed
 *   heading keys (`foldKeys`), and `reveal` false keeps the current scroll position
 */
export function renderFeatureList(
  { root, rows, toggle, strip },
  { groups, terms, activeTerm, query, open, waiting = new Set(), interactions = {}, folded = new Set(), reveal = true },
) {
  root.dataset.open = String(open);
  toggle.setAttribute("aria-expanded", String(open));
  const shown = interactions[activeTerm];
  strip.textContent = shown
    ? [shown.title, partOf(shown)?.name].filter(Boolean).join(" · ")
    : stripLabel(terms[activeTerm], activeTerm);

  const doc = root.ownerDocument;
  const visible = filterFeatures(groups, query, (name) => terms[name]?.term_label ?? interactions[name]?.title ?? name);
  const searching = query.trim() !== "";
  const names = visible
    .filter((group) => searching || !foldKeys(group).some((key) => folded.has(key)))
    .flatMap(([, groupNames]) => groupNames);
  const hasLocked = visible.some((group) => group.length > 3 && group[4]);
  const tabStop = names.includes(activeTerm) ? activeTerm : names[0];
  const focused = doc.activeElement;
  const focusedName = focused instanceof HTMLElement && rows.contains(focused) ? nameOf(focused) : undefined;

  /** @type {RowState} */
  const rowState = { terms, interactions, activeTerm, tabStop, waiting, folded, searching };
  rows.replaceChildren(...groupNodes(doc, visible, rowState));
  if (searching && names.length === 0 && !hasLocked) {
    const notice = doc.createElement("p");
    notice.className = "feature-empty";
    notice.textContent = "No features match.";
    rows.appendChild(notice);
  }

  const active = rows.querySelector('[aria-current="true"]');
  if (reveal && active instanceof HTMLElement) active.scrollIntoView({ block: "nearest" });
  const refocus = [...rows.querySelectorAll(`${ROW}, ${FOLD}`)].find((node) => nameOf(node) === focusedName);
  if (refocus instanceof HTMLElement) refocus.focus();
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
    const piece = group.length > 3 ? group[3] : null;
    if (!piece) {
      nodes.push(featureGroup(doc, group, rowState));
      pieceSection = null;
      continue;
    }
    if (pieceSection?.dataset.piece !== piece.key) {
      const names = groups.flatMap((other) => (other.length > 3 && other[3]?.key === piece.key ? other[1] : []));
      pieceSection = pieceNode(doc, piece, names, rowState);
      nodes.push(pieceSection);
    }
    if (!isFolded(piece.key, rowState)) pieceSection.append(featureGroup(doc, group, rowState));
  }
  return nodes;
}

/**
 * Build a splice part's coloured section and two-line heading.
 * @param {Document} doc @param {FeaturePiece} piece @param {string[]} names every term in the part
 * @param {RowState} rowState
 */
function pieceNode(doc, piece, names, rowState) {
  const section = doc.createElement("section");
  section.className = "feature-piece";
  section.dataset.piece = piece.key;
  section.dataset.role = piece.key;
  const title = doc.createElement("h3");
  title.className = "feature-piece-title";
  title.dataset.helpControl = `splice_${piece.key}`;
  title.append(foldButton(doc, "feature-piece", { key: piece.key, name: piece.label, note: piece.note }, names, rowState));
  section.append(title);
  return section;
}

/** @param {Document} doc @param {FeatureGroup} group @param {RowState} rowState */
function featureGroup(doc, group, rowState) {
  const [name, names, role] = group;
  const locked = group.length > 3 ? group[4] : null;
  const key = foldKeys(group).at(-1) ?? "";
  const section = doc.createElement("section");
  section.className = "feature-group";
  if (role) section.dataset.role = role;
  if (name) {
    const title = doc.createElement("h3");
    title.className = "feature-group-title";
    const note = locked ? TAIL_SHAPE_NOTE : rowState.terms[names[0]]?.parameter_note;
    title.append(foldButton(doc, "feature-group", { key, name, note }, names, rowState));
    if (role) title.dataset.role = role;
    section.append(title);
    if (isFolded(key, rowState)) return section;
  }
  section.append(...names.map((term) => featureRow(doc, term, rowState)));
  if (locked) section.append(lockedRow(doc, locked));
  return section;
}

/** @param {string} key @param {RowState} rowState */
function isFolded(key, { folded, searching }) {
  return !searching && folded.has(key);
}

/**
 * Build a heading button showing its name and note, or, when collapsed, its term count and
 * how many wait for refit. Disabled during a search so every match stays visible.
 * @param {Document} doc @param {string} part the class prefix
 * @param {{key:string, name:string, note:string|null|undefined}} heading
 * @param {string[]} names @param {RowState} rowState
 */
function foldButton(doc, part, { key, name, note }, names, rowState) {
  const folded = isFolded(key, rowState);
  const button = doc.createElement("button");
  button.type = "button";
  button.className = "feature-fold";
  button.dataset.fold = key;
  button.disabled = rowState.searching;
  button.setAttribute("aria-expanded", String(!folded));
  button.append(span(doc, `${part}-name`, name), icon(doc, "feature-fold-mark", FOLD_PATH));
  const waiting = names.filter((term) => rowState.waiting.has(term)).length;
  const held = names.length
    ? `${names.length} ${names.length === 1 ? "term" : "terms"}${waiting ? ` · ${waiting} waiting for refit` : ""}`
    : "";
  const line = folded ? held : note;
  if (line) button.append(span(doc, `${part}-note`, line));
  return button;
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
  name.append(icon(doc, "feature-row-lock", LOCK_PATH));
  row.append(
    name,
    span(doc, "feature-row-kind", locked.kind),
    span(doc, "feature-row-edf", locked.value),
  );
  return row;
}

/** Build a 16-unit line icon hidden from assistive tech. @param {Document} doc @param {string} className @param {string} d */
function icon(doc, className, d) {
  const svg = doc.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", className);
  svg.setAttribute("viewBox", "0 0 16 16");
  svg.setAttribute("aria-hidden", "true");
  const path = doc.createElementNS(SVG_NS, "path");
  path.setAttribute("d", d);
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

/** Return a row's term or interaction name, or a prefixed heading key that cannot collide with either. @param {Element} node */
function nameOf(node) {
  const { term, interaction, fold } = /** @type {HTMLElement} */ (node).dataset;
  return term ?? interaction ?? (fold === undefined ? undefined : `\u0000${fold}`);
}

/** @param {EventTarget|null} target @returns {HTMLElement|null} */
function foldOf(target) {
  const heading = target instanceof Element ? target.closest(FOLD) : null;
  return heading instanceof HTMLElement ? heading : null;
}

/** @param {EventTarget|null} target @returns {HTMLElement|null} */
function rowOf(target) {
  const row = target instanceof Element ? target.closest(ROW) : null;
  return row instanceof HTMLElement ? row : null;
}
