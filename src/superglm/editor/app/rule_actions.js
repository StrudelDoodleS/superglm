// @ts-check
// What each Rules gesture stages: the term's whole declaration as a "rules" change takes it, with
// one item added, changed or taken off, and why an icon takes nothing from the selection. Pure:
// no DOM, no store. Every sentence is Python's (`rule_tools`); Python refuses the rest in the
// library's words when the change is staged.

/** @typedef {import('./api/contracts.js').TermPayload} TermPayload */
/** @typedef {import('./api/contracts.js').RuleTools} RuleTools */
/** @typedef {import('./api/contracts.js').SoughtPlace} SoughtPlace */
/** @typedef {number|string|SoughtPlace|null} End */
/** @typedef {{kind:string, lo?:End, hi?:End, at?:End, value?:number|null, bounds?:(number|null)[], per?:number|null, interactions?:boolean}} Item */
/** @typedef {{rules:Item[], points:Item[]}} Declared */
/** @typedef {{list:"rules"|"points", index:number, side:"lo"|"hi"|"at"|null}} Pick */

// The four icons that make two rules meet at a place the fit finds within the selection.
/** @type {Record<string, [string, string]>} */
const PAIRS = {
  falls_rises: ["decreasing", "increasing"],
  rises_falls: ["increasing", "decreasing"],
  convex_concave: ["convex", "concave"],
  rises_flat: ["increasing", "flat"]
};
const STRETCHED = ["increasing", "decreasing", "convex", "concave", "flat", "max_step", ...Object.keys(PAIRS)];

/** The term's rules and points as its waiting changes leave them, to change. @param {TermPayload} term */
export function declaredOf(term) {
  const marks = term.pending?.marks ?? term.marks;
  return /** @type {Declared} */ (structuredClone(marks?.declared ?? { rules: [], points: [] }));
}

/**
 * A term's levels in its own order as a stretch end names them, without an ordered term's special
 * levels (Python's `rule_tools.axis`); null on a numeric axis. @param {TermPayload} term
 */
export function axisOf(term) {
  return term.levels ? (term.rule_tools?.axis ?? term.levels) : null;
}

/** The end a shown level gives: its group's label, if it is grouped. @param {TermPayload} term @param {number} i */
export function levelEnd(term, i) {
  return (term.level_groups ?? []).find(({ indices }) => indices.includes(i))?.label ?? term.levels?.[i];
}

/**
 * The selection's first and last points on the term's axis, and the stretch they make: open at an
 * end of the axis. A number is rounded to a hundredth of the axis's order of magnitude, so the
 * Python reads, and finer where two selected points would round to one. On an ordered term a
 * special level is off the axis, and a selection with no level on it is no stretch.
 * @param {TermPayload} term @param {Set<number>} selection
 */
export function stretchOf(term, selection) {
  const axis = axisOf(term);
  if (axis) {
    const ranks = [...selection].map((i) => axis.indexOf(String(levelEnd(term, i)))).filter((rank) => rank >= 0);
    const [first, last] = ranks.length ? [Math.min(...ranks), Math.max(...ranks)] : [0, 0];
    return { lo: first === 0 ? null : axis[first], hi: last === axis.length - 1 ? null : axis[last], within: [axis[first], axis[last]], one: first === last };
  }
  const first = Math.min(...selection);
  const last = Math.max(...selection);
  const span = term.x[term.x.length - 1] - term.x[0];
  let step = span > 0 ? 10 ** (Math.floor(Math.log10(span)) - 2) : 0;
  const [low, high] = [term.x[0], term.x[term.x.length - 1]];
  // Rounding never carries an end past the fitted range, where the library refuses it.
  const at = (/** @type {number} */ i) => (step ? Math.min(high, Math.max(low, Number((Math.round(term.x[i] / step) * step).toPrecision(12)))) : term.x[i]);
  for (let finer = 0; finer < 12 && at(first) === at(last) && first !== last; finer += 1) step /= 10;
  return { lo: first === 0 ? null : at(first), hi: last === term.x.length - 1 ? null : at(last), within: [at(first), at(last)], one: first === last };
}

/** Whether the chart shows an ordered term's levels in the term's own order. @param {TermPayload} term */
function inOrder(term) {
  const axis = axisOf(term);
  if (!axis) return true;
  const shown = term.levels?.map((_, i) => String(levelEnd(term, i))).filter((end, i, all) => axis.includes(end) && end !== all[i - 1]);
  return JSON.stringify(shown) === JSON.stringify(axis);
}

/**
 * Whether a Rules icon shows, and why it takes nothing from this selection.
 * @param {TermPayload} term @param {Set<number>} selection @param {string} kind
 * @returns {{visible:boolean, reason:string|null}}
 */
export function ruleIconState(term, selection, kind) {
  const tools = term.rule_tools;
  if (!tools) return { visible: false, reason: null };
  const offered = kind === "reach" ? tools.reaches
    : kind === "jump" || kind === "kink" ? tools.points
      : !tools.available || tools.kinds.includes(PAIRS[kind]?.[0] ?? kind);
  const stretched = STRETCHED.includes(kind);
  const { lo, hi, one } = stretchOf(term, selection);
  if (!offered || (one && stretched)) return { visible: false, reason: null };
  if (!tools.available) return { visible: true, reason: tools.reason };
  if (tools.refused[kind]) return { visible: true, reason: tools.refused[kind] };
  if (kind === "anchor" && selection.size !== 1) return { visible: true, reason: tools.say.anchor };
  if (kind === "reach" && !declaredOf(term).rules.length) return { visible: true, reason: tools.say.reach };
  if (stretched && !inOrder(term)) return { visible: true, reason: tools.say.order };
  return { visible: true, reason: kind === "flat" && lo === null && hi === null ? tools.say.flat : null };
}

/**
 * What a Rules icon stages from the selection: the rule on its stretch, two rules meeting at a
 * place found within it, a jump or a kink at its one point or found within it, a cap or a step
 * limit at the numbers the fit already meets, or its one point held at a relativity of 1.
 * @param {TermPayload} term @param {Set<number>} selection @param {string} kind @returns {Declared}
 */
export function ruleChange(term, selection, kind) {
  const declared = declaredOf(term);
  const { lo, hi, within, one } = stretchOf(term, selection);
  const place = /** @type {SoughtPlace} */ ({ find: within, name: "new" });
  const defaults = /** @type {Extract<RuleTools, {available:true}>} */ (term.rule_tools).defaults;
  const pair = PAIRS[kind];
  if (pair) declared.rules.push({ kind: pair[0], lo: null, hi: place }, { kind: pair[1], lo: place, hi: null });
  else if (kind === "jump" || kind === "kink") declared.points.push({ kind, at: one ? within[0] : place });
  else if (kind === "cap") declared.rules.push({ kind, bounds: defaults.cap ?? [] });
  else if (kind === "anchor") declared.rules.push({ kind, at: term.x[[...selection][0]], value: 1 });
  else if (kind === "max_step") declared.rules.push({ kind, lo, hi, ...defaults.max_step });
  else declared.rules.push({ kind, lo, hi });
  // A term's rules reach its interactions together or not at all.
  if (reaches(term)) for (const rule of declared.rules) rule.interactions = true;
  return declared;
}

/**
 * Every end of a rule and place of a point, with the item and side that hold it. An anchor's point
 * is neither: an end moved beside it leaves it where it is. @param {Declared} declared
 */
function ends(declared) {
  return [...declared.rules, ...declared.points].filter(({ kind }) => kind !== "anchor").flatMap((item) =>
    /** @type {const} */ (["lo", "hi", "at"]).filter((side) => item[side] != null).map((side) => ({ item, side })));
}

/** Where an end is on the axis, for comparing ends. @param {TermPayload} term @param {End} end */
function position(term, end) {
  const axis = axisOf(term);
  return axis ? axis.indexOf(String(end)) : Number(end);
}

/**
 * The picked end handed to the fit, or pinned. A typed end becomes a place found between the ends
 * beside it, or the axis ends; a place becomes where the last fit put it, or the middle of its
 * search while it waits. Every end at the same position, or the same place, goes with it.
 * @param {TermPayload} term @param {Pick} pick @returns {Declared}
 */
export function foundOrPinned(term, pick) {
  const declared = declaredOf(term);
  const picked = /** @type {End} */ (declared[pick.list][pick.index][/** @type {"lo"|"hi"|"at"} */ (pick.side)]);
  const levels = axisOf(term);
  const axis = levels ?? term.x;
  /** @type {End} */
  let to;
  if (picked !== null && typeof picked === "object") {
    const search = (term.marks?.found ?? []).find(({ key }) => key === picked.name);
    const [a, b] = (picked.find ?? [axis[0], axis[axis.length - 1]]).map((end) => position(term, end));
    const landed = search && (levels ? search.label : search.position);
    to = landed ?? (levels ? levels[Math.round((a + b) / 2)] : (a + b) / 2);
  } else {
    const at = position(term, picked);
    const typed = /** @type {(number|string)[]} */ (ends(declared).map(({ item, side }) => item[side]).filter((end) => typeof end !== "object"));
    const below = typed.filter((end) => position(term, end) < at).sort((p, q) => position(term, q) - position(term, p));
    const above = typed.filter((end) => position(term, end) > at).sort((p, q) => position(term, p) - position(term, q));
    to = { find: [below[0] ?? axis[0], above[0] ?? axis[axis.length - 1]], name: "new" };
  }
  return movedTo(term, pick, to);
}

/**
 * The picked end at ``to``, and every end at the same position, or the same place, with it: a
 * place moved is pinned there. @param {TermPayload} term @param {Pick} pick @param {End} to
 */
export function movedTo(term, pick, to) {
  const declared = declaredOf(term);
  const same = JSON.stringify(declared[pick.list][pick.index][/** @type {"lo"|"hi"|"at"} */ (pick.side)]);
  for (const { item, side } of ends(declared)) if (JSON.stringify(item[side]) === same) item[side] = to;
  return declared;
}

/** The declaration without the picked rule, or jump or kink. @param {TermPayload} term @param {Pick} pick */
export function withoutPick(term, pick) {
  const declared = declaredOf(term);
  declared[pick.list].splice(pick.index, 1);
  return declared;
}

/**
 * The picked rule's numbers changed: ``bounds`` and, for a step limit, ``per``. An anchor's two are
 * its point and its relativity.
 * @param {TermPayload} term @param {Pick} pick @param {(number|null)[]} bounds @param {number|null} [per]
 */
export function withNumbers(term, pick, bounds, per) {
  const declared = declaredOf(term);
  const rule = declared.rules[pick.index];
  if (rule.kind === "anchor") [rule.at, rule.value] = bounds;
  else Object.assign(rule, { bounds }, per === undefined ? {} : { per });
  return declared;
}

/** Every rule of the term held with its interactions too, or none. @param {TermPayload} term @param {boolean} on */
export function withReach(term, on) {
  const declared = declaredOf(term);
  for (const rule of declared.rules) {
    if (on) rule.interactions = true;
    else delete rule.interactions;
  }
  return declared;
}

/** Whether every rule of the term holds with its interactions. @param {TermPayload} term */
export function reaches(term) {
  const { rules } = declaredOf(term);
  return rules.length > 0 && rules.every((rule) => rule.interactions);
}
