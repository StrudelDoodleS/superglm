// @ts-check
// Where a dragged rule end, place or cap bound settles, and the change its drop stages. Pure: it
// reads only the frame the chart kept when it last drew (`RuleFrame`), so a drag lays nothing out
// and changes no state until it is dropped.

import { axisOf, declaredOf, levelEnd, movedTo, withNumbers } from "./rule_actions.js";

/** @typedef {import('./chart/rule_marks.js').RuleFrame} RuleFrame */
/** @typedef {import('./chart/rule_marks.js').Moved} Moved */
/** @typedef {import('./rule_actions.js').Pick} Pick */
/** @typedef {import('./rule_actions.js').Declared} Declared */
/** @typedef {{at:number, beside:boolean}} Limit how far an end goes, and whether another rule stops it */
/**
 * A drag in progress: a rule's end or a place, ``end`` as the term declares it, in its rule's hue
 * ``kind``, between its limits; or a picked cap's floor (0) or ceiling (1), from its ``bounds``.
 * @typedef {{frame:RuleFrame, pick:Pick, moved:Moved|null, beside:boolean}
 *   & ({end:unknown, kind?:string, limits:{min:Limit, max:Limit}}|{bound:0|1, bounds:(number|null)[]})} RuleDrag
 */

export const BESIDE = "That end cannot move past the rule beside it.";
// The rules whose stretches may not overlap, as the library groups them; every other kind is its own.
/** @type {Record<string, string>} */
const GROUP = { increasing: "direction", decreasing: "direction", convex: "bend", concave: "bend" };

/** @param {number} x @param {number} lo @param {number} hi */
const clamp = (x, lo, hi) => Math.min(Math.max(x, lo), hi);
/** ``x`` without the binary noise a sum of steps leaves, as a tick label shows it. @param {number} x */
const clean = (x) => Number(x.toPrecision(12));

/**
 * What a press on a mark drags: a rule's end or a place (`data-rule-end`), or a picked cap's bound
 * (`data-cap-bound`); null for a bracket, which a press picks.
 * @param {RuleFrame|null|undefined} frame @param {DOMStringMap} mark
 * @returns {RuleDrag|null}
 */
export function grabMark(frame, mark) {
  if (!frame || !(mark.ruleEnd || mark.capBound)) return null;
  const declared = declaredOf(frame.term);
  const index = Number(mark.ruleIndex);
  if (mark.capBound) {
    const pick = /** @type {Pick} */ ({ list: "rules", index, side: null });
    return { frame, pick, bound: mark.capBound === "floor" ? 0 : 1, bounds: declared.rules[index].bounds ?? [], moved: null, beside: false };
  }
  const pick = /** @type {Pick} */ ({ list: mark.ruleList ?? "rules", index, side: mark.ruleEnd });
  const end = declared[pick.list][index][/** @type {"lo"|"hi"|"at"} */ (pick.side)];
  return { frame, pick, end, kind: mark.kind, limits: limits(frame, declared, end), moved: null, beside: false };
}

/**
 * Where the drag is with the pointer at ``point``: an end snapped to a tenth of the drawn tick
 * step, or to a level, and kept inside its limits; a cap's bound in steps of 0.01 on its side of
 * 1. ``beside`` says another rule stopped the end.
 * @param {RuleDrag} drag @param {{x:number, y:number}} point @returns {{moved:Moved|null, beside:boolean}}
 */
export function dragTo(drag, { x, y }) {
  const { frame } = drag;
  if ("bound" in drag) {
    const { yMin, yMax, plot } = frame;
    const share = (clamp(y, plot.top, plot.bottom) - plot.top) / (plot.bottom - plot.top);
    // Rounded inward at the plot's edges, so a bound dragged there stays drawn.
    const value = clamp(Math.round(100 * (yMax - share * (yMax - yMin))) / 100, Math.ceil(100 * yMin) / 100, Math.floor(100 * yMax) / 100);
    // A cap holds 0 < floor <= 1 <= ceiling and floor < ceiling: a bound stops at the hundredth short
    // of the other. A spline's curve averages 1, so its bound with none beside it stays off 1.
    const other = drag.bounds[1 - drag.bound];
    const off = other == null && !frame.term.levels ? 0.01 : 0;
    const to = drag.bound === 0
      ? clamp(value, 0.01, clean(Math.min(1 - off, other == null ? 1 : (Math.ceil(clean(100 * other)) - 1) / 100)))
      : clean(Math.max(value, 1 + off, other == null ? 1 : (Math.floor(clean(100 * other)) + 1) / 100));
    return { moved: { bound: drag.bound, to }, beside: false };
  }
  const { min, max } = drag.limits;
  const at = snapped(frame, x);
  // A zoom between two levels shows none to drop on: the drag stays where it last was.
  if (at === null) return { moved: drag.moved, beside: false };
  const kept = clamp(at, min.at, max.at);
  const side = /** @type {"lo"|"hi"|"at"} */ (drag.pick.side);
  return { moved: { end: drag.end, side, to: axisOf(frame.term)?.[kept] ?? kept, kind: drag.kind }, beside: (at < min.at && min.beside) || (at > max.at && max.beside) };
}

/**
 * The change a drop stages: the end moved, with every end it shares, or the cap with its new
 * bound; null where the drag settled where it began.
 * @param {RuleDrag} drag @returns {Declared|null}
 */
export function droppedChange(drag) {
  const { frame, pick, moved } = drag;
  if (!moved) return null;
  if ("bound" in drag && "bound" in moved) {
    const bounds = drag.bounds.map((side, i) => (i === moved.bound ? moved.to : side));
    return bounds[moved.bound] === drag.bounds[moved.bound] ? null : withNumbers(frame.term, pick, bounds);
  }
  if (!("end" in drag) || JSON.stringify(moved.to) === JSON.stringify(drag.end)) return null;
  return movedTo(frame.term, pick, /** @type {number|string} */ (moved.to));
}

/**
 * The axis position under ``px``, inside the range shown: on a numeric axis an x snapped to a tenth
 * of the tick step drawn, on levels the rank of the nearest level shown, or its group, on its axis;
 * null where no level is shown.
 * @param {RuleFrame} frame @param {number} px @returns {number|null}
 */
function snapped({ term, view, sx, plot, xMin, xMax, xStep }, px) {
  const axis = axisOf(term);
  if (!axis) {
    const step = xStep / 10;
    const x = xMin + ((px - plot.left) / (plot.right - plot.left)) * (xMax - xMin);
    return clean(clamp(Math.round(x / step), Math.ceil(xMin / step), Math.floor(xMax / step)) * step);
  }
  /** @type {{far:number, rank:number|null}} */
  let best = { far: Infinity, rank: null };
  view.displayToSourceIndices.forEach(([source], slot) => {
    const rank = axis.indexOf(String(levelEnd(term, source)));
    const at = sx(view.x[slot]);
    const far = Math.abs(at - px);
    if (rank >= 0 && far < best.far && at >= plot.left - 0.5 && at <= plot.right + 0.5) best = { far, rank };
  });
  return best.rank;
}

/**
 * How far ``end`` may go from where it is drawn, as the library places it: strictly inside the
 * axis on an open side of each rule it ends, and on both for a jump or a kink; strictly past each
 * such rule's other end; up to, not past, the nearest end of another rule of the same group
 * (``beside``). A place to find counts as its whole search, and no limit lies past the end's place.
 * @param {RuleFrame} frame @param {Declared} declared @param {unknown} end
 * @returns {{min:Limit, max:Limit}}
 */
function limits({ term, xStep }, declared, end) {
  const axis = axisOf(term);
  const held = JSON.stringify(end);
  const unit = axis ? 1 : xStep / 10;
  const [first, last] = axis ? [0, axis.length - 1] : [term.x[0], term.x[term.x.length - 1]];
  /** @param {unknown} e */
  const pos = (e) => (!axis ? Number(e) : axis.includes(String(e)) ? axis.indexOf(String(e)) : NaN);
  /** @param {unknown} e where an end is: none open, a position, or a place's search @returns {number[]} */
  const at = (e) => (e == null ? [] : typeof e !== "object" ? [pos(e)] : /** @type {any} */ (e).find?.map(pos) ?? [first, last]);
  const found = term.marks?.found?.find(({ key }) => key === /** @type {any} */ (end)?.name);
  const spots = found ? [pos(axis ? found.label : found.position)] : at(end);
  const from = (Math.min(...spots) + Math.max(...spots)) / 2;
  /** The next snap past ``p`` the way ``dir`` points. @param {number} p @param {1|-1} dir */
  const past = (p, dir) => clean((dir > 0 ? Math.floor(clean(p / unit)) + 1 : Math.ceil(clean(p / unit)) - 1) * unit);
  let min = { at: first, beside: false };
  let max = { at: last, beside: false };
  /** @param {number} p @param {boolean} beside */
  const below = (p, beside) => { if (p > min.at) min = { at: Math.min(p, from), beside }; };
  /** @param {number} p @param {boolean} beside */
  const above = (p, beside) => { if (p < max.at) max = { at: Math.max(p, from), beside }; };
  if (declared.points.some((point) => JSON.stringify(point.at) === held)) {
    below(past(first, 1), false);
    above(past(last, -1), false);
  }
  const ends = (/** @type {Declared["rules"][0]} */ rule) => [rule.lo, rule.hi].map((e) => JSON.stringify(e) === held);
  const groups = new Set(declared.rules.filter((rule) => ends(rule).some(Boolean)).map(({ kind }) => GROUP[kind] ?? kind));
  for (const rule of declared.rules) {
    const [lo, hi] = ends(rule);
    if (lo) above(past(Math.min(...(rule.hi == null ? [last] : at(rule.hi))), -1), false);
    if (hi) below(past(Math.max(...(rule.lo == null ? [first] : at(rule.lo))), 1), false);
    if (lo || hi || !groups.has(GROUP[rule.kind] ?? rule.kind)) continue;
    // Each end of a rule beside, a place's whole search with it, lies on one side of this end.
    for (const span of [at(rule.lo), at(rule.hi)].filter((s) => s.length)) {
      if (Math.max(...span) <= from) below(Math.max(...span), true);
      else if (Math.min(...span) >= from) above(Math.min(...span), true);
    }
  }
  return { min, max };
}
