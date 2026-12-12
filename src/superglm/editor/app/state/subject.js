// @ts-check
/**
 * What the palette acts on: the selected points, a rule picked by its bracket, or a rule's end or
 * a jump or kink picked by its diamond. One tagged value in `view.subject`, moved through
 * `SUBJECT` by `withSubject` alone. A pick holds no point selection: a point selection moves it to
 * `points`, and a pick is made with the selection cleared. It clears on Escape, on another term
 * and on any change to the term's declared rules, since an index may then name another rule: a
 * selection the page makes moves it (`actions.setSelection`), and so does every snapshot that
 * arrives (`followSnapshot`).
 */

import { defineMachine } from "./machine.js";
import { selectActiveTermName } from "./selectors.js";

/** @typedef {import('../api/contracts.js').EditorState} EditorState */
/** @typedef {import('../api/contracts.js').Subject} Subject */
/**
 * @typedef {{type:"select"}|{type:"clear"}|{type:"pick", term:string, index:number}
 *   |{type:"pick_end", term:string, list:"rules"|"points", index:number, side:"lo"|"hi"|"at"}} SubjectEvent
 */

export const SUBJECT = defineMachine({
  name: "subject",
  initial: "none",
  moves: {
    none: { select: "points", pick: "rule", pick_end: "end" },
    points: { select: "points", pick: "rule", pick_end: "end", clear: "none" },
    rule: { select: "points", pick: "rule", pick_end: "end", clear: "none" },
    end: { select: "points", pick: "rule", pick_end: "end", clear: "none" }
  }
});

/** @type {Subject} */
export const NO_SUBJECT = Object.freeze({ kind: "none" });

/**
 * The editor's state with its subject moved by ``event``; the same state for a move the table
 * does not list, or one that leaves the subject as it is.
 * @param {EditorState} state @param {SubjectEvent} event @returns {EditorState}
 */
export function withSubject(state, event) {
  const { type, ...data } = event;
  const kind = SUBJECT.next(state.view.subject.kind, type);
  if (kind === null) return state;
  const subject = /** @type {Subject} */ (kind === "rule" || kind === "end" ? { kind, ...data } : { kind });
  if (JSON.stringify(subject) === JSON.stringify(state.view.subject)) return state;
  return { ...state, view: { ...state.view, subject } };
}

/**
 * The editor's state with its subject following the snapshot it holds now, ``before`` the state it
 * replaced: the points while the active term has a selection; a pick while it names the active term
 * and that term declares the rules it did, since an index may otherwise name another rule; else none.
 * @param {EditorState} state @param {EditorState} before @returns {EditorState}
 */
export function followSnapshot(state, before) {
  const term = selectActiveTermName(state);
  if ((state.remote.snapshot?.selection[term] ?? []).length) return withSubject(state, { type: "select" });
  const declared = (/** @type {EditorState} */ { remote }) => {
    const payload = remote.snapshot?.terms[term];
    return JSON.stringify((payload?.pending?.marks ?? payload?.marks)?.declared ?? null);
  };
  const subject = state.view.subject;
  const kept = "term" in subject && subject.term === term && declared(state) === declared(before);
  return kept ? state : withSubject(state, { type: "clear" });
}

/**
 * The pick, as the item it names: the list it is in, its index and the side picked, if any.
 * @param {Subject} subject @returns {{list:"rules"|"points", index:number, side:"lo"|"hi"|"at"|null}|null}
 */
export function pickOf(subject) {
  if (subject.kind === "rule") return { list: "rules", index: subject.index, side: null };
  return subject.kind === "end" ? { list: subject.list, index: subject.index, side: subject.side } : null;
}
